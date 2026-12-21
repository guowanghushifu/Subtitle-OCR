"""Bounded concurrent scan from video decoding to timestamped observations."""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..models import OcrSettings, RoiRole, VideoMeta
from .coreml_static import (
    PreparedDetItem,
)
from .ffmpeg import (
    stream_roi_frames_sharded,
)
from .first_read import Line, read_stream
from .observations import Sample, measure, recognize
from .ocr_engine import OcrEngine
from .progress import SCAN_END

ProgressCallback = Callable[[float, str], None]

_EMPTY_F32 = np.empty(0, dtype=np.float32)


def _format_progress_tc(seconds: float) -> str:
    total = max(0, int(max(0.0, seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_stage1_progress_msg(
    done_items: int,
    sample_fps: float,
    role_count: int,
    span_sec: float,
    has_known_span: bool,
) -> str:
    eff_fps = max(0.2, float(sample_fps))
    n_roles = max(1, int(role_count))
    scanned_sec = max(0.0, float(done_items) / (eff_fps * n_roles))
    duration = _format_progress_tc(scanned_sec)
    if has_known_span:
        safe_span = max(0.0, float(span_sec))
        duration = f"{_format_progress_tc(min(safe_span, scanned_sec))} / {_format_progress_tc(safe_span)}"
    return f"阶段 1/3：扫描字幕并初步识别文字（{eff_fps:g} fps · {duration}）"


class _CombinedStopEvent:
    """Thread-safe event wrapper that activates when either internal or external event sets."""

    def __init__(
        self,
        internal: threading.Event,
        external: threading.Event | None,
    ) -> None:
        self._internal = internal
        self._external = external

    def is_set(self) -> bool:
        return self._internal.is_set() or (self._external is not None and self._external.is_set())


def detect_samples(
    engine: OcrEngine,
    ffmpeg_path: Path,
    video_path: Path,
    meta: VideoMeta,
    pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    settings: OcrSettings,
    safe_start: float,
    safe_end: float | None,
    span_sec: float,
    hdr_lut: np.ndarray | None,
    cancel_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    *,
    frames: Callable[[_CombinedStopEvent], Iterator] | None = None,
    stats=None,
    reuse=False,
    trace_frame=None,
) -> dict[RoiRole, list[Sample]] | None:
    cpu_cores = os.cpu_count() or 4
    n_prep = min(4, max(2, cpu_cores // 3))
    det_workers = max(1, int(getattr(engine, "det_gpu_workers", 1)))
    n_post = min(6, max(2, cpu_cores // 2))
    batched = engine.supports_async_gpu_pipeline

    stop_event = threading.Event()
    stream_cancel = _CombinedStopEvent(stop_event, cancel_event)
    err_lock = threading.Lock()
    errors: list[BaseException] = []

    def _should_stop() -> bool:
        return stop_event.is_set() or (cancel_event is not None and cancel_event.is_set())

    def _signal_stop() -> None:
        stop_event.set()

    def _record_error(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        _signal_stop()

    def _safe_put(q: queue.Queue[Any], item: Any) -> bool:
        while not _should_stop():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _safe_get(q: queue.Queue[Any]) -> tuple[bool, Any]:
        while not _should_stop():
            try:
                return True, q.get(timeout=0.05)
            except queue.Empty:
                continue
        return False, None

    def _send_sentinels(q: queue.Queue[Any], count: int) -> None:
        for _ in range(count):
            if not _safe_put(q, None):
                break

    # Account for full-height and dual-ROI jobs. Keep memory bounded even
    # when a user manually chooses a very wide search region.
    raw_limit, prep_limit = 24, 48
    gpu_limit, post_limit = max(4, det_workers * 3), 12
    frame_bytes = max((w * h * 3 for _, _, w, h in pixel_rects.values()), default=1)
    tensor_bytes = 3 * 512 * 960 * 4
    raw_limit = max(1, min(raw_limit, (96 * 1024**2) // max(1, frame_bytes)))
    prep_limit = max(1, min(prep_limit, (192 * 1024**2) // (frame_bytes + tensor_bytes)))
    # A queue entry after batching still owns the original frames.
    batch_limit = max(1, (384 * 1024**2) // (16 * (frame_bytes + tensor_bytes)))
    gpu_limit, post_limit = min(gpu_limit, batch_limit), min(post_limit, batch_limit)
    raw_q: queue.Queue[tuple[int, float, RoiRole, np.ndarray] | None] = queue.Queue(
        maxsize=raw_limit
    )
    prep_q: queue.Queue[tuple[int, float, RoiRole, PreparedDetItem] | None] = queue.Queue(
        maxsize=prep_limit
    )
    gpu_q: queue.Queue[
        tuple[
            int,
            int,
            list[tuple[int, float, RoiRole, PreparedDetItem]],
            np.ndarray,
        ]
        | None
    ] = queue.Queue(maxsize=gpu_limit)
    post_q: queue.Queue[
        tuple[list[tuple[int, float, RoiRole, PreparedDetItem]], np.ndarray] | None
    ] = queue.Queue(maxsize=post_limit)

    raw_records_by_role: dict[RoiRole, list[Sample]] = {role: [] for role in pixel_rects}
    records_lock = threading.Lock()
    done_items = 0
    eff_fps = max(0.2, float(settings.sample_fps))
    role_count = max(1, len(pixel_rects))
    has_known_span = (safe_end is not None and safe_end > safe_start) or meta.duration_sec > 0.0
    est_total = max(
        1,
        int(round(span_sec * eff_fps)) * role_count,
    )

    prep_left_lock = threading.Lock()
    prep_left = n_prep
    gpu_left_lock = threading.Lock()
    gpu_left = det_workers

    def _append_record(role: RoiRole, rec: Sample) -> None:
        nonlocal done_items
        with records_lock:
            raw_records_by_role[role].append(rec)
            done_items += 1

    def _decode_worker() -> None:
        try:
            hw_kwargs: dict[str, Any] = {}
            if not settings.use_gpu:
                hw_kwargs["use_hwaccel"] = False
            if getattr(settings, "gpu_device_id", -1) >= 0:
                hw_kwargs["gpu_device_id"] = int(settings.gpu_device_id)
            stream = (
                frames(stream_cancel)
                if frames
                else stream_roi_frames_sharded(
                    video_path=video_path,
                    roi_pixel_rects=pixel_rects,
                    sample_fps=settings.sample_fps,
                    ffmpeg_path=ffmpeg_path,
                    start_sec=safe_start,
                    end_sec=safe_end,
                    duration_sec=meta.duration_sec,
                    cancel_event=stream_cancel,
                    hdr_lut=hdr_lut,
                    ordered=False,
                    **hw_kwargs,
                )
            )
            for global_idx, ts, role_frames in stream:
                if _should_stop():
                    break
                for role, frame_bgr in role_frames.items():
                    if not _safe_put(raw_q, (global_idx, ts, role, frame_bgr)):
                        return
        except BaseException as exc:
            if not _should_stop():
                _record_error(exc)
        finally:
            _send_sentinels(raw_q, n_prep if batched else n_post)

    def _prep_worker() -> None:
        nonlocal prep_left
        try:
            while True:
                ok, payload = _safe_get(raw_q)
                if not ok or payload is None:
                    break
                global_idx, ts, role, frame_bgr = payload
                item = engine.prepare_det_item(frame_bgr)
                if item is None:
                    _append_record(
                        role,
                        Sample(global_idx, ts, []),
                    )
                    continue
                if not _safe_put(prep_q, (global_idx, ts, role, item)):
                    break
        except BaseException as exc:
            if not _should_stop():
                _record_error(exc)
        finally:
            with prep_left_lock:
                prep_left -= 1
                is_last = prep_left == 0
            if is_last:
                _send_sentinels(prep_q, 1)

    def _batcher_worker() -> None:
        pending_by_bucket: dict[
            tuple[int, int], list[tuple[int, float, RoiRole, PreparedDetItem]]
        ] = {}
        buffered = 0

        def _flush_bucket(bkey: tuple[int, int]) -> bool:
            nonlocal buffered
            entries = pending_by_bucket.pop(bkey, None)
            if not entries:
                return True
            buffered -= len(entries)
            bh, bw = bkey
            batch_tensor = np.stack([it.tensor_chw for _, _, _, it in entries], axis=0)
            for _, _, _, it in entries:
                it.tensor_chw = _EMPTY_F32
            return _safe_put(gpu_q, (bh, bw, entries, batch_tensor))

        try:
            while True:
                ok, payload = _safe_get(prep_q)
                if not ok or payload is None:
                    break
                global_idx, ts, role, item = payload
                bkey = (item.bucket_h, item.bucket_w)
                bs = max(1, int(engine.det_batch_size_for_bucket(*bkey)))
                bucket = pending_by_bucket.setdefault(bkey, [])
                bucket.append((global_idx, ts, role, item))
                buffered += 1
                if len(bucket) >= bs:
                    if not _flush_bucket(bkey):
                        return
                elif buffered >= max(32, bs * 2):
                    largest = max(
                        pending_by_bucket.keys(),
                        key=lambda k: len(pending_by_bucket[k]),
                    )
                    if not _flush_bucket(largest):
                        return

            if not _should_stop():
                for bkey in list(pending_by_bucket.keys()):
                    if not _flush_bucket(bkey):
                        return
        except BaseException as exc:
            if not _should_stop():
                _record_error(exc)
        finally:
            _send_sentinels(gpu_q, det_workers)

    def _gpu_worker(worker_idx: int) -> None:
        nonlocal gpu_left
        try:
            while True:
                ok, payload = _safe_get(gpu_q)
                if not ok or payload is None:
                    break
                bh, bw, entries, batch_tensor = payload
                pred_batch = engine.run_det_tensor(bh, bw, batch_tensor, worker_idx=worker_idx)
                del batch_tensor
                if not _safe_put(post_q, (entries, pred_batch)):
                    break
        except BaseException as exc:
            if not _should_stop():
                _record_error(exc)
        finally:
            with gpu_left_lock:
                gpu_left -= 1
                is_last = gpu_left == 0
            if is_last:
                _send_sentinels(post_q, n_post)

    # Crops own their pixel buffers. Backpressure limits GPU work in
    # flight and avoids spooling hours of private subtitle imagery to disk.
    crop_q: queue.Queue = queue.Queue(maxsize=64)
    post_left = n_post

    def _crops() -> Iterator:
        while True:
            ok, item = _safe_get(crop_q)
            if not ok or item is None:
                return
            if not reuse and stats is not None:
                stats.initial_reads += 1
            yield item

    def _read_worker() -> None:
        try:
            if reuse:
                read_stream(_crops(), engine, _should_stop, stats)
            else:
                recognize(_crops(), engine, _should_stop)
        except BaseException as exc:
            _record_error(exc)

    def _post_worker() -> None:
        nonlocal post_left

        def record(idx, ts, role, image, detection):
            lines = []

            def collect(*args):
                lines.append(Line.from_crop(*args))

            sample = measure(
                idx,
                ts,
                image,
                detection.boxes,
                detection.visuals,
                lambda crop: _safe_put(crop_q, crop),
                separate_scales=role == RoiRole.MAIN and settings.filter_background_text,
                collect_line=collect if reuse else None,
            )
            if trace_frame and trace_frame(ts, ts):
                from hashlib import blake2b
                sample.image_digest = blake2b(np.ascontiguousarray(image), digest_size=12).hexdigest()
            if reuse:
                tick = idx // 2 if settings.sample_fps == 10 else idx
                _safe_put(crop_q, (role, tick, lines))
            _append_record(role, sample)

        try:
            if not batched:
                # CPU inference accepts raw frames. Preparing a static tensor
                # here as well would do the same resize and padding twice.
                while True:
                    ok, payload = _safe_get(raw_q)
                    if not ok or payload is None:
                        return
                    idx, ts, role, image = payload
                    record(idx, ts, role, image, engine.detect_frame_raw(image, lightweight=True))
            while True:
                ok, payload = _safe_get(post_q)
                if not ok or payload is None:
                    break
                entries, pred_batch = payload
                for local_i, (idx, ts, role, item) in enumerate(entries):
                    if _should_stop():
                        return
                    image = item.work_img[item.pad_top : item.pad_top + item.ori_h, : item.ori_w]
                    det = engine.postprocess_det_map(
                        pred_batch[local_i : local_i + 1], item, lightweight=True
                    )
                    record(idx, ts, role, image, det)
                del entries, pred_batch
        except BaseException as exc:
            if not _should_stop():
                _record_error(exc)

        finally:
            with records_lock:
                post_left -= 1
                is_last = post_left == 0
            if is_last:
                _send_sentinels(crop_q, 1)

    read_t = threading.Thread(target=_read_worker, name="Stage1Rec", daemon=True)
    decode_t = threading.Thread(target=_decode_worker, name="Stage1Decode", daemon=True)
    prep_threads = [
        threading.Thread(target=_prep_worker, name=f"Stage1Prep-{i}", daemon=True)
        for i in range(n_prep)
    ]
    batcher_t = threading.Thread(target=_batcher_worker, name="Stage1Batcher", daemon=True)
    gpu_threads = [
        threading.Thread(target=_gpu_worker, args=(wid,), name=f"Stage1DetGPU-{wid}", daemon=True)
        for wid in range(det_workers)
    ]
    post_threads = [
        threading.Thread(target=_post_worker, name=f"Stage1DBPost-{i}", daemon=True)
        for i in range(n_post)
    ]

    detection = [*prep_threads, batcher_t, *gpu_threads] if batched else []
    all_threads = [decode_t, *detection, *post_threads, read_t]
    started = []
    last_reported_done = -1
    try:
        for t in all_threads:
            t.start()
            started.append(t)
        while any(t.is_alive() for t in all_threads):
            if _should_stop():
                _signal_stop()
                break
            with records_lock:
                cur_done = done_items
            if on_progress and cur_done > last_reported_done:
                last_reported_done = cur_done
                frac = min(0.99, cur_done / float(est_total))
                on_progress(
                    SCAN_END * frac,
                    _format_stage1_progress_msg(
                        done_items=cur_done,
                        sample_fps=eff_fps,
                        role_count=role_count,
                        span_sec=span_sec,
                        has_known_span=has_known_span,
                    ),
                )
            for t in [read_t, *post_threads]:
                t.join(timeout=0.05)
                if _should_stop() or not any(th.is_alive() for th in all_threads):
                    break
    except BaseException:
        _signal_stop()
        raise
    finally:
        # The caller can release model sessions as soon as this returns.
        # A timeout here would let inference outlive the engine it uses.
        for t in started:
            t.join()

    if errors:
        raise errors[0]
    if _should_stop():
        return None
    return raw_records_by_role
