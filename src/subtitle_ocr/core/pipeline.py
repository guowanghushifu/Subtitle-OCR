"""Two-stage video subtitle OCR pipeline (async GPU scan + coalesced batched refinement)."""

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..models import NormalizedRect, OcrSettings, RoiRole, SubtitleEntry, VideoMeta
from .box_filter import (
    BoxFeature,
    SubtitleProfile,
    fit_subtitle_profile,
    profile_matched_min_confidence,
)
from .coreml_static import DetStageOutput, PreparedDetItem
from .ffmpeg import extract_window_frames, probe_video, stream_roi_frames
from .ocr_engine import OcrEngine, group_boxes_reading_order
from .text_merger import (
    CoarseSegment,
    FrameOcrSample,
    build_coarse_segments,
    is_cross_script_line_superset,
    is_strict_line_superset,
    matches_boundary_text,
    merge_role_entries,
    text_similarity,
)

ProgressCallback = Callable[[float, str], None]
LiveEntryCallback = Callable[[SubtitleEntry], None]


def _format_progress_tc(seconds: float) -> str:
    total = max(0, int(max(0.0, seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _stage1_label(settings: OcrSettings) -> str:
    total_stages = 2 if settings.enable_boundary_refine else 1
    return f"阶段1/{total_stages}：识别字幕内容"

_STAGE2_COALESCE_GAP_SEC = 3.5
_STAGE2_MAX_CHUNK_BYTES = 80 * 1024 * 1024
_STAGE2_POOL_BYTES_CAP = 64 * 1024 * 1024
_STAGE2_PREFETCH_WORKERS = 3
_STAGE2_MAX_FPS = 25.0


def _compute_tile_diff(
    prev_gray: np.ndarray, cur_gray: np.ndarray, rows: int = 4, cols: int = 12
) -> float:
    """Compute max mean-abs-diff across a 2D tile grid to catch brief short subtitles."""
    diff = cv2.absdiff(prev_gray, cur_gray)
    h, w = diff.shape[:2]
    r = max(1, min(rows, h))
    c = max(1, min(cols, w))
    if h >= r and w >= c:
        tile_means = cv2.resize(
            diff.astype(np.float32), (c, r), interpolation=cv2.INTER_AREA
        )
        return float(np.max(tile_means))
    return float(np.mean(diff))


def _prepare_gray(image_bgr: np.ndarray) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    target_w = min(w, 384)
    scale = target_w / max(1, w)
    target_h = max(16, int(round(h * scale)))
    small = cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0)


@dataclass(slots=True)
class _BoundaryTask:
    role: RoiRole
    seg_idx: int
    edge: str  # "start" | "end"
    win_start: float
    win_end: float
    ext_end: float
    rep_text: str
    neighbor_text: str = ""


@dataclass(slots=True)
class _WindowChunk:
    role: RoiRole
    start_sec: float
    end_sec: float
    tasks: list[_BoundaryTask] = field(default_factory=list)


@dataclass(slots=True)
class _BinarySearchState:
    task: _BoundaryTask
    frames: list[tuple[float, np.ndarray]]
    lo: int
    hi: int
    best_idx: int | None = None


class SubtitleOcrPipeline:
    """Extracts timed subtitles for MAIN and optional TOP_NOTE ROIs."""

    def __init__(self, ocr_engine: OcrEngine, ffmpeg_path: Path) -> None:
        self.ocr_engine = ocr_engine
        self.ffmpeg_path = ffmpeg_path

    def _recognize_batch_compat(
        self, images_bgr: list[np.ndarray], min_confidence: float
    ) -> list[tuple[str, float]]:
        if not images_bgr:
            return []
        if hasattr(self.ocr_engine, "recognize_batch"):
            return self.ocr_engine.recognize_batch(images_bgr, min_confidence=min_confidence)
        return [
            self.ocr_engine.recognize(img, min_confidence=min_confidence)
            for img in images_bgr
        ]

    def run(
        self,
        video_path: Path,
        rois: dict[RoiRole, NormalizedRect],
        settings: OcrSettings,
        cancel_event: threading.Event | None = None,
        on_progress: ProgressCallback | None = None,
        on_live_entry: LiveEntryCallback | None = None,
    ) -> list[SubtitleEntry]:
        if RoiRole.MAIN not in rois:
            raise ValueError("必须设置主字幕框（MAIN ROI）")

        meta = probe_video(video_path, self.ffmpeg_path)
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]] = {
            role: rect.to_pixel_rect(meta.width, meta.height)
            for role, rect in rois.items()
        }

        safe_start = max(0.0, float(settings.start_sec))
        safe_end = (
            min(meta.duration_sec, float(settings.end_sec))
            if settings.end_sec is not None and settings.end_sec > safe_start
            else (meta.duration_sec if meta.duration_sec > 0 else None)
        )
        span_sec = (
            (safe_end - safe_start)
            if (safe_end is not None and safe_end > safe_start)
            else max(1.0, meta.duration_sec)
        )

        # Stage 1: Coarse scan (0% -> 75% if boundary refine enabled, else 0% -> 100%)
        stage1_weight = 0.75 if settings.enable_boundary_refine else 1.0
        stage1_prefix = _stage1_label(settings)
        if on_progress:
            on_progress(0.0, f"{stage1_prefix}...")

        samples_by_role: dict[RoiRole, list[FrameOcrSample]] = {role: [] for role in pixel_rects}
        frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]] = {
            role: [] for role in pixel_rects
        }
        ocr_frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]] = {
            role: [] for role in pixel_rects
        }
        live_active_text: dict[RoiRole, str] = {}
        live_active_start: dict[RoiRole, float] = {}
        live_active_conf: dict[RoiRole, list[float]] = {}

        if (
            getattr(self.ocr_engine, "supports_async_gpu_pipeline", False)
            and getattr(self.ocr_engine, "_static_coreml", None) is not None
        ):
            completed = self._run_stage1_async_gpu(
                video_path=video_path,
                pixel_rects=pixel_rects,
                settings=settings,
                safe_start=safe_start,
                safe_end=safe_end,
                span_sec=span_sec,
                stage1_weight=stage1_weight,
                samples_by_role=samples_by_role,
                frame_boxes_by_role=frame_boxes_by_role,
                ocr_frame_boxes_by_role=ocr_frame_boxes_by_role,
                live_active_text=live_active_text,
                live_active_start=live_active_start,
                live_active_conf=live_active_conf,
                cancel_event=cancel_event,
                on_progress=on_progress,
                on_live_entry=on_live_entry,
            )
        else:
            completed = self._run_stage1_sync(
                video_path=video_path,
                pixel_rects=pixel_rects,
                settings=settings,
                safe_start=safe_start,
                safe_end=safe_end,
                span_sec=span_sec,
                stage1_weight=stage1_weight,
                samples_by_role=samples_by_role,
                frame_boxes_by_role=frame_boxes_by_role,
                ocr_frame_boxes_by_role=ocr_frame_boxes_by_role,
                live_active_text=live_active_text,
                live_active_start=live_active_start,
                live_active_conf=live_active_conf,
                cancel_event=cancel_event,
                on_progress=on_progress,
                on_live_entry=on_live_entry,
            )

        if not completed or (cancel_event is not None and cancel_event.is_set()):
            return []

        if on_live_entry is not None:
            for role in pixel_rects:
                if role in live_active_text:
                    end_t = (
                        safe_end
                        if safe_end is not None
                        else live_active_start[role] + (1.0 / max(0.2, settings.sample_fps))
                    )
                    confs = live_active_conf[role]
                    mean_conf = sum(confs) / len(confs)
                    if (
                        (end_t - live_active_start[role]) + 1e-4 >= settings.min_duration_sec
                        and mean_conf >= settings.min_confidence
                    ):
                        on_live_entry(
                            SubtitleEntry(
                                role=role,
                                start_sec=live_active_start[role],
                                end_sec=end_t,
                                text=live_active_text[role],
                                confidence=mean_conf,
                            )
                        )

        profiles_by_role: dict[RoiRole, SubtitleProfile | None] = {
            role: None for role in pixel_rects
        }
        if settings.filter_background_text:
            for role, ocr_feat_frames in ocr_frame_boxes_by_role.items():
                strict_feat_frames = [
                    [b for b in fb if b.confidence >= settings.min_confidence]
                    for fb in ocr_feat_frames
                ]
                profile = fit_subtitle_profile(role, strict_feat_frames)
                profiles_by_role[role] = profile
                if profile is not None:
                    feat_frames = frame_boxes_by_role[role]
                    samples = samples_by_role[role]
                    filter_cache: dict[int, tuple[str, float]] = {}
                    for i, sample in enumerate(samples):
                        if i >= len(feat_frames):
                            continue
                        feats = feat_frames[i]
                        if not feats:
                            if sample.text:
                                samples[i] = FrameOcrSample(
                                    timestamp_sec=sample.timestamp_sec,
                                    text="",
                                    confidence=0.0,
                                )
                            continue
                        cache_key = id(feats)
                        cached = filter_cache.get(cache_key)
                        if cached is None:
                            cached = profile.filter_frame_boxes(
                                feats, settings.min_confidence
                            )
                            filter_cache[cache_key] = cached
                        f_txt, f_conf = cached
                        samples[i] = FrameOcrSample(
                            timestamp_sec=sample.timestamp_sec,
                            text=f_txt,
                            confidence=f_conf,
                        )

        segments_by_role: dict[RoiRole, list[CoarseSegment]] = {}
        for role, samples in samples_by_role.items():
            segments_by_role[role] = build_coarse_segments(
                role=role,
                samples=samples,
                similarity_threshold=settings.similarity_threshold,
                sample_fps=settings.sample_fps,
                video_duration_sec=meta.duration_sec,
            )

        # Stage 2: Boundary refinement (75% -> 100%)
        if settings.enable_boundary_refine:
            self._refine_all_boundaries(
                video_path=video_path,
                meta=meta,
                pixel_rects=pixel_rects,
                segments_by_role=segments_by_role,
                profiles_by_role=profiles_by_role,
                settings=settings,
                safe_start=safe_start,
                safe_end=safe_end,
                cancel_event=cancel_event,
                on_progress=on_progress,
            )

        if cancel_event is not None and cancel_event.is_set():
            return []

        # Finalize entries per role (filter short flickers AFTER Stage 2, clamp overlaps)
        entries_by_role: dict[RoiRole, list[SubtitleEntry]] = {}
        for role, segments in segments_by_role.items():
            role_min_conf = (
                profile_matched_min_confidence(settings.min_confidence)
                if profiles_by_role.get(role) is not None
                else settings.min_confidence
            )
            role_entries: list[SubtitleEntry] = []
            for seg in segments:
                text, conf = seg.best_text_and_confidence()
                if not text or conf < role_min_conf:
                    continue
                start_t = max(0.0, seg.start_sec)
                end_t = min(meta.duration_sec, seg.end_sec) if meta.duration_sec > 0 else seg.end_sec
                if end_t <= start_t:
                    continue
                if (end_t - start_t) + 1e-4 < settings.min_duration_sec:
                    continue
                if role_entries and start_t < role_entries[-1].end_sec:
                    start_t = role_entries[-1].end_sec
                    if end_t <= start_t:
                        continue
                role_entries.append(
                    SubtitleEntry(
                        role=role,
                        start_sec=start_t,
                        end_sec=end_t,
                        text=text,
                        confidence=conf,
                    )
                )
            entries_by_role[role] = role_entries

        if on_progress:
            on_progress(1.0, "识别完成")

        return merge_role_entries(entries_by_role)

    def _emit_resolved_sample(
        self,
        role: RoiRole,
        ts: float,
        text: str,
        conf: float,
        feats: list[BoxFeature] | None,
        settings: OcrSettings,
        safe_start: float,
        span_sec: float,
        stage1_weight: float,
        samples_by_role: dict[RoiRole, list[FrameOcrSample]],
        frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]],
        live_active_text: dict[RoiRole, str],
        live_active_start: dict[RoiRole, float],
        live_active_conf: dict[RoiRole, list[float]],
        on_live_entry: LiveEntryCallback | None,
        ocr_frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]] | None = None,
        is_fresh_ocr: bool = True,
    ) -> None:
        resolved_feats = feats if feats is not None else []
        samples_by_role[role].append(FrameOcrSample(timestamp_sec=ts, text=text, confidence=conf))
        frame_boxes_by_role[role].append(resolved_feats)
        if is_fresh_ocr and ocr_frame_boxes_by_role is not None and resolved_feats:
            ocr_frame_boxes_by_role[role].append(resolved_feats)
        if on_live_entry is not None:
            self._update_live_stream(
                role=role,
                ts=ts,
                text=text,
                conf=conf,
                settings=settings,
                live_active_text=live_active_text,
                live_active_start=live_active_start,
                live_active_conf=live_active_conf,
                on_live_entry=on_live_entry,
            )

    def _run_stage1_sync(
        self,
        video_path: Path,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
        span_sec: float,
        stage1_weight: float,
        samples_by_role: dict[RoiRole, list[FrameOcrSample]],
        frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]],
        live_active_text: dict[RoiRole, str],
        live_active_start: dict[RoiRole, float],
        live_active_conf: dict[RoiRole, list[float]],
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
        on_live_entry: LiveEntryCallback | None,
        ocr_frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]] | None = None,
    ) -> bool:
        last_gray: dict[RoiRole, np.ndarray] = {}
        last_ocr_t: dict[RoiRole, float] = {}
        last_ocr_result: dict[RoiRole, tuple[str, float]] = {}
        last_box_result: dict[RoiRole, list[BoxFeature]] = {}

        batch_size = max(1, int(getattr(self.ocr_engine, "preferred_batch_size", 1)))
        collect_boxes = bool(
            settings.filter_background_text
            and hasattr(self.ocr_engine, "recognize_boxes_batch")
        )
        timeline: list[tuple[RoiRole, float, int | None]] = []
        pending_imgs: list[np.ndarray] = []

        def _flush_pending() -> None:
            if not timeline:
                return
            ocr_out: list[tuple[str, float]] = []
            box_out: list[list[BoxFeature]] = []
            if pending_imgs:
                if collect_boxes:
                    collect_min_conf = profile_matched_min_confidence(settings.min_confidence)
                    box_out = self.ocr_engine.recognize_boxes_batch(
                        pending_imgs, min_confidence=collect_min_conf
                    )
                    for feats in box_out:
                        if not feats:
                            ocr_out.append(("", 0.0))
                        else:
                            ocr_out.append(
                                group_boxes_reading_order(
                                    boxes=[f.box for f in feats],
                                    texts=[f.text for f in feats],
                                    scores=[f.confidence for f in feats],
                                    min_confidence=settings.min_confidence,
                                )
                            )
                else:
                    ocr_out = self._recognize_batch_compat(
                        pending_imgs, settings.min_confidence
                    )

            last_ts = safe_start
            for role, ts, img_idx in timeline:
                if img_idx is not None:
                    text, conf = ocr_out[img_idx]
                    feats = box_out[img_idx] if collect_boxes else []
                    last_ocr_result[role] = (text, conf)
                    last_box_result[role] = feats
                else:
                    text, conf = last_ocr_result.get(role, ("", 0.0))
                    feats = last_box_result.get(role, []) if collect_boxes else []
                self._emit_resolved_sample(
                    role=role,
                    ts=ts,
                    text=text,
                    conf=conf,
                    feats=feats,
                    settings=settings,
                    safe_start=safe_start,
                    span_sec=span_sec,
                    stage1_weight=stage1_weight,
                    samples_by_role=samples_by_role,
                    frame_boxes_by_role=frame_boxes_by_role,
                    live_active_text=live_active_text,
                    live_active_start=live_active_start,
                    live_active_conf=live_active_conf,
                    on_live_entry=on_live_entry,
                    ocr_frame_boxes_by_role=ocr_frame_boxes_by_role,
                    is_fresh_ocr=(img_idx is not None),
                )
                last_ts = ts
            timeline.clear()
            pending_imgs.clear()
            if on_progress and span_sec > 0:
                frac = min(1.0, max(0.0, (last_ts - safe_start) / span_sec))
                on_progress(
                    frac * stage1_weight,
                    f"{_stage1_label(settings)} ({_format_progress_tc(last_ts)})",
                )

        frame_iter = stream_roi_frames(
            video_path=video_path,
            roi_pixel_rects=pixel_rects,
            sample_fps=settings.sample_fps,
            ffmpeg_path=self.ffmpeg_path,
            start_sec=safe_start,
            end_sec=safe_end,
            cancel_event=cancel_event,
        )

        for ts, role_frames in frame_iter:
            if cancel_event is not None and cancel_event.is_set():
                return False

            for role, frame_bgr in role_frames.items():
                cur_gray = _prepare_gray(frame_bgr)
                prev_gray = last_gray.get(role)
                prev_t = last_ocr_t.get(role, -1e9)

                should_ocr = True
                if prev_gray is not None and (ts - prev_t) < settings.heartbeat_sec:
                    diff = _compute_tile_diff(prev_gray, cur_gray)
                    if diff < settings.static_diff_threshold:
                        should_ocr = False

                if should_ocr:
                    last_gray[role] = cur_gray
                    last_ocr_t[role] = ts
                    img_idx = len(pending_imgs)
                    pending_imgs.append(frame_bgr)
                    timeline.append((role, ts, img_idx))
                else:
                    timeline.append((role, ts, None))

            if len(pending_imgs) >= batch_size or (batch_size == 1 and timeline):
                _flush_pending()

        if cancel_event is not None and cancel_event.is_set():
            return False

        _flush_pending()
        return True

    def _run_stage1_async_gpu(
        self,
        video_path: Path,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
        span_sec: float,
        stage1_weight: float,
        samples_by_role: dict[RoiRole, list[FrameOcrSample]],
        frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]],
        live_active_text: dict[RoiRole, str],
        live_active_start: dict[RoiRole, float],
        live_active_conf: dict[RoiRole, list[float]],
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
        on_live_entry: LiveEntryCallback | None,
        ocr_frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]] | None = None,
    ) -> bool:
        runner = self.ocr_engine._static_coreml
        assert runner is not None
        batch_size = max(1, runner.batch_size)
        collect_boxes = bool(settings.filter_background_text)

        stop_event = threading.Event()
        stream_cancel = threading.Event()
        timeline_lock = threading.Lock()
        timeline_records: list[tuple[RoiRole, float, int | None]] = []
        ocr_results: dict[int, tuple[str, float]] = {}
        box_results: dict[int, list[BoxFeature]] = {}

        det_queue: queue.Queue[tuple[tuple[int, int], list[tuple[int, PreparedDetItem]]] | None] = (
            queue.Queue(maxsize=4)
        )
        rec_queue: queue.Queue[tuple[list[int], DetStageOutput] | None] = queue.Queue(maxsize=4)
        errors: list[BaseException] = []

        def _should_stop() -> bool:
            return stop_event.is_set() or (cancel_event is not None and cancel_event.is_set())

        def _signal_stop() -> None:
            stop_event.set()
            stream_cancel.set()

        def _safe_put(q: queue.Queue[Any], item: Any) -> bool:
            while not _should_stop():
                try:
                    q.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _send_sentinel(q: queue.Queue[Any]) -> None:
            while True:
                try:
                    q.put(None, timeout=0.05)
                    return
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass

        def _producer_read_and_det_prep() -> None:
            next_job_id = 0
            last_gray: dict[RoiRole, np.ndarray] = {}
            last_ocr_t: dict[RoiRole, float] = {}
            pending_by_bucket: dict[tuple[int, int], list[tuple[int, PreparedDetItem]]] = {}
            buffered_count = 0

            def _flush_bucket(bkey: tuple[int, int]) -> bool:
                nonlocal buffered_count
                entries = pending_by_bucket.pop(bkey, None)
                if not entries:
                    return True
                buffered_count -= len(entries)
                return _safe_put(det_queue, (bkey, entries))

            try:
                frame_iter = stream_roi_frames(
                    video_path=video_path,
                    roi_pixel_rects=pixel_rects,
                    sample_fps=settings.sample_fps,
                    ffmpeg_path=self.ffmpeg_path,
                    start_sec=safe_start,
                    end_sec=safe_end,
                    cancel_event=stream_cancel,
                )

                for ts, role_frames in frame_iter:
                    if _should_stop():
                        _signal_stop()
                        break

                    for role, frame_bgr in role_frames.items():
                        cur_gray = _prepare_gray(frame_bgr)
                        prev_gray = last_gray.get(role)
                        prev_t = last_ocr_t.get(role, -1e9)

                        should_ocr = True
                        if prev_gray is not None and (ts - prev_t) < settings.heartbeat_sec:
                            diff = _compute_tile_diff(prev_gray, cur_gray)
                            if diff < settings.static_diff_threshold:
                                should_ocr = False

                        if should_ocr:
                            item = runner.prepare_det_item(frame_bgr)
                            if item is None:
                                with timeline_lock:
                                    timeline_records.append((role, ts, -1))
                                continue

                            last_gray[role] = cur_gray
                            last_ocr_t[role] = ts
                            jid = next_job_id
                            next_job_id += 1
                            with timeline_lock:
                                timeline_records.append((role, ts, jid))

                            bkey = (item.bucket_h, item.bucket_w)
                            pending_by_bucket.setdefault(bkey, []).append((jid, item))
                            buffered_count += 1

                            if len(pending_by_bucket[bkey]) >= batch_size:
                                if not _flush_bucket(bkey):
                                    break
                            elif buffered_count >= batch_size * 2:
                                largest = max(
                                    pending_by_bucket.keys(),
                                    key=lambda k: len(pending_by_bucket[k]),
                                )
                                if not _flush_bucket(largest):
                                    break
                        else:
                            with timeline_lock:
                                timeline_records.append((role, ts, None))

                    if _should_stop():
                        break

                if not _should_stop():
                    for bkey in list(pending_by_bucket.keys()):
                        if not _flush_bucket(bkey):
                            break
            except BaseException as exc:
                errors.append(exc)
                _signal_stop()
            finally:
                _send_sentinel(det_queue)

        def _worker_det_gpu() -> None:
            try:
                while not _should_stop():
                    try:
                        payload = det_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if payload is None:
                        break
                    (bh, bw), batch_entries = payload
                    det_out = runner.run_det_stage(bh, bw, [item for _, item in batch_entries])
                    job_ids = [jid for jid, _ in batch_entries]
                    if not _safe_put(rec_queue, (job_ids, det_out)):
                        break
            except BaseException as exc:
                errors.append(exc)
                _signal_stop()
            finally:
                _send_sentinel(rec_queue)

        thread_a = threading.Thread(
            target=_producer_read_and_det_prep, name="Stage1FFmpegPrep", daemon=True
        )
        thread_b = threading.Thread(
            target=_worker_det_gpu, name="Stage1DetGPU", daemon=True
        )
        thread_a.start()
        thread_b.start()

        emit_cursor = 0
        last_ocr_result: dict[RoiRole, tuple[str, float]] = {}
        last_box_result: dict[RoiRole, list[BoxFeature]] = {}

        def _drain_ready_records() -> None:
            nonlocal emit_cursor
            latest_ts: float | None = None
            while True:
                with timeline_lock:
                    if emit_cursor >= len(timeline_records):
                        break
                    role, ts, jid = timeline_records[emit_cursor]

                if jid is None:
                    text, conf = last_ocr_result.get(role, ("", 0.0))
                    feats = last_box_result.get(role, []) if collect_boxes else []
                elif jid == -1:
                    text, conf = "", 0.0
                    feats = []
                    last_ocr_result[role] = (text, conf)
                    last_box_result[role] = feats
                else:
                    if jid not in ocr_results:
                        break
                    text, conf = ocr_results.pop(jid)
                    feats = box_results.pop(jid, []) if collect_boxes else []
                    last_ocr_result[role] = (text, conf)
                    last_box_result[role] = feats

                emit_cursor += 1
                self._emit_resolved_sample(
                    role=role,
                    ts=ts,
                    text=text,
                    conf=conf,
                    feats=feats,
                    settings=settings,
                    safe_start=safe_start,
                    span_sec=span_sec,
                    stage1_weight=stage1_weight,
                    samples_by_role=samples_by_role,
                    frame_boxes_by_role=frame_boxes_by_role,
                    live_active_text=live_active_text,
                    live_active_start=live_active_start,
                    live_active_conf=live_active_conf,
                    on_live_entry=on_live_entry,
                    ocr_frame_boxes_by_role=ocr_frame_boxes_by_role,
                    is_fresh_ocr=(jid is not None and jid != -1),
                )
                latest_ts = ts

            if latest_ts is not None and on_progress and span_sec > 0:
                frac = min(1.0, max(0.0, (latest_ts - safe_start) / span_sec))
                on_progress(
                    frac * stage1_weight,
                    f"{_stage1_label(settings)} ({_format_progress_tc(latest_ts)})",
                )

        try:
            while True:
                if _should_stop():
                    _signal_stop()
                    break
                try:
                    rec_payload = rec_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if rec_payload is None:
                    break

                job_ids, det_out = rec_payload
                if collect_boxes:
                    collect_min_conf = profile_matched_min_confidence(settings.min_confidence)
                    feat_lists = runner.run_rec_stage_with_features(
                        det_out, min_confidence=collect_min_conf
                    )
                    for jid, feats in zip(job_ids, feat_lists):
                        box_results[jid] = feats
                        if not feats:
                            ocr_results[jid] = ("", 0.0)
                        else:
                            ocr_results[jid] = group_boxes_reading_order(
                                boxes=[f.box for f in feats],
                                texts=[f.text for f in feats],
                                scores=[f.confidence for f in feats],
                                min_confidence=settings.min_confidence,
                            )
                else:
                    rec_outputs = runner.run_rec_stage(det_out)
                    for jid, (boxes, txts, scores) in zip(job_ids, rec_outputs):
                        if boxes is None or not txts or not scores:
                            ocr_results[jid] = ("", 0.0)
                        else:
                            ocr_results[jid] = group_boxes_reading_order(
                                boxes=boxes,
                                texts=txts,
                                scores=scores,
                                min_confidence=settings.min_confidence,
                            )
                _drain_ready_records()
        except BaseException as exc:
            errors.append(exc)
            _signal_stop()
        finally:
            thread_a.join(timeout=5.0)
            thread_b.join(timeout=5.0)

        if errors:
            raise errors[0]

        if _should_stop():
            return False

        _drain_ready_records()
        return True

    def _update_live_stream(
        self,
        role: RoiRole,
        ts: float,
        text: str,
        conf: float,
        settings: OcrSettings,
        live_active_text: dict[RoiRole, str],
        live_active_start: dict[RoiRole, float],
        live_active_conf: dict[RoiRole, list[float]],
        on_live_entry: LiveEntryCallback,
    ) -> None:
        clean = text.strip()
        half_step = 0.5 / max(0.2, settings.sample_fps)
        active = live_active_text.get(role)

        if not clean:
            if active:
                start_t = live_active_start.pop(role)
                confs = live_active_conf.pop(role)
                live_active_text.pop(role)
                end_t = max(start_t, ts - half_step)
                mean_conf = sum(confs) / len(confs)
                if (end_t - start_t) + 1e-4 >= settings.min_duration_sec and mean_conf >= settings.min_confidence:
                    on_live_entry(
                        SubtitleEntry(
                            role=role,
                            start_sec=start_t,
                            end_sec=end_t,
                            text=active,
                            confidence=mean_conf,
                        )
                    )
            return

        if active is None:
            live_active_text[role] = clean
            live_active_start[role] = max(0.0, ts - half_step)
            live_active_conf[role] = [conf]
        elif text_similarity(active, clean) >= settings.similarity_threshold:
            live_active_conf[role].append(conf)
        elif is_strict_line_superset(active, clean):
            live_active_conf[role].append(conf)
        elif is_strict_line_superset(clean, active) and (
            is_cross_script_line_superset(clean, active)
            or (ts - live_active_start[role]) <= 1.0
        ):
            live_active_text[role] = clean
            live_active_conf[role].append(conf)
        else:
            start_t = live_active_start[role]
            confs = live_active_conf[role]
            end_t = max(start_t, ts - half_step)
            mean_conf = sum(confs) / len(confs)
            if (end_t - start_t) + 1e-4 >= settings.min_duration_sec and mean_conf >= settings.min_confidence:
                on_live_entry(
                    SubtitleEntry(
                        role=role,
                        start_sec=start_t,
                        end_sec=end_t,
                        text=active,
                        confidence=mean_conf,
                    )
                )
            live_active_text[role] = clean
            live_active_start[role] = end_t
            live_active_conf[role] = [conf]

    def _build_boundary_chunks(
        self,
        meta: VideoMeta,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        segments_by_role: dict[RoiRole, list[CoarseSegment]],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
    ) -> tuple[list[_WindowChunk], int]:
        step_sec = 1.0 / max(0.2, settings.sample_fps)
        pad = 0.25 * step_sec
        max_end = safe_end if safe_end is not None else meta.duration_sec
        target_fps = max(15.0, min(_STAGE2_MAX_FPS, float(meta.fps or 25.0)))

        tasks_by_role: dict[RoiRole, list[_BoundaryTask]] = {}
        total_tasks = 0

        for role, segs in segments_by_role.items():
            for idx, seg in enumerate(segs):
                rep_text, _ = seg.best_text_and_confidence()

                raw_start = (
                    seg.prev_diff_t
                    if seg.prev_diff_t is not None
                    else (seg.first_seen_t - step_sec)
                )
                s_win_start = max(safe_start, raw_start - pad)
                s_win_end = (
                    min(max_end, seg.first_seen_t + pad)
                    if max_end > 0
                    else (seg.first_seen_t + pad)
                )
                if s_win_end - s_win_start > 0.04:
                    neighbor_text = (
                        segs[idx - 1].best_text_and_confidence()[0]
                        if (seg.abut_prev and idx > 0)
                        else ""
                    )
                    tasks_by_role.setdefault(role, []).append(
                        _BoundaryTask(
                            role=role,
                            seg_idx=idx,
                            edge="start",
                            win_start=s_win_start,
                            win_end=s_win_end,
                            ext_end=s_win_end + 0.04,
                            rep_text=rep_text,
                            neighbor_text=neighbor_text,
                        )
                    )
                    total_tasks += 1

                if not seg.abut_next:
                    e_win_start = max(safe_start, seg.last_seen_t - pad)
                    raw_end = (
                        seg.next_diff_t
                        if seg.next_diff_t is not None
                        else (seg.last_seen_t + step_sec)
                    )
                    e_win_end = (
                        min(max_end, raw_end + pad) if max_end > 0 else (raw_end + pad)
                    )
                    if e_win_end - e_win_start > 0.04:
                        tasks_by_role.setdefault(role, []).append(
                            _BoundaryTask(
                                role=role,
                                seg_idx=idx,
                                edge="end",
                                win_start=e_win_start,
                                win_end=e_win_end,
                                ext_end=e_win_end + 0.04,
                                rep_text=rep_text,
                            )
                        )
                        total_tasks += 1

        chunks: list[_WindowChunk] = []
        for role, rtasks in tasks_by_role.items():
            rtasks.sort(key=lambda t: (t.win_start, t.win_end))
            _, _, rw, rh = pixel_rects[role]
            frame_bytes = max(1, rw * rh * 3)
            max_chunk_sec = min(
                8.0,
                max(2.0, _STAGE2_MAX_CHUNK_BYTES / float(frame_bytes * target_fps)),
            )

            cur_chunk: _WindowChunk | None = None
            for task in rtasks:
                if cur_chunk is None:
                    cur_chunk = _WindowChunk(
                        role=role,
                        start_sec=task.win_start,
                        end_sec=task.ext_end,
                        tasks=[task],
                    )
                    continue
                new_end = max(cur_chunk.end_sec, task.ext_end)
                if (
                    task.win_start - cur_chunk.end_sec <= _STAGE2_COALESCE_GAP_SEC
                    and (new_end - cur_chunk.start_sec) <= max_chunk_sec
                ):
                    cur_chunk.end_sec = new_end
                    cur_chunk.tasks.append(task)
                else:
                    chunks.append(cur_chunk)
                    cur_chunk = _WindowChunk(
                        role=role,
                        start_sec=task.win_start,
                        end_sec=task.ext_end,
                        tasks=[task],
                    )
            if cur_chunk is not None:
                chunks.append(cur_chunk)

        role_order = {RoiRole.MAIN: 0, RoiRole.TOP_NOTE: 1}
        chunks.sort(key=lambda ch: (ch.start_sec, role_order.get(ch.role, 2)))
        return chunks, total_tasks

    def _refine_all_boundaries(
        self,
        video_path: Path,
        meta: VideoMeta,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        segments_by_role: dict[RoiRole, list[CoarseSegment]],
        profiles_by_role: dict[RoiRole, SubtitleProfile | None],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
    ) -> None:
        chunks, total = self._build_boundary_chunks(
            meta=meta,
            pixel_rects=pixel_rects,
            segments_by_role=segments_by_role,
            settings=settings,
            safe_start=safe_start,
            safe_end=safe_end,
        )
        if total == 0 or not chunks:
            return

        stage2_prefix = "阶段2/2：校准字幕时间轴"
        if on_progress:
            on_progress(0.75, f"{stage2_prefix} (0/{total})")

        done = 0
        target_batch = max(1, int(getattr(self.ocr_engine, "preferred_batch_size", 1)))
        active_states: list[_BinarySearchState] = []
        active_bytes = 0

        def _finish_task(state: _BinarySearchState) -> None:
            nonlocal done
            task = state.task
            if state.best_idx is not None:
                boundary_t = state.frames[state.best_idx][0]
            elif task.edge == "end":
                boundary_t = state.frames[-1][0]
            else:
                boundary_t = None

            if boundary_t is not None:
                segs = segments_by_role[task.role]
                seg = segs[task.seg_idx]
                if task.edge == "start":
                    seg.start_sec = boundary_t
                    if seg.abut_prev and task.seg_idx > 0:
                        segs[task.seg_idx - 1].end_sec = boundary_t
                else:
                    seg.end_sec = boundary_t

            done += 1
            if on_progress:
                pct = 0.75 + 0.25 * (done / total)
                on_progress(pct, f"{stage2_prefix} ({done}/{total})")

        def _enqueue_chunk_states(
            chunk: _WindowChunk, chunk_frames: list[tuple[float, np.ndarray]]
        ) -> None:
            nonlocal done, active_bytes
            for task in chunk.tasks:
                sub_frames = [
                    (ts, img)
                    for ts, img in chunk_frames
                    if (task.win_start - 0.025) <= ts <= (task.win_end + 0.045)
                ]
                if len(sub_frames) < 2:
                    done += 1
                    if on_progress:
                        pct = 0.75 + 0.25 * (done / total)
                        on_progress(pct, f"{stage2_prefix} ({done}/{total})")
                    continue
                active_states.append(
                    _BinarySearchState(
                        task=task,
                        frames=sub_frames,
                        lo=0,
                        hi=len(sub_frames) - 1,
                        best_idx=None,
                    )
                )
                active_bytes += sum(img.nbytes for _, img in sub_frames)

        def _estimate_frames_bytes(state: _BinarySearchState) -> int:
            return sum(img.nbytes for _, img in state.frames)

        def _recognize_stage2_states(
            states: list[_BinarySearchState], min_confidence: float
        ) -> list[tuple[str, float]]:
            out: list[tuple[str, float]] = [("", 0.0)] * len(states)
            can_filter = hasattr(self.ocr_engine, "recognize_boxes_batch")
            profiled_idx: list[int] = []
            profiled_imgs: list[np.ndarray] = []
            plain_idx: list[int] = []
            plain_imgs: list[np.ndarray] = []

            for i, st in enumerate(states):
                img = st.frames[(st.lo + st.hi) // 2][1]
                prof = profiles_by_role.get(st.task.role)
                if can_filter and prof is not None:
                    profiled_idx.append(i)
                    profiled_imgs.append(img)
                else:
                    plain_idx.append(i)
                    plain_imgs.append(img)

            if profiled_imgs:
                profile_min_conf = profile_matched_min_confidence(min_confidence)
                feat_batches = self.ocr_engine.recognize_boxes_batch(
                    profiled_imgs, min_confidence=profile_min_conf
                )
                for idx_i, feats in zip(profiled_idx, feat_batches):
                    prof = profiles_by_role[states[idx_i].task.role]
                    assert prof is not None
                    out[idx_i] = prof.filter_frame_boxes(feats, min_confidence)

            if plain_imgs:
                plain_res = self._recognize_batch_compat(plain_imgs, min_confidence)
                for idx_i, pair in zip(plain_idx, plain_res):
                    out[idx_i] = pair

            return out

        chunk_iter = iter(chunks)
        in_flight: deque[tuple[_WindowChunk, Future[list[tuple[float, np.ndarray]]]]] = deque()

        with ThreadPoolExecutor(
            max_workers=_STAGE2_PREFETCH_WORKERS, thread_name_prefix="Stage2Prefetch"
        ) as pool:
            def _fill_prefetch() -> None:
                while len(in_flight) < _STAGE2_PREFETCH_WORKERS:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    try:
                        ch = next(chunk_iter)
                    except StopIteration:
                        return
                    fut = pool.submit(
                        extract_window_frames,
                        video_path=video_path,
                        meta=meta,
                        crop_rect=pixel_rects[ch.role],
                        start_sec=ch.start_sec,
                        end_sec=ch.end_sec,
                        ffmpeg_path=self.ffmpeg_path,
                        cancel_event=cancel_event,
                        max_fps=_STAGE2_MAX_FPS,
                    )
                    in_flight.append((ch, fut))

            try:
                _fill_prefetch()
                while in_flight or active_states:
                    if cancel_event is not None and cancel_event.is_set():
                        return

                    while in_flight and (
                        len(active_states) == 0
                        or (len(active_states) < target_batch and active_bytes < _STAGE2_POOL_BYTES_CAP)
                    ):
                        ch, fut = in_flight.popleft()
                        chunk_frames = fut.result()
                        _fill_prefetch()
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        _enqueue_chunk_states(ch, chunk_frames)

                    if not active_states:
                        continue

                    ocr_out = _recognize_stage2_states(active_states, settings.min_confidence)

                    still_active: list[_BinarySearchState] = []
                    for st, (txt, _) in zip(active_states, ocr_out):
                        mid = (st.lo + st.hi) // 2
                        matched = matches_boundary_text(
                            frame_text=txt,
                            rep_text=st.task.rep_text,
                            similarity_threshold=settings.similarity_threshold,
                            neighbor_text=st.task.neighbor_text,
                        )
                        if st.task.edge == "start":
                            if matched:
                                st.best_idx = mid
                                st.hi = mid - 1
                            else:
                                st.lo = mid + 1
                        else:
                            if matched:
                                st.lo = mid + 1
                            else:
                                st.best_idx = mid
                                st.hi = mid - 1

                        if st.lo <= st.hi:
                            still_active.append(st)
                        else:
                            active_bytes = max(0, active_bytes - _estimate_frames_bytes(st))
                            _finish_task(st)

                    active_states = still_active
            finally:
                for _, fut in in_flight:
                    fut.cancel()
