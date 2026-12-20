"""Batch event views by recognition width, fuse character probabilities and resolve cut times."""

from __future__ import annotations

import os
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..models import OcrSettings, RoiRole, SubtitleEntry, VideoMeta
from . import progress
from .character_evidence import REVIEW_SCORE, GlyphLibrary, LineEvidence, measure_line, select_line
from .coreml_static import (
    REC_WIDTH_BUCKETS,
    _calc_rec_resized_w,
    decode_ctc_with_spaces,
    select_rec_width_bucket,
)
from .event_windows import AmbiguousBoundary
from .line_layout import render_lines
from .ocr_engine import OcrEngine
from .revision import revise
from .separators import SeparatorRetry, separator_retry
from .temporal_fusion import (
    AlignedLineViews,
    ConsensusLineBox,
    detect_ctc_narrow_punct_squeeze,
    fuse_aligned_ctc_probs_with_diagnostics,
    shift_rec_crop_half_stride,
    should_accept_phase_shifted_result,
)
from .text_merger import (
    matches_boundary_text,
    text_similarity,
)
from .timeline import render, transcript
from .visual_tracker import (
    VisualSubtitleEvent,
    refine_boundary_changepoint,
)

ProgressCallback = Callable[[float, str], None]


def _check_ownership(event, boxes, lines, notes):
    """A geometrically suspect line must not veto a corroborated companion."""
    if not event.disputed_bands:
        return
    warning = "文字倾斜且缺少本轨的稳定描边，请核对归属"
    for box, text in zip(boxes, lines):
        band = box.band_idx
        if band in event.disputed_bands or band not in event.tracks:
            continue
        if band < len(event.row_readings) and any(
            raw == text and raw for raw, _ in event.row_readings[band]
        ):
            notes.append(warning)
            return
    event.ownership_note = warning


@dataclass(slots=True)
class _Retry:
    role: RoiRole
    event: int
    line: AlignedLineViews
    text: str
    confidence: float
    hypothesis: SeparatorRetry | set[str] | None
    crops: list[np.ndarray]
    position: int = -1


_FusedLine = tuple[RoiRole, int, ConsensusLineBox, str, float, _Retry | None, LineEvidence]


def _predict_crop_rec_bucket(crop: np.ndarray | None) -> int:
    """Predict static recognition width bucket for a crop without resizing it."""
    if crop is None or crop.size == 0 or crop.ndim < 2:
        return REC_WIDTH_BUCKETS[0]
    ch, cw = crop.shape[:2]
    if ch <= 0 or cw <= 0:
        return REC_WIDTH_BUCKETS[0]
    return select_rec_width_bucket(_calc_rec_resized_w(ch, cw))


def _join_line_boxes_and_texts(
    line_boxes: list[ConsensusLineBox],
    line_texts: list[str],
    line_confs: list[float],
) -> tuple[str, float]:
    items: list[tuple[float, float, float, float, tuple[str, float]]] = []
    for lb, txt, conf in zip(line_boxes, line_texts, line_confs):
        cleaned = txt.strip()
        if not cleaned:
            continue
        items.append(
            (float(lb.x1), float(lb.y1), float(lb.x2), float(lb.y2), (cleaned, float(conf)))
        )
    return render_lines(items)


def read_events(
    engine: OcrEngine,
    meta: VideoMeta,
    events_by_role: dict[RoiRole, list[VisualSubtitleEvent]],
    line_views_by_role: dict[RoiRole, dict[int, list[AlignedLineViews]]],
    ambiguous_boundaries: list[AmbiguousBoundary],
    settings: OcrSettings,
    cancel_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    diagnostic=None,
    pending=None,
    counts=None,
) -> list[SubtitleEntry]:
    event_keys: list[tuple[RoiRole, int]] = [
        (role, ev_idx) for role, events in events_by_role.items() for ev_idx in range(len(events))
    ]
    total_event_crops = sum(
        len(alv.views)
        for role, ev_idx in event_keys
        for alv in line_views_by_role.get(role, {}).get(ev_idx, ())
    )
    total_amb_crops = sum(len(fc) for amb in ambiguous_boundaries for fc in amb.crops_per_frame)
    total_crops = total_event_crops + total_amb_crops
    if total_crops == 0:
        if on_progress:
            on_progress(progress.STAGE3_START, "阶段 3/3：未提取到可识别的字幕图像")
        return render(
            events_by_role, {}, settings, meta.duration_sec, diagnostic,
            pending=pending, counts=counts,
        )

    review_score = max(REVIEW_SCORE, settings.min_confidence)
    evidence: dict[tuple[RoiRole, int, int], LineEvidence] = {}
    library = GlyphLibrary()
    character = engine.character_list
    processed_crops = 0

    def _emit_stage3_progress(*, retry: bool = False) -> None:
        if on_progress:
            # Retries run between width buckets. They do not add to the
            # original image count or move the progress bar backwards.
            action = (
                "复核疑难文字与标点" if retry
                else f"多帧融合识别字幕文字（{processed_crops}/{total_crops} 张图像）"
            )
            on_progress(
                progress.fraction(
                    progress.STAGE3_START, progress.FUSION_END, processed_crops, total_crops
                ),
                f"阶段 3/3：{action}",
            )

    _emit_stage3_progress()
    decoded_lines: dict[tuple[RoiRole, int], list[tuple[ConsensusLineBox, str, float]]] = {}
    confirmed: dict[tuple[RoiRole, int], set[int]] = {}
    amb_box_decoded: dict[tuple[int, int, int], tuple[str, float]] = {}

    # Group all lines and ambiguous boundary crops by width bucket so each Rec
    # CoreML session loads at most once across the entire video.
    event_lines_by_bucket: dict[int, list[tuple[RoiRole, int, AlignedLineViews]]] = {}
    for role, ev_idx in event_keys:
        views_map = line_views_by_role.get(role)
        ev_views = views_map.pop(ev_idx, []) if views_map is not None else []
        for alv in ev_views:
            if not alv.views:
                continue
            bw = _predict_crop_rec_bucket(alv.views[0])
            event_lines_by_bucket.setdefault(bw, []).append((role, ev_idx, alv))
    line_views_by_role.clear()

    amb_items_by_bucket: dict[int, list[tuple[int, int, int, np.ndarray]]] = {}
    for a_idx, amb in enumerate(ambiguous_boundaries):
        for f_idx, frame_crops in enumerate(amb.crops_per_frame):
            if not frame_crops:
                continue
            for b_idx, crop in enumerate(frame_crops):
                bw = _predict_crop_rec_bucket(crop)
                amb_items_by_bucket.setdefault(bw, []).append((a_idx, f_idx, b_idx, crop))
        amb.crops_per_frame.clear()

    all_buckets = set(event_lines_by_bucket.keys()) | set(amb_items_by_bucket.keys())
    bucket_bytes: dict[int, int] = {}
    for bw in all_buckets:
        ev_bytes = sum(
            int(c.nbytes)
            for _, _, alv in event_lines_by_bucket.get(bw, ())
            for c in alv.views
            if c is not None
        )
        amb_bytes = sum(
            int(item[3].nbytes) for item in amb_items_by_bucket.get(bw, ()) if item[3] is not None
        )
        bucket_bytes[bw] = ev_bytes + amb_bytes

    cached_order = [int(bw) for bw in getattr(engine, "cached_rec_buckets", ())]
    seen_bw: set[int] = set()
    bucket_order: list[int] = []
    for bw in reversed(cached_order):
        if bw in all_buckets and bw not in seen_bw:
            seen_bw.add(bw)
            bucket_order.append(bw)
    uncached_buckets = [bw for bw in all_buckets if bw not in seen_bw]
    uncached_buckets.sort(key=lambda bw: (-bucket_bytes.get(bw, 0), bw))
    bucket_order.extend(uncached_buckets)

    def _fuse_event_lines(
        ready_lines: list[tuple[RoiRole, int, list[Any], AlignedLineViews]],
    ) -> list[_FusedLine]:
        out_lines: list[_FusedLine] = []
        for role, ev_idx, slice_probs, alv in ready_lines:
            try:
                txt, conf, fused_2d = fuse_aligned_ctc_probs_with_diagnostics(
                    slice_probs,
                    alv.weights,
                    character,
                    has_cleaned_view=alv.has_cleaned_view,
                )
                record = measure_line(txt, conf, fused_2d, character, alv)
                detail = separator_retry(alv, txt)
                retry_info = None
                if alv.foreground:
                    retry_info = _Retry(role, ev_idx, alv, txt, conf, None, alv.foreground)
                elif detail:
                    retry_info = _Retry(role, ev_idx, alv, txt, conf, detail, detail.crops)
                elif alv.views and (
                    suspected := detect_ctc_narrow_punct_squeeze(fused_2d, character)
                ):
                    retry_info = _Retry(
                        role,
                        ev_idx,
                        alv,
                        txt,
                        conf,
                        suspected,
                        [shift_rec_crop_half_stride(c) for c in alv.views],
                    )
                elif txt and alv.raw_view_frame_indices:
                    # Re-sample a disputed reading at a different horizontal
                    # scale. Synthetic views never count as additional frames.
                    event = events_by_role[role][ev_idx]
                    band = alv.line_box.band_idx
                    lines = [text.splitlines() for text, _ in event.readings]
                    if (
                        conf < review_score
                        or record.disputed
                        or any(band < len(parts) and parts[band] != txt for parts in lines)
                    ):
                        raw = alv.views[alv.raw_view_offset:]
                        crops = [
                            cv2.resize(im, None, fx=1.2, fy=1, interpolation=cv2.INTER_CUBIC)
                            for im in raw
                        ]
                        retry_info = _Retry(role, ev_idx, alv, txt, conf, None, crops)
            finally:
                alv.views.clear()
            out_lines.append((role, ev_idx, alv.line_box, txt, conf, retry_info, record))
        return out_lines

    def _decode_amb_subbatch(
        amb_probs: list[Any],
        amb_meta: list[tuple[int, int, int]],
    ) -> list[tuple[int, int, int, str, float]]:
        decoded: list[tuple[int, int, int, str, float]] = []
        for po, (a_idx, f_idx, b_idx) in zip(amb_probs, amb_meta):
            txt, conf = decode_ctc_with_spaces(
                po.probs[np.newaxis, ...], [po.valid_steps], character
            )[0]
            decoded.append((a_idx, f_idx, b_idx, txt, conf))
        return decoded

    n_fuse = min(4, max(1, (os.cpu_count() or 4) // 2))
    pending_fuses: deque[tuple[str, int, Future[Any]]] = deque()
    retries_by_bucket: dict[int, list[_Retry]] = {}

    def _drain_one_fuse() -> None:
        nonlocal processed_crops
        kind, n_crops, fut = pending_fuses.popleft()
        res = fut.result()
        if kind == "event":
            for role, ev_idx, lbox, txt, conf, retry_info, record in res:
                evidence[role, ev_idx, lbox.line_order] = record
                event = events_by_role[role][ev_idx]
                band = lbox.band_idx
                if 0 <= band < len(event.row_readings):
                    library.learn((role, band), record, event.row_readings[band])
                line_list = decoded_lines.setdefault((role, ev_idx), [])
                line_pos = len(line_list)
                line_list.append((lbox, txt, conf))
                if retry_info is not None:
                    retry_info.position = line_pos
                    retry_bw = _predict_crop_rec_bucket(retry_info.crops[0])
                    retries_by_bucket.setdefault(retry_bw, []).append(retry_info)
        else:
            for a_idx, f_idx, b_idx, txt, conf in res:
                amb_box_decoded[(a_idx, f_idx, b_idx)] = (txt, conf)
        processed_crops += n_crops
        _emit_stage3_progress()

    iter_bucket_fn = getattr(engine, "iter_rec_probs_bucket", None)
    run_texts_fn = getattr(engine, "run_rec_texts_batch", None)
    bs_fn = getattr(engine, "rec_batch_size_for_bucket", None)

    def _apply_retry_result(item: _Retry, probs: list[Any]) -> None:
        record = evidence[item.role, item.event, item.line.line_box.line_order]
        if item.hypothesis is None:
            # A correlated burst only verifies stability. Never add its
            # members to the primary vote count.
            votes = []
            checks = []
            for po in probs:
                candidate, quality = decode_ctc_with_spaces(
                    po.probs[np.newaxis, ...], [po.valid_steps], character
                )[0]
                checks.append((candidate, quality))
                votes.append(candidate == item.text and quality >= settings.min_confidence)
            if item.line.foreground_box is not None:
                record.masked.extend(checks)
                return
            if len(votes) >= 2 and sum(votes) > len(votes)/2:
                confirmed.setdefault((item.role, item.event), set()).add(item.line.line_box.band_idx)
            record.retry.extend(checks)
            return
        text, conf, fused = fuse_aligned_ctc_probs_with_diagnostics(
            probs, item.line.weights, character, has_cleaned_view=item.line.has_cleaned_view
        )
        record.retry.append((text, conf))
        if isinstance(item.hypothesis, SeparatorRetry):
            accept = item.hypothesis.accepts(text, conf, item.confidence)
        else:
            accept = should_accept_phase_shifted_result(
                item.text, item.confidence, text, conf, fused, character, item.hypothesis
            )
        if accept and text != item.text:
            decoded_lines[item.role, item.event][item.position] = (item.line.line_box, text, conf)

    def _run_retries_for_bucket(retry_bw: int, retry_items: list[_Retry]) -> bool:
        if not retry_items:
            return True
        _emit_stage3_progress(retry=True)
        if callable(iter_bucket_fn):
            r_counts = [len(item.crops) for item in retry_items]

            def _iter_retry_crops() -> Iterator[np.ndarray]:
                for item in retry_items:
                    crops = item.crops
                    for c in crops:
                        yield c
                    crops.clear()

            r_pos = 0
            cur_probs: list[Any] = []
            cur_need = r_counts[0]
            prob_iter = iter(iter_bucket_fn(retry_bw, _iter_retry_crops()))
            try:
                for batch_probs in prob_iter:
                    if cancel_event is not None and cancel_event.is_set():
                        return False
                    for po in batch_probs:
                        cur_probs.append(po)
                        if len(cur_probs) == cur_need:
                            _apply_retry_result(retry_items[r_pos], cur_probs)
                            r_pos += 1
                            cur_probs = []
                            cur_need = r_counts[r_pos] if r_pos < len(r_counts) else 0
            finally:
                close_fn = getattr(prob_iter, "close", None)
                if callable(close_fn):
                    close_fn()
            if r_pos != len(retry_items):
                raise RuntimeError(
                    f"Stage 3 retry streaming Rec count mismatch for bucket {retry_bw}: "
                    f"consumed {r_pos}/{len(retry_items)} lines"
                )
            return True

        sub_limit = 64 if retry_bw >= 640 else 128
        batch_items: list[_Retry] = []
        batch_crops: list[np.ndarray] = []

        def _flush_retry_batch() -> bool:
            if not batch_crops:
                return True
            if cancel_event is not None and cancel_event.is_set():
                return False
            all_probs = engine.run_rec_probs_batch(batch_crops)
            off = 0
            for item in batch_items:
                cnt = len(item.crops)
                _apply_retry_result(item, all_probs[off : off + cnt])
                item.crops.clear()
                off += cnt
            batch_items.clear()
            batch_crops.clear()
            return True

        for item in retry_items:
            if cancel_event is not None and cancel_event.is_set():
                return False
            crops = item.crops
            if batch_crops and len(batch_crops) + len(crops) > sub_limit:
                if not _flush_retry_batch():
                    return False
            batch_items.append(item)
            batch_crops.extend(crops)
            if len(batch_crops) >= sub_limit:
                if not _flush_retry_batch():
                    return False
        return _flush_retry_batch()

    with ThreadPoolExecutor(max_workers=n_fuse, thread_name_prefix="Stage3Fuse") as fuse_pool:
        try:
            for bucket_w in bucket_order:
                if cancel_event is not None and cancel_event.is_set():
                    return []

                bucket_lines = event_lines_by_bucket.pop(bucket_w, [])
                if bucket_lines:
                    if callable(iter_bucket_fn):
                        plan = [
                            (role, ev_idx, alv, len(alv.views))
                            for role, ev_idx, alv in bucket_lines
                            if alv.views
                        ]
                        del bucket_lines

                        def _iter_bucket_crops() -> Iterator[np.ndarray]:
                            for _, _, alv, _ in plan:
                                for crop in alv.views:
                                    yield crop

                        plan_pos = 0
                        cur_probs: list[Any] = []
                        cur_need = plan[0][3] if plan else 0
                        prob_iter = iter(iter_bucket_fn(bucket_w, _iter_bucket_crops()))
                        try:
                            for batch_probs in prob_iter:
                                if cancel_event is not None and cancel_event.is_set():
                                    return []
                                ready_items: list[
                                    tuple[RoiRole, int, list[Any], AlignedLineViews]
                                ] = []
                                ready_crops = 0
                                for po in batch_probs:
                                    cur_probs.append(po)
                                    if len(cur_probs) == cur_need:
                                        role, ev_idx, alv, _ = plan[plan_pos]
                                        ready_items.append((role, ev_idx, cur_probs, alv))
                                        ready_crops += cur_need
                                        plan_pos += 1
                                        cur_probs = []
                                        cur_need = plan[plan_pos][3] if plan_pos < len(plan) else 0
                                if ready_items:
                                    fut = fuse_pool.submit(_fuse_event_lines, ready_items)
                                    pending_fuses.append(("event", ready_crops, fut))
                                    while len(pending_fuses) >= 2:
                                        if cancel_event is not None and cancel_event.is_set():
                                            return []
                                        _drain_one_fuse()
                        finally:
                            close_fn = getattr(prob_iter, "close", None)
                            if callable(close_fn):
                                close_fn()
                        if plan_pos != len(plan):
                            raise RuntimeError(
                                f"Stage 3 streaming Rec count mismatch for bucket {bucket_w}: "
                                f"consumed {plan_pos}/{len(plan)} lines"
                            )
                    else:
                        sub_limit = 64 if bucket_w >= 640 else 128
                        chunk_crops: list[np.ndarray] = []
                        chunk_meta: list[tuple[RoiRole, int, int, int, AlignedLineViews]] = []

                        def _flush_event_subbatch() -> bool:
                            if not chunk_crops:
                                return True
                            if cancel_event is not None and cancel_event.is_set():
                                return False
                            n_c = len(chunk_crops)
                            chunk_probs = engine.run_rec_probs_batch(chunk_crops)
                            ready_items = [
                                (
                                    role,
                                    ev_idx,
                                    chunk_probs[start_i : start_i + count],
                                    alv,
                                )
                                for role, ev_idx, start_i, count, alv in chunk_meta
                            ]
                            del chunk_probs
                            fut = fuse_pool.submit(_fuse_event_lines, ready_items)
                            pending_fuses.append(("event", n_c, fut))
                            chunk_crops.clear()
                            chunk_meta.clear()
                            while len(pending_fuses) >= 2:
                                if cancel_event is not None and cancel_event.is_set():
                                    return False
                                _drain_one_fuse()
                            return True

                        for role, ev_idx, alv in bucket_lines:
                            if cancel_event is not None and cancel_event.is_set():
                                return []
                            if chunk_crops and len(chunk_crops) + len(alv.views) > sub_limit:
                                if not _flush_event_subbatch():
                                    return []
                            start_i = len(chunk_crops)
                            chunk_crops.extend(alv.views)
                            chunk_meta.append((role, ev_idx, start_i, len(alv.views), alv))
                            if len(chunk_crops) >= sub_limit:
                                if not _flush_event_subbatch():
                                    return []

                        if not _flush_event_subbatch():
                            return []
                        del chunk_crops, chunk_meta, bucket_lines

                    while pending_fuses:
                        if cancel_event is not None and cancel_event.is_set():
                            return []
                        _drain_one_fuse()

                same_bw_retries = retries_by_bucket.pop(bucket_w, [])
                if same_bw_retries:
                    if not _run_retries_for_bucket(bucket_w, same_bw_retries):
                        return []
                    if processed_crops < total_crops:
                        _emit_stage3_progress()

                amb_items = amb_items_by_bucket.pop(bucket_w, [])
                if amb_items:
                    if callable(run_texts_fn):
                        while pending_fuses:
                            if cancel_event is not None and cancel_event.is_set():
                                return []
                            _drain_one_fuse()
                        bs = int(bs_fn(bucket_w)) if callable(bs_fn) else 16
                        amb_chunk = max(32, bs * 8)
                        amb_q = deque(amb_items)
                        amb_items.clear()
                        while amb_q:
                            if cancel_event is not None and cancel_event.is_set():
                                return []
                            amb_crops: list[np.ndarray] = []
                            amb_meta: list[tuple[int, int, int]] = []
                            while amb_q and len(amb_crops) < amb_chunk:
                                a_idx, f_idx, b_idx, crop = amb_q.popleft()
                                amb_crops.append(crop)
                                amb_meta.append((a_idx, f_idx, b_idx))
                            decoded = run_texts_fn(amb_crops)
                            del amb_crops
                            for (a_idx, f_idx, b_idx), (txt, conf) in zip(amb_meta, decoded):
                                amb_box_decoded[(a_idx, f_idx, b_idx)] = (
                                    txt,
                                    float(conf),
                                )
                            processed_crops += len(amb_meta)
                            _emit_stage3_progress()
                    else:
                        sub_limit = 64 if bucket_w >= 640 else 128
                        for a_start in range(0, len(amb_items), sub_limit):
                            if cancel_event is not None and cancel_event.is_set():
                                return []
                            sub_amb = amb_items[a_start : a_start + sub_limit]
                            amb_crops = [item[3] for item in sub_amb]
                            amb_meta = [(item[0], item[1], item[2]) for item in sub_amb]
                            amb_probs = engine.run_rec_probs_batch(amb_crops)
                            fut = fuse_pool.submit(_decode_amb_subbatch, amb_probs, amb_meta)
                            pending_fuses.append(("amb", len(amb_crops), fut))
                            while len(pending_fuses) >= 2:
                                if cancel_event is not None and cancel_event.is_set():
                                    return []
                                _drain_one_fuse()

            while pending_fuses:
                if cancel_event is not None and cancel_event.is_set():
                    return []
                _drain_one_fuse()

            for rem_bw in sorted(retries_by_bucket):
                if cancel_event is not None and cancel_event.is_set():
                    return []
                if not _run_retries_for_bucket(rem_bw, retries_by_bucket.pop(rem_bw)):
                    return []
        finally:
            for _, _, fut in pending_fuses:
                fut.cancel()

    if on_progress:
        on_progress(progress.FUSION_END, "阶段 3/3：比对并确定最终文字")
    event_texts: dict[tuple[RoiRole, int], tuple[str, float, list[ConsensusLineBox]]] = {}
    for role, events in events_by_role.items():
        for ev_idx in range(len(events)):
            parts = sorted(
                decoded_lines.get((role, ev_idx), []),
                key=lambda p: p[0].line_order,
            )
            if not parts:
                continue
            lboxes = [p[0] for p in parts]
            ltexts = [p[1] for p in parts]
            lconfs = [p[2] for p in parts]
            joined_txt, mean_conf = _join_line_boxes_and_texts(lboxes, ltexts, lconfs)
            event = events[ev_idx]
            raw_fusion = joined_txt, mean_conf
            records = [evidence[role, ev_idx, box.line_order] for box in lboxes]
            notes = [r.note() for r in records if r.disputed]
            sources = []
            lines = joined_txt.splitlines()
            if (
                len(lines) == len(parts) == len(event.row_readings)
                and [box.band_idx for box in lboxes] == list(range(len(lines)))
            ):
                # Only recombine rows that were observed together in this
                # event. A partial observation cannot shift row indices.
                checked = confirmed.get((role, ev_idx), set())
                selected = []
                for j, line in enumerate(lines):
                    initial = event.row_readings[j]
                    common = event.common_readings[j] if j < len(event.common_readings) else []
                    if lboxes[j].isolated:
                        # A read spanning the rejected margins is not a
                        # competing transcription of the same pixels.
                        initial, common = [], []
                    choice, source = select_line(
                        records[j], initial, common, (line, lconfs[j]), j in checked,
                        library, (role, j), resolve=transcript,
                    )
                    if source == "unresolved_foreground":
                        # Failure of an alternate rendering alone is not
                        # evidence against the location of the original.
                        notes.append("前景复读存在分歧，请核对原文")
                    if source == "scale_conflict":
                        notes.append(f"缩放复读存在分歧，另一读法为「{records[j].retry[0][0]}」")
                    sources.append(source)
                    selected.append(choice)
                joined_txt = "\n".join(t for t, _ in selected)
                mean_conf = sum(c for _, c in selected) / len(selected)
            else:
                joined_txt, mean_conf = transcript(event.readings, joined_txt, mean_conf)
            _check_ownership(event, lboxes, ltexts, notes)
            if mean_conf < REVIEW_SCORE:
                notes.append("文字置信度低于 95%")
            event.review_note = "，".join(dict.fromkeys(notes))
            if diagnostic:
                diagnostic(
                    "readout", role=role, index=ev_idx, start=event.start_sec, end=event.end_sec,
                    fused=raw_fusion[0], confidence=raw_fusion[1], initial=event.row_readings,
                    common=getattr(event, "common_readings", []),
                    presence=getattr(event, "presence", None),
                    verified=sorted(confirmed.get((role, ev_idx), ())),
                    evidence=[r.summary() for r in records],
                    selected=joined_txt, score=mean_conf, sources=sources,
                    disputed_bands=sorted(event.disputed_bands),
                    ownership=event.ownership_note,
                )
            if joined_txt:
                event_texts[(role, ev_idx)] = (joined_txt, mean_conf, lboxes)

    if on_progress and settings.enable_boundary_refine:
        on_progress(progress.TIMING_START, "阶段 3/3：校正分句与起止时间")
    # Refine any visually ambiguous transitions from bucketed GPU Rec results
    if total_amb_crops > 0 and ambiguous_boundaries:
        amb_frame_texts: dict[tuple[int, int], str] = {}
        for a_idx, amb in enumerate(ambiguous_boundaries):
            n_boxes = len(amb.line_boxes)
            for f_idx in range(len(amb.timestamps)):
                if (a_idx, f_idx, 0) not in amb_box_decoded:
                    continue
                f_txts: list[str] = []
                f_confs: list[float] = []
                for b_idx in range(n_boxes):
                    txt, conf = amb_box_decoded.get((a_idx, f_idx, b_idx), ("", 0.0))
                    f_txts.append(txt)
                    f_confs.append(conf)
                joined, _ = _join_line_boxes_and_texts(amb.line_boxes, f_txts, f_confs)
                amb_frame_texts[(a_idx, f_idx)] = joined

        for a_idx, amb in enumerate(ambiguous_boundaries):
            n_f = len(amb.timestamps)
            if n_f < 2:
                continue
            events = events_by_role[amb.role]
            texts = [amb_frame_texts.get((a_idx, fi), "") for fi in range(n_f)]

            if amb.mode == "appear" and amb.right_idx is not None:
                rep_r = event_texts.get((amb.role, amb.right_idx), ("", 0.0, []))[0]
                if not rep_r:
                    continue
                s_r = np.array(
                    [
                        1.0
                        if matches_boundary_text(ft, rep_r, settings.similarity_threshold)
                        else (text_similarity(ft, rep_r, fold_cjk_variants=True) if ft else 0.0)
                        for ft in texts
                    ],
                    dtype=np.float32,
                )
                b_ts, new_margin = refine_boundary_changepoint(
                    amb.timestamps, None, s_r, mode="appear", thresh=0.52
                )
                ev_r = events[amb.right_idx]
                if new_margin > amb.old_margin and b_ts <= ev_r.last_seen_t + 0.04:
                    ev_r.start_sec = max(0.0, b_ts)
            elif amb.mode == "disappear" and amb.left_idx is not None:
                rep_l = event_texts.get((amb.role, amb.left_idx), ("", 0.0, []))[0]
                if not rep_l:
                    continue
                s_l = np.array(
                    [
                        1.0
                        if matches_boundary_text(ft, rep_l, settings.similarity_threshold)
                        else (text_similarity(ft, rep_l, fold_cjk_variants=True) if ft else 0.0)
                        for ft in texts
                    ],
                    dtype=np.float32,
                )
                b_ts, new_margin = refine_boundary_changepoint(
                    amb.timestamps, s_l, None, mode="disappear", thresh=0.52
                )
                ev_l = events[amb.left_idx]
                if new_margin > amb.old_margin and b_ts >= ev_l.first_seen_t - 0.04:
                    if b_ts == amb.timestamps[-1] and s_l[-1] >= 0.52:
                        # No observation of the disappearance. Keep the
                        # existing right-censored estimate.
                        continue
                    ev_l.end_sec = min(meta.duration_sec, b_ts) if meta.duration_sec > 0.0 else b_ts
            elif amb.mode == "switch" and amb.left_idx is not None and amb.right_idx is not None:
                seam = events[amb.left_idx].seam
                if seam is not None and seam.blank:
                    continue
                rep_l = event_texts.get((amb.role, amb.left_idx), ("", 0.0, []))[0]
                rep_r = event_texts.get((amb.role, amb.right_idx), ("", 0.0, []))[0]
                if not rep_l or not rep_r:
                    continue
                s_l = np.array(
                    [
                        text_similarity(ft, rep_l, fold_cjk_variants=True) if ft else 0.0
                        for ft in texts
                    ],
                    dtype=np.float32,
                )
                s_r = np.array(
                    [
                        text_similarity(ft, rep_r, fold_cjk_variants=True) if ft else 0.0
                        for ft in texts
                    ],
                    dtype=np.float32,
                )
                b_ts, new_margin = refine_boundary_changepoint(
                    amb.timestamps, s_l, s_r, mode="switch", thresh=0.52
                )
                ev_l = events[amb.left_idx]
                ev_r = events[amb.right_idx]
                if new_margin > amb.old_margin and (ev_l.first_seen_t - 0.04) <= b_ts <= (
                    ev_r.last_seen_t + 0.04
                ):
                    ev_l.end_sec = b_ts
                    ev_r.start_sec = b_ts

    if settings.enable_boundary_refine:
        events_by_role, event_texts = revise(events_by_role, event_texts, diagnostic)
    if on_progress:
        on_progress(progress.OUTPUT_START, "阶段 3/3：筛选并生成字幕结果")
    return render(
        events_by_role, event_texts, settings, meta.duration_sec, diagnostic,
        pending=pending, counts=counts,
    )
