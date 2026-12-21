"""Plan bounded decode windows and measure event boundaries and aligned line views."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..models import OcrSettings, RoiRole, VideoMeta
from . import progress
from .coreml_static import (
    downscale_crop_for_rec,
)
from .ffmpeg import (
    extract_single_frame,
    extract_window_frames,
)
from .foreground import separate
from .line_layout import group_items_into_lines
from .revision import check_interval, centered_crop, isolate_foreground, measure_seam
from .temporal_fusion import (
    AlignedLineViews,
    ConsensusLineBox,
    compute_consensus_line_boxes,
    refine_line_boxes_with_frames,
    synthesize_aligned_line_views,
)
from .visual_tracker import (
    VisualSubtitleEvent,
    build_stroke_template,
    compute_window_gradients,
    is_vertically_scrolling_event,
    refine_boundary_changepoint,
    score_gradients_against_template,
    score_window_against_template,
)
from .win_gpu import get_total_ram_bytes

ProgressCallback = Callable[[float, str], None]

_STAGE2_WORKERS = 4
_STAGE2_PREFETCH = 4
_STAGE2_COALESCE_GAP_SEC = 2.5
_STAGE2_MAX_CHUNK_SPAN_SEC = 16.0
_STAGE2_MAX_FPS = 25.0
_AMBIGUOUS_MARGIN_THRESH = 0.15
_FRAME_MATCH_TIE_EPS_SEC = 1e-6


def _select_nearest_frame_index(
    frame_ts_arr: np.ndarray,
    target_t: float,
    tie_eps: float = _FRAME_MATCH_TIE_EPS_SEC,
) -> int:
    """Select index of frame closest to ``target_t``; break ties deterministically toward earlier timestamp."""
    dists = np.abs(frame_ts_arr - float(target_t))
    min_dist = float(np.min(dists))
    tied = np.flatnonzero(dists <= min_dist + tie_eps)
    if tied.size == 1:
        return int(tied[0])
    best_sub = int(np.argmin(frame_ts_arr[tied]))
    return int(tied[best_sub])


def _resolve_stage2_max_kept_bytes() -> int:
    """Scale Stage 2 per-chunk kept frame budget with physical RAM."""
    if get_total_ram_bytes() >= 16 * 1024 * 1024 * 1024:
        return 384 * 1024 * 1024
    return 192 * 1024 * 1024


def _resolve_stage2_max_pending_bytes() -> int:
    """Cap Stage 2 pending raw-frame compute bytes according to physical RAM."""
    if get_total_ram_bytes() >= 16 * 1024 * 1024 * 1024:
        return 512 * 1024 * 1024
    return 256 * 1024 * 1024


@dataclass(slots=True)
class _BoundaryTask:
    task_id: int
    mode: str  # "appear" | "disappear" | "switch"
    left_idx: int | None
    right_idx: int | None
    win_start: float
    win_end: float


@dataclass(slots=True)
class _FetchChunk:
    start_sec: float
    end_sec: float
    keep_ranges: list[tuple[float, float]] = field(default_factory=list)
    interior_targets: list[tuple[int, float]] = field(default_factory=list)
    checks: list[tuple[int, float, float, bool]] = field(default_factory=list)
    scroll_probes: list[tuple[int, float]] = field(default_factory=list)
    boundary_tasks: list[_BoundaryTask] = field(default_factory=list)


def _merge_time_ranges(
    ranges: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], float]:
    """Merge overlapping [start, end] time ranges and return ``(merged, total_span_sec)``."""
    ordered = sorted((float(s), float(e)) for s, e in ranges if float(e) >= float(s))
    if not ordered:
        return [], 0.0
    merged: list[tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    total_span = sum(e - s for s, e in merged)
    return merged, total_span


def _build_stage2_interior_targets(
    ev: VisualSubtitleEvent,
    step_sec: float,
    target_min: int = 5,
    max_samples: int = 11,
) -> list[float]:
    """Densify Stage 2 interior fetch timestamps along contiguous Stage-1 spans for short/medium cues."""
    base = list(ev.interior_timestamps)
    if len(base) >= target_min or len(ev.timestamps) < 3:
        return base

    ts = sorted(float(t) for t in ev.timestamps)
    span = ts[-1] - ts[0]
    if span < 0.20:
        return base

    margin = min(0.10, 0.20 * span) if float(step_sec) <= 0.12 else min(0.06, 0.15 * span)
    safe_lo = ts[0] + margin
    safe_hi = ts[-1] - margin
    if safe_hi <= safe_lo + 0.06:
        return base

    contig_tol = max(0.08, 1.25 * float(step_sec)) + 1e-6
    raw_runs: list[tuple[float, float]] = []
    run_s = ts[0]
    run_e = ts[0]
    for t in ts[1:]:
        if (t - run_e) <= contig_tol:
            run_e = t
        else:
            raw_runs.append((run_s, run_e))
            run_s = t
            run_e = t
    raw_runs.append((run_s, run_e))

    segments: list[tuple[float, float]] = []
    for a, b in raw_runs:
        ca = max(safe_lo, a)
        cb = min(safe_hi, b)
        if cb > ca + 1e-4:
            segments.append((ca, cb))

    if not segments:
        return base

    total_len = sum(b - a for a, b in segments)
    if total_len < 0.12:
        return base

    desired = min(max_samples, target_min, int(total_len / 0.08) + 1)
    if desired <= len(base):
        return base

    out: list[float] = []
    for pos in np.linspace(0.0, total_len, desired):
        rem = float(pos)
        chosen = segments[-1][1]
        for a, b in segments:
            seg_len = b - a
            if rem <= seg_len + 1e-9:
                chosen = min(b, max(a, a + rem))
                break
            rem -= seg_len
        t_val = round(chosen, 4)
        if not out or abs(t_val - out[-1]) > 1e-4:
            out.append(t_val)
    return out if len(out) > len(base) else base


def _needs_stage2_scroll_probe(ev: VisualSubtitleEvent) -> bool:
    """Return True if an event is too brief or vertically shifting to skip Stage-2 scroll check."""
    if len(ev.timestamps) < 3 or (ev.last_seen_t - ev.first_seen_t) < 0.45:
        return True
    if len(ev.band_boxes_per_frame) < 3:
        return True
    per_band_cys: dict[int, list[float]] = {}
    for frame_map in ev.band_boxes_per_frame:
        for b_idx, boxes in frame_map.items():
            if not boxes:
                continue
            y1 = min(float(b.y1) for b in boxes)
            y2 = max(float(b.y2) for b in boxes)
            per_band_cys.setdefault(b_idx, []).append(0.5 * (y1 + y2))
    multi_frame_bands = [cys for cys in per_band_cys.values() if len(cys) >= 3]
    if not multi_frame_bands:
        return True
    return any((max(cys) - min(cys)) > 0.025 for cys in multi_frame_bands)


@dataclass(slots=True)
class AmbiguousBoundary:
    role: RoiRole
    mode: str
    left_idx: int | None
    right_idx: int | None
    timestamps: list[float]
    line_boxes: list[ConsensusLineBox]
    crops_per_frame: list[list[np.ndarray]]
    old_margin: float


def _crop_frame_for_boxes(
    frame_bgr: np.ndarray, line_boxes: list[ConsensusLineBox]
) -> list[np.ndarray]:
    fh, fw = frame_bgr.shape[:2]
    crops: list[np.ndarray] = []
    for lb in line_boxes:
        x1 = max(0, min(fw - 1, int(lb.x1)))
        y1 = max(0, min(fh - 1, int(lb.y1)))
        x2 = max(x1 + 1, min(fw, int(lb.x2)))
        y2 = max(y1 + 1, min(fh, int(lb.y2)))
        # Must copy=True: slice may be C-contiguous (e.g. full-width crop) and pin whole frame.
        crops.append(np.array(frame_bgr[y1:y2, x1:x2], dtype=np.uint8, copy=True))
    return crops


def _boxes_same_row_overlap(a: ConsensusLineBox, b: ConsensusLineBox) -> bool:
    """Return True when two boxes sit on the same visual line with significant horizontal overlap."""
    v_ov = min(a.y2, b.y2) - max(a.y1, b.y1)
    min_h = max(1, min(a.y2 - a.y1, b.y2 - b.y1))
    if v_ov < 0.5 * min_h:
        return False
    h_ov = min(a.x2, b.x2) - max(a.x1, b.x1)
    min_w = max(1, min(a.x2 - a.x1, b.x2 - b.x1))
    return h_ov >= 0.3 * min_w


def _merge_switch_line_boxes(
    left_boxes: list[ConsensusLineBox],
    right_boxes: list[ConsensusLineBox],
) -> list[ConsensusLineBox]:
    """Merge matching row boxes across an A->B switch without combining distinct vertical lines."""
    if not left_boxes and not right_boxes:
        return []
    merged: list[ConsensusLineBox] = []
    used_right: set[int] = set()

    for lb in left_boxes:
        best_r_idx = -1
        best_ov = 0
        for r_idx, rb in enumerate(right_boxes):
            if r_idx in used_right:
                continue
            if _boxes_same_row_overlap(lb, rb):
                ov = max(0, min(lb.x2, rb.x2) - max(lb.x1, rb.x1))
                if ov > best_ov:
                    best_ov = ov
                    best_r_idx = r_idx
        if best_r_idx >= 0:
            rb = right_boxes[best_r_idx]
            used_right.add(best_r_idx)
            merged.append(
                ConsensusLineBox(
                    band_idx=lb.band_idx,
                    line_order=0,
                    x1=min(lb.x1, rb.x1),
                    y1=min(lb.y1, rb.y1),
                    x2=max(lb.x2, rb.x2),
                    y2=max(lb.y2, rb.y2),
                    polarity=lb.polarity,
                )
            )
        else:
            merged.append(lb)

    for r_idx, rb in enumerate(right_boxes):
        if r_idx not in used_right:
            merged.append(rb)

    # Deduplicate near-identical single-line boxes and sort top-to-bottom, left-to-right
    deduped: list[ConsensusLineBox] = []
    for cand in merged:
        is_dup = False
        cand_area = max(1, (cand.x2 - cand.x1) * (cand.y2 - cand.y1))
        for existing in deduped:
            ix1 = max(cand.x1, existing.x1)
            iy1 = max(cand.y1, existing.y1)
            ix2 = min(cand.x2, existing.x2)
            iy2 = min(cand.y2, existing.y2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            ex_area = max(1, (existing.x2 - existing.x1) * (existing.y2 - existing.y1))
            if inter / float(max(1, cand_area + ex_area - inter)) >= 0.85:
                is_dup = True
                break
        if not is_dup:
            deduped.append(cand)

    grouped = group_items_into_lines(
        [(float(b.x1), float(b.y1), float(b.x2), float(b.y2), b) for b in deduped]
    )
    ordered: list[ConsensusLineBox] = []
    order_idx = 0
    for line in grouped:
        line.sort(key=lambda it: (it[0], 0.5 * (it[1] + it[3])))
        for _, _, _, _, b in line:
            ordered.append(
                ConsensusLineBox(
                    band_idx=b.band_idx,
                    line_order=order_idx,
                    x1=b.x1,
                    y1=b.y1,
                    x2=b.x2,
                    y2=b.y2,
                    polarity=b.polarity,
                )
            )
            order_idx += 1
    return ordered


def plan_windows(
    meta: VideoMeta,
    crop_rect: tuple[int, int, int, int],
    events: list[VisualSubtitleEvent],
    settings: OcrSettings,
    safe_start: float,
    safe_end: float | None,
) -> tuple[list[_FetchChunk], dict[int, int], dict[int, int]]:
    if not events:
        return [], {}, {}

    step_sec = 1.0 / max(0.2, float(settings.sample_fps))
    b_half = min(0.30, max(0.14, 1.40 * step_sec))
    edge_pad_out = min(0.12, max(0.08, 0.70 * step_sec))
    edge_pad_in = min(0.15, max(0.09, 0.85 * step_sec))
    max_end = (
        safe_end
        if safe_end is not None
        else (
            meta.duration_sec
            if meta.duration_sec > 0.0
            else max(ev.end_sec for ev in events) + step_sec + b_half
        )
    )
    _, _, roi_w, roi_h = crop_rect
    frame_bytes = max(1, roi_w * roi_h * 3)
    target_fps = max(15.0, min(_STAGE2_MAX_FPS, float(meta.fps or 25.0)))
    max_kept_bytes = _resolve_stage2_max_kept_bytes()
    int_keep_half = max(0.03, 0.75 / target_fps)

    # Collect raw intervals (start, end, keep_start, keep_end, kind, payload)
    raw_intervals: list[tuple[float, float, float, float, str, Any]] = []
    boundary_tasks: list[_BoundaryTask] = []

    for idx, ev in enumerate(events):
        targets = _build_stage2_interior_targets(ev, step_sec)
        probe_t = float(ev.timestamps[0]) if ev.timestamps else float(ev.first_seen_t)
        for t_i, t in enumerate(targets):
            ws = max(safe_start, min(t - 0.05, max_end - 0.11))
            we = min(max_end, max(t + 0.06, ws + 0.11))
            ks = max(safe_start, float(t) - int_keep_half)
            ke = min(max_end, float(t) + int_keep_half)
            if t_i == 0 and (
                (settings.filter_background_text and _needs_stage2_scroll_probe(ev))
                or (ev.readings and len(ev.timestamps) == 1)
            ):
                ws = max(safe_start, min(ws, probe_t - 0.16))
                we = min(max_end, max(we, probe_t + 0.16))
                ks = max(safe_start, min(ks, probe_t - 0.16))
                ke = min(max_end, max(ke, probe_t + 0.16))
                payload: Any = (idx, float(t), probe_t)
            else:
                payload = (idx, float(t), None)
            if we > ws + 0.01 and ke >= ks:
                raw_intervals.append((ws, we, ks, ke, "int", payload))

        if not settings.enable_boundary_refine:
            continue

        checks = [(lo, hi, False) for lo, hi in ev.probes]
        if ev.check_next and idx + 1 < len(events):
            checks.append((ev.last_seen_t, events[idx+1].first_seen_t, True))
        for lo, hi, across in checks:
            ws = max(safe_start, lo - 1 / target_fps)
            we = min(max_end, hi + 1 / target_fps)
            raw_intervals.append((ws, we, ws, we, "check", (idx, lo, hi, across)))
        if not ev.abut_prev:
            raw_start = (
                ev.prev_diff_t if ev.prev_diff_t is not None else (ev.first_seen_t - step_sec)
            )
            ws = max(safe_start, min(ev.start_sec - b_half, raw_start - edge_pad_out))
            we = min(max_end, max(ev.start_sec + b_half, ev.first_seen_t + edge_pad_in))
            if idx > 0 and events[idx - 1].last_seen_t + 0.08 < ev.first_seen_t:
                ws = max(ws, events[idx - 1].last_seen_t + 0.04)
            if ev.abut_next and idx + 1 < len(events):
                upper_lim = 0.5 * (ev.last_seen_t + events[idx + 1].first_seen_t)
            elif idx + 1 < len(events):
                upper_lim = events[idx + 1].first_seen_t - 0.04
            else:
                upper_lim = ev.last_seen_t + 0.12
            we = min(max_end, we, max(ev.first_seen_t + 0.04, upper_lim))
            if we - ws > 0.05:
                tid = len(boundary_tasks)
                bt = _BoundaryTask(
                    task_id=tid,
                    mode="appear",
                    left_idx=None,
                    right_idx=idx,
                    win_start=ws,
                    win_end=we,
                )
                boundary_tasks.append(bt)
                ks = max(safe_start, bt.win_start - 0.04)
                ke = min(max_end, bt.win_end + 0.06)
                raw_intervals.append((ws, min(max_end, we + 0.04), ks, ke, "bnd", bt))

        if ev.abut_next and idx + 1 < len(events):
            nxt = events[idx + 1]
            mid_t = 0.5 * (ev.last_seen_t + nxt.first_seen_t)
            ws = max(
                safe_start,
                ev.first_seen_t - 0.02,
                min(mid_t - b_half, ev.last_seen_t - edge_pad_in),
            )
            we = min(
                max_end,
                nxt.last_seen_t + 0.02,
                max(mid_t + b_half, nxt.first_seen_t + edge_pad_in),
            )
            if we - ws > 0.05:
                tid = len(boundary_tasks)
                bt = _BoundaryTask(
                    task_id=tid,
                    mode="switch",
                    left_idx=idx,
                    right_idx=idx + 1,
                    win_start=ws,
                    win_end=we,
                )
                boundary_tasks.append(bt)
                ks = max(safe_start, bt.win_start - 0.04)
                ke = min(max_end, bt.win_end + 0.06)
                raw_intervals.append((ws, min(max_end, we + 0.04), ks, ke, "bnd", bt))
        elif not ev.abut_next:
            raw_end = ev.next_diff_t if ev.next_diff_t is not None else (ev.last_seen_t + step_sec)
            ws = max(safe_start, min(ev.end_sec - b_half, ev.last_seen_t - edge_pad_in))
            we = min(max_end, max(ev.end_sec + b_half, raw_end + edge_pad_out))
            if idx > 0 and not ev.abut_prev:
                lower_lim = events[idx - 1].last_seen_t + 0.04
            else:
                lower_lim = ev.first_seen_t - 0.02
            ws = max(safe_start, ws, min(ev.last_seen_t - 0.04, lower_lim))
            if idx + 1 < len(events):
                we = min(
                    max_end,
                    we,
                    max(ev.last_seen_t + 0.05, events[idx + 1].first_seen_t - 0.04),
                )
            if we - ws > 0.05:
                tid = len(boundary_tasks)
                bt = _BoundaryTask(
                    task_id=tid,
                    mode="disappear",
                    left_idx=idx,
                    right_idx=None,
                    win_start=ws,
                    win_end=we,
                )
                boundary_tasks.append(bt)
                ks = max(safe_start, bt.win_start - 0.04)
                ke = min(max_end, bt.win_end + 0.06)
                raw_intervals.append((ws, min(max_end, we + 0.04), ks, ke, "bnd", bt))

    if not raw_intervals:
        return [], {}, {}

    raw_intervals.sort(key=lambda item: (item[0], item[1]))
    chunks: list[_FetchChunk] = []
    int_chunk_sets: dict[int, set[int]] = {}
    bt_ref_count: dict[int, int] = {}

    cur_chunk: _FetchChunk | None = None
    for ws, we, ks, ke, kind, payload in raw_intervals:
        item_start = min(ws, ks)
        item_end = min(max_end, max(we, ke + 0.02))
        if cur_chunk is None:
            init_ranges, _ = _merge_time_ranges([(ks, ke)])
            cur_chunk = _FetchChunk(
                start_sec=item_start,
                end_sec=item_end,
                keep_ranges=init_ranges,
            )
        else:
            new_start = min(cur_chunk.start_sec, item_start)
            new_end = max(cur_chunk.end_sec, item_end)
            cand_ranges, kept_span_sec = _merge_time_ranges([*cur_chunk.keep_ranges, (ks, ke)])
            est_kept_bytes = kept_span_sec * target_fps * float(frame_bytes)
            if (
                ws - cur_chunk.end_sec <= _STAGE2_COALESCE_GAP_SEC
                and (new_end - new_start) <= _STAGE2_MAX_CHUNK_SPAN_SEC
                and est_kept_bytes <= float(max_kept_bytes)
            ):
                cur_chunk.start_sec = new_start
                cur_chunk.end_sec = new_end
                cur_chunk.keep_ranges = cand_ranges
            else:
                chunks.append(cur_chunk)
                init_ranges, _ = _merge_time_ranges([(ks, ke)])
                cur_chunk = _FetchChunk(
                    start_sec=item_start,
                    end_sec=item_end,
                    keep_ranges=init_ranges,
                )

        c_idx = len(chunks)
        if kind == "check":
            cur_chunk.checks.append(payload)
            int_chunk_sets.setdefault(payload[0], set()).add(c_idx)
        elif kind == "int":
            ev_idx, t, maybe_probe_t = payload
            cur_chunk.interior_targets.append((ev_idx, t))
            int_chunk_sets.setdefault(ev_idx, set()).add(c_idx)
            if maybe_probe_t is not None:
                cur_chunk.scroll_probes.append((ev_idx, maybe_probe_t))
        else:
            bt: _BoundaryTask = payload
            cur_chunk.boundary_tasks.append(bt)
            if bt.left_idx is not None:
                bt_ref_count[bt.left_idx] = bt_ref_count.get(bt.left_idx, 0) + 1
            if bt.right_idx is not None:
                bt_ref_count[bt.right_idx] = bt_ref_count.get(bt.right_idx, 0) + 1

    if cur_chunk is not None:
        chunks.append(cur_chunk)

    int_chunk_counts = {ev_idx: len(cset) for ev_idx, cset in int_chunk_sets.items()}
    return chunks, int_chunk_counts, bt_ref_count


def measure_events(
    ffmpeg_path: Path,
    video_path: Path,
    meta: VideoMeta,
    pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    events_by_role: dict[RoiRole, list[VisualSubtitleEvent]],
    settings: OcrSettings,
    safe_start: float,
    safe_end: float | None,
    hdr_lut: np.ndarray | None,
    cancel_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    diagnostic=None,
) -> tuple[dict[RoiRole, dict[int, list[AlignedLineViews]]], list[AmbiguousBoundary]]:
    line_views_by_role: dict[RoiRole, dict[int, list[AlignedLineViews]]] = {
        role: {} for role in pixel_rects
    }
    amb_results: list[tuple[str, int, AmbiguousBoundary]] = []

    role_chunks: list[tuple[RoiRole, list[_FetchChunk], dict[int, int], dict[int, int]]] = []
    total_work = 0
    for role, events in events_by_role.items():
        chunks, int_chunk_counts, bt_ref_count = plan_windows(
            meta=meta,
            crop_rect=pixel_rects[role],
            events=events,
            settings=settings,
            safe_start=safe_start,
            safe_end=safe_end,
        )
        role_chunks.append((role, chunks, int_chunk_counts, bt_ref_count))
        total_work += len(events) + sum(len(ch.boundary_tasks) for ch in chunks)

    if total_work == 0:
        if on_progress:
            on_progress(progress.STAGE2_START, "未发现可识别的字幕片段")
        return line_views_by_role, []

    action = "提取字幕图像并精修起止时间" if settings.enable_boundary_refine else "提取字幕图像"
    done_work = 0
    step_sec = 1.0 / max(0.2, float(settings.sample_fps))
    max_end = (
        safe_end
        if safe_end is not None
        else (meta.duration_sec if meta.duration_sec > 0.0 else 1e9)
    )

    flat_items: list[tuple[RoiRole, int, _FetchChunk]] = []
    remaining_int_chunks: dict[tuple[RoiRole, int], int] = {}
    remaining_bt_refs: dict[tuple[RoiRole, int], int] = {}
    for role, chunks, int_chunk_counts, bt_ref_count in role_chunks:
        for ev_idx, cnt in int_chunk_counts.items():
            remaining_int_chunks[(role, ev_idx)] = cnt
        for ev_idx, cnt in bt_ref_count.items():
            remaining_bt_refs[(role, ev_idx)] = cnt
        for c_idx, ch in enumerate(chunks):
            flat_items.append((role, c_idx, ch))

    interior_buf: dict[tuple[RoiRole, int], list[tuple[float, np.ndarray]]] = {}
    scroll_probe_buf: dict[tuple[RoiRole, int], list[tuple[float, np.ndarray]]] = {}
    templates: dict[tuple[RoiRole, int], Any] = {}
    pending_bnds: dict[RoiRole, list[tuple[_BoundaryTask, list[tuple[float, np.ndarray]]]]] = {
        role: [] for role in pixel_rects
    }

    def _update_stage2_progress() -> None:
        if on_progress:
            on_progress(
                progress.fraction(progress.STAGE2_START, progress.STAGE3_START, done_work, total_work),
                f"阶段 2/3：{action}（{done_work}/{total_work} 项）",
            )

    _update_stage2_progress()
    trace_rows = {}

    def _finalize_event_task(
        crop_rect: tuple[int, int, int, int],
        roi_w: int,
        roi_h: int,
        ev: VisualSubtitleEvent,
        need_template: bool,
        frames_for_ev: list[np.ndarray],
        scroll_probe_frames: list[tuple[float, np.ndarray]],
        frame_times: list[float],
    ) -> tuple[Any, list[AlignedLineViews]]:
        if settings.filter_background_text and scroll_probe_frames and ev.band_boxes_per_frame:
            anchor_boxes = [b for blist in ev.band_boxes_per_frame[0].values() for b in blist]
            if anchor_boxes:
                box_norm = (
                    max(0.0, min(b.x1 for b in anchor_boxes)),
                    max(0.0, min(b.y1 for b in anchor_boxes)),
                    min(1.0, max(b.x2 for b in anchor_boxes)),
                    min(1.0, max(b.y2 for b in anchor_boxes)),
                )
                probe_t = float(ev.timestamps[0]) if ev.timestamps else float(ev.first_seen_t)
                if is_vertically_scrolling_event(scroll_probe_frames, probe_t, box_norm):
                    return None, []

        if not frames_for_ev:
            fb_hw_kwargs: dict[str, Any] = {}
            if not settings.use_gpu:
                fb_hw_kwargs["use_hwaccel"] = False
            if getattr(settings, "gpu_device_id", -1) >= 0:
                fb_hw_kwargs["gpu_device_id"] = int(settings.gpu_device_id)
            fallback = extract_single_frame(
                video_path=video_path,
                timestamp_sec=ev.first_seen_t,
                ffmpeg_path=ffmpeg_path,
                crop_rect=crop_rect,
                hdr_lut=hdr_lut,
                **fb_hw_kwargs,
            )
            if fallback is not None:
                frames_for_ev = [fallback]
                frame_times = [ev.first_seen_t]

        if not frames_for_ev:
            return None, []

        tmpl = None
        if need_template or (ev.readings and len(ev.timestamps) == 1 and scroll_probe_frames):
            ev_boxes = [
                b for f_map in ev.band_boxes_per_frame for blist in f_map.values() for b in blist
            ]
            tmpl = build_stroke_template(frames_for_ev, ev_boxes)
            if ev.readings and len(ev.timestamps) == 1 and scroll_probe_frames:
                # Re-use dense window frames. Stop on both sides at the
                # first incompatible image rather than blending a neighbor.
                scores = score_window_against_template(scroll_probe_frames, tmpl)
                mid = min(
                    range(len(scores)),
                    key=lambda i: abs(scroll_probe_frames[i][0] - ev.first_seen_t),
                )
                if scores[mid] >= 0.8:
                    lo = hi = mid
                    while lo > 0 and scores[lo - 1] >= 0.8:
                        lo -= 1
                    while hi + 1 < len(scores) and scores[hi + 1] >= 0.8:
                        hi += 1
                    frames_for_ev = [img for _, img in scroll_probe_frames[lo : hi + 1]]
                    frame_times = [t for t, _ in scroll_probe_frames[lo : hi + 1]]
                    tmpl = build_stroke_template(frames_for_ev, ev_boxes)

        line_boxes = compute_consensus_line_boxes(
            ev.band_boxes_per_frame,
            roi_width=roi_w,
            roi_height=roi_h,
            band_polarities=ev.band_polarities,
        )
        tracing = diagnostic and getattr(diagnostic, "includes", lambda *_: True)(
            ev.first_seen_t, ev.last_seen_t
        )
        if tracing:
            original = [asdict(box) for box in line_boxes]
        if line_boxes and frames_for_ev:
            line_boxes = refine_line_boxes_with_frames(frames_for_ev, line_boxes, max_frames=11)
        competitors = {}
        for i, box in enumerate(line_boxes):
            axis = ev.alignment.get(box.band_idx)
            if not axis or sum(b.band_idx == box.band_idx for b in line_boxes) != 1:
                continue
            if settings.filter_background_text and ev.role == RoiRole.MAIN:
                alt = separate(ev, box, frames_for_ev, frame_times)
                if alt:
                    competitors[box.line_order] = alt
            if axis[0] == "cx":
                line_boxes[i] = centered_crop(frames_for_ev, box, axis[1])
        if settings.filter_background_text and ev.role == RoiRole.MAIN:
            line_boxes = [isolate_foreground(frames_for_ev, lb) for lb in line_boxes]
        views: list[AlignedLineViews] = []
        for lb in line_boxes:
            alv = synthesize_aligned_line_views(frames_for_ev, lb, max_frames=11)
            if alv.views:
                # Downscale synthesized views after cleaning so Stage 2/3 hold 7-8x fewer bytes.
                alv.views = [downscale_crop_for_rec(v) for v in alv.views]
                if alt := competitors.get(lb.line_order):
                    alv.foreground = [downscale_crop_for_rec(im) for im in alt.crops]
                    alv.foreground_box = alt.box
            views.append(alv)
        if tracing:
            from hashlib import blake2b
            from .coreml_static import select_rec_width_bucket, _calc_rec_resized_w

            def digest(img):
                return blake2b(np.ascontiguousarray(img), digest_size=12).hexdigest()

            # Never call the trace writer from concurrent synthesis workers.
            trace_rows[ev.role, ev.event_idx] = dict(
                start=ev.first_seen_t, end=ev.last_seen_t, original=original,
                tracks=ev.tracks, alignment=ev.alignment,
                frames=list(zip(frame_times, map(digest, frames_for_ev), strict=True)),
                lines=[dict(
                    foreground=asdict(v.foreground_box) if v.foreground_box else None,
                    foreground_hashes=[digest(im) for im in v.foreground],
                    box=asdict(v.line_box), raw_indices=v.raw_view_frame_indices,
                    raw_offset=v.raw_view_offset, hashes=[digest(im) for im in v.views],
                    bucket=select_rec_width_bucket(_calc_rec_resized_w(*v.views[0].shape[:2])),
                ) for v in views if v.views],
            )
        return tmpl, views

    def _resolve_boundary_task(
        role: RoiRole,
        bt: _BoundaryTask,
        sub_frames: list[tuple[float, np.ndarray]],
        tmpl_l: Any,
        tmpl_r: Any,
        l_boxes: list[ConsensusLineBox],
        r_boxes: list[ConsensusLineBox],
        left_first_seen_t: float | None,
        right_last_seen_t: float | None,
    ) -> tuple[float | None, float | None, AmbiguousBoundary | None]:
        if bt.mode == "appear" and not r_boxes:
            return None, None, None
        if bt.mode == "disappear" and not l_boxes:
            return None, None, None
        eff_mode = bt.mode
        eff_left = bt.left_idx
        eff_right = bt.right_idx
        if bt.mode == "switch":
            if not l_boxes and not r_boxes:
                return None, None, None
            if l_boxes and not r_boxes:
                eff_mode = "disappear"
                eff_right = None
            elif r_boxes and not l_boxes:
                eff_mode = "appear"
                eff_left = None

        if len(sub_frames) < 2:
            return None, None, None

        ts_list = [fts for fts, _ in sub_frames]
        if (tmpl_l is not None and eff_left is not None) or (
            tmpl_r is not None and eff_right is not None
        ):
            ref_shape = (
                tmpl_l[0].shape[:2]
                if (tmpl_l is not None and eff_left is not None)
                else tmpl_r[0].shape[:2]
            )
            window_grads = compute_window_gradients(sub_frames, grad_size=ref_shape)
            s_left = (
                score_gradients_against_template(window_grads, tmpl_l)
                if eff_left is not None
                else None
            )
            s_right = (
                score_gradients_against_template(window_grads, tmpl_r)
                if eff_right is not None
                else None
            )
        else:
            zeros = np.zeros((len(sub_frames),), dtype=np.float32)
            s_left = zeros if eff_left is not None else None
            s_right = zeros.copy() if eff_right is not None else None

        boundary_ts, margin = refine_boundary_changepoint(
            ts_list, s_left, s_right, mode=eff_mode, thresh=0.52
        )
        new_left_end: float | None = None
        new_right_start: float | None = None

        if eff_mode == "appear" and right_last_seen_t is not None:
            if boundary_ts <= right_last_seen_t + 0.04:
                new_right_start = max(safe_start, boundary_ts)
        elif eff_mode == "disappear" and left_first_seen_t is not None:
            if boundary_ts >= left_first_seen_t - 0.04:
                # The window is half-open: if the last frame still
                # contains text, its display interval belongs to the cue.
                if s_left is not None and s_left[-1] >= 0.52 and ts_list[-1] == boundary_ts:
                    boundary_ts += 1.0 / min(_STAGE2_MAX_FPS, meta.fps or 25)
                new_left_end = min(max_end, boundary_ts)
        elif (
            eff_mode == "switch" and left_first_seen_t is not None and right_last_seen_t is not None
        ):
            dis_ts, margin_l = refine_boundary_changepoint(
                ts_list, s_left, None, mode="disappear", thresh=0.52
            )
            app_ts, margin_r = refine_boundary_changepoint(
                ts_list, None, s_right, mode="appear", thresh=0.52
            )
            has_blank_gap = (
                app_ts > dis_ts + 1e-4
                and s_left is not None
                and s_right is not None
                and any(
                    dis_ts - 1e-6 <= fts < app_ts - 1e-6
                    and max(float(s_left[fi]), float(s_right[fi])) < 0.52
                    for fi, fts in enumerate(ts_list)
                )
            )
            seam = measure_seam(sub_frames, _merge_switch_line_boxes(l_boxes, r_boxes),
                                s_left, s_right)
            if seam is not None and has_blank_gap:
                seam = replace(seam, blank=True)
            events_by_role[role][eff_left].seam = seam
            if has_blank_gap:
                if dis_ts >= left_first_seen_t - 0.04:
                    new_left_end = min(max_end, dis_ts)
                if app_ts <= right_last_seen_t + 0.04:
                    new_right_start = max(safe_start, app_ts)
                margin = min(margin_l, margin_r)
            else:
                if (left_first_seen_t - 0.04) <= boundary_ts <= (right_last_seen_t + 0.04):
                    new_left_end = boundary_ts
                    new_right_start = boundary_ts

        # A stationary overlay can match the gradient template throughout
        # the window. If it would erase a previously observed blank, keep
        # the coarse boundary until the actual line is read in that window.
        tolerance = 1.0 / min(_STAGE2_MAX_FPS, meta.fps or 25)
        if eff_mode == "appear" and eff_right is not None:
            before = events_by_role[role][eff_right].prev_diff_t
            if before is not None and boundary_ts < before - tolerance:
                new_right_start, margin = None, 0.0
        if eff_mode == "disappear" and eff_left is not None:
            after = events_by_role[role][eff_left].next_diff_t
            if after is not None and boundary_ts > after + tolerance:
                new_left_end, margin = None, 0.0

        amb_obj: AmbiguousBoundary | None = None
        if margin < _AMBIGUOUS_MARGIN_THRESH:
            if eff_mode == "appear":
                crop_boxes = r_boxes
            elif eff_mode == "disappear":
                crop_boxes = l_boxes
            else:
                crop_boxes = _merge_switch_line_boxes(l_boxes, r_boxes)
            if crop_boxes:
                crops_per_frame = [
                    [downscale_crop_for_rec(c) for c in _crop_frame_for_boxes(fimg, crop_boxes)]
                    for _, fimg in sub_frames
                ]
                amb_obj = AmbiguousBoundary(
                    role=role,
                    mode=eff_mode,
                    left_idx=eff_left,
                    right_idx=eff_right,
                    timestamps=ts_list,
                    line_boxes=crop_boxes,
                    crops_per_frame=crops_per_frame,
                    old_margin=margin,
                )

        return new_left_end, new_right_start, amb_obj

    n_compute = min(8, max(2, (os.cpu_count() or 4) - 2))
    max_pending_bytes = _resolve_stage2_max_pending_bytes()
    flat_iter = iter(flat_items)
    fetch_exhausted = False
    in_flight_fetches: dict[
        Future[list[tuple[float, np.ndarray]]], tuple[RoiRole, int, _FetchChunk]
    ] = {}
    active_event_futs: dict[Future[tuple[Any, list[AlignedLineViews]]], tuple[RoiRole, int]] = {}
    active_bnd_futs: dict[
        Future[tuple[float | None, float | None, AmbiguousBoundary | None]],
        tuple[RoiRole, _BoundaryTask],
    ] = {}
    active_event_bytes: dict[Future[Any], int] = {}
    active_bnd_bytes: dict[Future[Any], int] = {}
    in_flight_event_bytes = 0
    in_flight_bnd_bytes = 0

    def _pending_compute_frame_bytes() -> int:
        seen_ids: set[int] = set()
        total = in_flight_event_bytes + in_flight_bnd_bytes
        for pairs in interior_buf.values():
            for _, img in pairs:
                if img is not None:
                    iid = id(img)
                    if iid not in seen_ids:
                        seen_ids.add(iid)
                        total += int(img.nbytes)
        for pairs in scroll_probe_buf.values():
            for _, img in pairs:
                if img is not None:
                    iid = id(img)
                    if iid not in seen_ids:
                        seen_ids.add(iid)
                        total += int(img.nbytes)
        for pend_list in pending_bnds.values():
            for _, sub_frames in pend_list:
                for _, img in sub_frames:
                    if img is not None:
                        iid = id(img)
                        if iid not in seen_ids:
                            seen_ids.add(iid)
                            total += int(img.nbytes)
        return total

    with (
        ThreadPoolExecutor(
            max_workers=_STAGE2_WORKERS, thread_name_prefix="Stage2Fetch"
        ) as fetch_pool,
        ThreadPoolExecutor(
            max_workers=n_compute, thread_name_prefix="Stage2Compute"
        ) as compute_pool,
    ):

        def _fill() -> None:
            nonlocal fetch_exhausted
            while not fetch_exhausted and len(in_flight_fetches) < _STAGE2_PREFETCH:
                # Always permit at least one fetch when idle to prevent cross-chunk deadlock.
                has_active_work = bool(in_flight_fetches or active_event_futs or active_bnd_futs)
                if has_active_work and (
                    len(active_event_futs) >= n_compute * 2
                    or len(active_bnd_futs) >= n_compute * 2
                    or _pending_compute_frame_bytes() >= max_pending_bytes
                ):
                    break
                if cancel_event is not None and cancel_event.is_set():
                    return
                try:
                    role, c_idx, ch = next(flat_iter)
                except StopIteration:
                    fetch_exhausted = True
                    return
                win_hw_kwargs: dict[str, Any] = {}
                if not settings.use_gpu:
                    win_hw_kwargs["use_hwaccel"] = False
                if getattr(settings, "gpu_device_id", -1) >= 0:
                    win_hw_kwargs["gpu_device_id"] = int(settings.gpu_device_id)
                fut = fetch_pool.submit(
                    extract_window_frames,
                    video_path=video_path,
                    meta=meta,
                    crop_rect=pixel_rects[role],
                    start_sec=ch.start_sec,
                    end_sec=ch.end_sec,
                    ffmpeg_path=ffmpeg_path,
                    cancel_event=cancel_event,
                    max_fps=_STAGE2_MAX_FPS,
                    hdr_lut=hdr_lut,
                    keep_ranges=ch.keep_ranges,
                    **win_hw_kwargs,
                )
                in_flight_fetches[fut] = (role, c_idx, ch)

        def _dispatch_ready_boundaries(role: RoiRole) -> None:
            nonlocal in_flight_bnd_bytes
            events = events_by_role[role]
            role_views = line_views_by_role[role]
            still_pending: list[tuple[_BoundaryTask, list[tuple[float, np.ndarray]]]] = []
            for bt, sub_frames in pending_bnds[role]:
                left_ready = bt.left_idx is None or bt.left_idx in role_views
                right_ready = bt.right_idx is None or bt.right_idx in role_views
                if not (left_ready and right_ready):
                    still_pending.append((bt, sub_frames))
                    continue

                tmpl_l = templates.get((role, bt.left_idx)) if bt.left_idx is not None else None
                tmpl_r = templates.get((role, bt.right_idx)) if bt.right_idx is not None else None
                l_boxes = (
                    [alv.line_box for alv in role_views[bt.left_idx]]
                    if bt.left_idx is not None
                    else []
                )
                r_boxes = (
                    [alv.line_box for alv in role_views[bt.right_idx]]
                    if bt.right_idx is not None
                    else []
                )
                left_first_seen = (
                    events[bt.left_idx].first_seen_t if bt.left_idx is not None else None
                )
                right_last_seen = (
                    events[bt.right_idx].last_seen_t if bt.right_idx is not None else None
                )
                bnd_bytes = sum(int(img.nbytes) for _, img in sub_frames if img is not None)
                bfut = compute_pool.submit(
                    _resolve_boundary_task,
                    role,
                    bt,
                    sub_frames,
                    tmpl_l,
                    tmpl_r,
                    l_boxes,
                    r_boxes,
                    left_first_seen,
                    right_last_seen,
                )
                active_bnd_futs[bfut] = (role, bt)
                active_bnd_bytes[bfut] = bnd_bytes
                in_flight_bnd_bytes += bnd_bytes
            pending_bnds[role] = still_pending

        try:
            _fill()
            while in_flight_fetches or active_event_futs or active_bnd_futs:
                if cancel_event is not None and cancel_event.is_set():
                    return line_views_by_role, []

                all_futs: set[Future[Any]] = (
                    set(in_flight_fetches.keys())
                    | set(active_event_futs.keys())
                    | set(active_bnd_futs.keys())
                )
                done_futs, _ = wait(all_futs, return_when=FIRST_COMPLETED)
                if cancel_event is not None and cancel_event.is_set():
                    return line_views_by_role, []

                roles_with_updates: set[RoiRole] = set()

                for fut in done_futs:
                    if fut in active_event_futs:
                        role, ev_idx = active_event_futs.pop(fut)
                        in_flight_event_bytes -= active_event_bytes.pop(fut, 0)
                        tmpl, views = fut.result()
                        if (
                            settings.enable_boundary_refine
                            and remaining_bt_refs.get((role, ev_idx), 0) > 0
                        ):
                            templates[(role, ev_idx)] = tmpl
                        if diagnostic and (role, ev_idx) in trace_rows:
                            diagnostic("views", role=role, index=ev_idx,
                                       **trace_rows.pop((role, ev_idx)))
                        line_views_by_role[role][ev_idx] = views
                        roles_with_updates.add(role)
                        done_work += 1
                        _update_stage2_progress()
                    elif fut in active_bnd_futs:
                        role, bt = active_bnd_futs.pop(fut)
                        in_flight_bnd_bytes -= active_bnd_bytes.pop(fut, 0)
                        new_left_end, new_right_start, amb_obj = fut.result()
                        events = events_by_role[role]
                        if new_left_end is not None and bt.left_idx is not None:
                            events[bt.left_idx].end_sec = new_left_end
                        if new_right_start is not None and bt.right_idx is not None:
                            events[bt.right_idx].start_sec = new_right_start
                        if amb_obj is not None:
                            amb_results.append((role.value, bt.task_id, amb_obj))

                        for ev_idx_ref in (bt.left_idx, bt.right_idx):
                            if ev_idx_ref is None:
                                continue
                            key = (role, ev_idx_ref)
                            rem = remaining_bt_refs.get(key, 0) - 1
                            if rem <= 0:
                                remaining_bt_refs.pop(key, None)
                                templates.pop(key, None)
                            else:
                                remaining_bt_refs[key] = rem

                        done_work += 1
                        _update_stage2_progress()

                for fut in done_futs:
                    if fut not in in_flight_fetches:
                        continue
                    role, _c_idx, ch = in_flight_fetches.pop(fut)
                    chunk_frames = fut.result()

                    events = events_by_role[role]
                    crop_rect = pixel_rects[role]
                    _, _, roi_w, roi_h = crop_rect
                    match_tol = max(0.10, step_sec)

                    touched_events: set[int] = set()
                    for idx, lo, hi, across in ch.checks:
                        touched_events.add(idx)
                        ev = events[idx]
                        fps = min(_STAGE2_MAX_FPS, meta.fps or 25)
                        subset = [(t, f) for t, f in chunk_frames
                                  if lo - 0.6/fps <= t <= hi + 0.6/fps]
                        if not subset or subset[0][0] > lo + 0.6/fps or subset[-1][0] < hi - 0.6/fps:
                            continue
                        check = check_interval(subset, ev.band_boxes_per_frame[-1].values(), fps)
                        if across:
                            ev.continuous_next = check is True
                        elif isinstance(check, tuple):
                            ev.gaps.append(check)
                    if ch.interior_targets:
                        frame_ts_arr = (
                            np.array([fts for fts, _ in chunk_frames], dtype=np.float64)
                            if chunk_frames
                            else None
                        )
                        for ev_idx, target_t in ch.interior_targets:
                            touched_events.add(ev_idx)
                            if frame_ts_arr is not None:
                                pos = _select_nearest_frame_index(frame_ts_arr, target_t)
                                if abs(float(frame_ts_arr[pos]) - target_t) <= match_tol:
                                    interior_buf.setdefault((role, ev_idx), []).append(
                                        chunk_frames[pos]
                                    )

                    for ev_idx, probe_t in ch.scroll_probes:
                        scroll_probe_buf[(role, ev_idx)] = [
                            (fts, fimg)
                            for fts, fimg in chunk_frames
                            if (probe_t - 0.17 - 1e-9) <= fts <= (probe_t + 0.17 + 1e-9)
                        ]

                    for bt in ch.boundary_tasks:
                        sub_frames = [
                            (fts, fimg)
                            for fts, fimg in chunk_frames
                            if (bt.win_start - 0.025 - 1e-9) <= fts <= (bt.win_end + 0.045 + 1e-9)
                        ]
                        pending_bnds[role].append((bt, sub_frames))
                    if ch.boundary_tasks:
                        roles_with_updates.add(role)

                    del chunk_frames

                    for ev_idx in sorted(touched_events):
                        key = (role, ev_idx)
                        rem_chunks = remaining_int_chunks.get(key, 0) - 1
                        if rem_chunks <= 0:
                            remaining_int_chunks.pop(key, None)
                            paired_frames = interior_buf.pop(key, [])
                            gaps = events[ev_idx].gaps
                            if gaps:
                                paired_frames = [(t, f) for t, f in paired_frames
                                                 if not any(a <= t < b for a, b in gaps)]
                            paired_frames.sort(key=lambda pair: pair[0])
                            frames_for_ev = [img for _, img in paired_frames]
                            probe_frames = scroll_probe_buf.pop(key, [])
                            seen_ev_ids: set[int] = set()
                            ev_bytes = 0
                            for img in frames_for_ev:
                                if img is not None:
                                    iid = id(img)
                                    if iid not in seen_ev_ids:
                                        seen_ev_ids.add(iid)
                                        ev_bytes += int(img.nbytes)
                            for _, img in probe_frames:
                                if img is not None:
                                    iid = id(img)
                                    if iid not in seen_ev_ids:
                                        seen_ev_ids.add(iid)
                                        ev_bytes += int(img.nbytes)
                            need_tmpl = (
                                settings.enable_boundary_refine
                                and remaining_bt_refs.get(key, 0) > 0
                            )
                            efut = compute_pool.submit(
                                _finalize_event_task,
                                crop_rect,
                                roi_w,
                                roi_h,
                                events[ev_idx],
                                need_tmpl,
                                frames_for_ev,
                                probe_frames,
                                [t for t, _ in paired_frames],
                            )
                            active_event_futs[efut] = key
                            active_event_bytes[efut] = ev_bytes
                            in_flight_event_bytes += ev_bytes
                            del paired_frames, frames_for_ev, probe_frames
                        else:
                            remaining_int_chunks[key] = rem_chunks

                for role in roles_with_updates:
                    if pending_bnds[role]:
                        _dispatch_ready_boundaries(role)

                _fill()

            # Defensive drain for degenerate sub-10ms clips where an event had no chunks
            if cancel_event is None or not cancel_event.is_set():
                for role, pend in pending_bnds.items():
                    if not pend:
                        continue
                    role_views = line_views_by_role[role]
                    for bt, _ in pend:
                        if bt.left_idx is not None:
                            templates.setdefault((role, bt.left_idx), None)
                            role_views.setdefault(bt.left_idx, [])
                        if bt.right_idx is not None:
                            templates.setdefault((role, bt.right_idx), None)
                            role_views.setdefault(bt.right_idx, [])
                    _dispatch_ready_boundaries(role)

                while active_bnd_futs:
                    if cancel_event is not None and cancel_event.is_set():
                        return line_views_by_role, []
                    done_futs, _ = wait(set(active_bnd_futs.keys()), return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        role, bt = active_bnd_futs.pop(fut)
                        in_flight_bnd_bytes -= active_bnd_bytes.pop(fut, 0)
                        new_left_end, new_right_start, amb_obj = fut.result()
                        events = events_by_role[role]
                        if new_left_end is not None and bt.left_idx is not None:
                            events[bt.left_idx].end_sec = new_left_end
                        if new_right_start is not None and bt.right_idx is not None:
                            events[bt.right_idx].start_sec = new_right_start
                        if amb_obj is not None:
                            amb_results.append((role.value, bt.task_id, amb_obj))
                        done_work += 1
                        _update_stage2_progress()
        finally:
            for fut in in_flight_fetches:
                fut.cancel()
            for fut in active_event_futs:
                fut.cancel()
            for fut in active_bnd_futs:
                fut.cancel()
            scroll_probe_buf.clear()
            active_event_bytes.clear()
            active_bnd_bytes.clear()

    amb_results.sort(key=lambda item: (item[0], item[1]))
    ambiguous_boundaries = [item[2] for item in amb_results]
    return line_views_by_role, ambiguous_boundaries
