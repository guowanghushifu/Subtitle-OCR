"""V2 visual-tracked 3-stage subtitle OCR pipeline (with mock-engine compatibility fallback)."""

from __future__ import annotations

import gc
import math
import os
import queue
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..models import NormalizedRect, OcrSettings, RoiRole, SubtitleEntry, VideoMeta
from .box_filter import (
    BoxFeature,
    DetBox,
    SubtitleProfile,
    apply_watermark_zones,
    build_det_box,
    detect_static_watermark_zones,
    filter_moving_scene_boxes,
    filter_post_rec_watermarks,
    fit_subtitle_profile,
    fit_visual_subtitle_profile,
    group_items_into_lines,
    join_same_line_segments,
    profile_matched_min_confidence,
)
from .coreml_static import (
    REC_IMG_HEIGHT,
    REC_WIDTH_BUCKETS,
    PreparedDetItem,
    _calc_rec_resized_w,
    decode_ctc_with_spaces,
    downscale_crop_for_rec,
    select_rec_width_bucket,
)
from .ffmpeg import (
    build_hdr_to_sdr_lut,
    extract_single_frame,
    extract_window_frames,
    probe_video,
    stream_roi_frames,
    stream_roi_frames_sharded,
)
from .ocr_engine import OcrEngine, group_boxes_reading_order
from .temporal_fusion import (
    AlignedLineViews,
    ConsensusLineBox,
    compute_consensus_line_boxes,
    detect_ctc_narrow_punct_squeeze,
    detect_raw_view_text_conflict,
    fuse_aligned_ctc_probs,
    fuse_aligned_ctc_probs_with_diagnostics,
    refine_line_boxes_with_frames,
    shift_rec_crop_half_stride,
    should_accept_phase_shifted_result,
    synthesize_aligned_line_views,
)
from .text_merger import (
    CoarseSegment,
    FrameOcrSample,
    build_coarse_segments,
    consolidate_final_entries,
    is_cross_script_line_superset,
    is_strict_line_superset,
    matches_boundary_text,
    merge_role_entries,
    normalize_for_compare,
    text_similarity,
)
from .visual_tracker import (
    VisualFrameRecord,
    VisualSubtitleEvent,
    build_stroke_template,
    compute_window_gradients,
    extract_compact_gradients,
    is_vertically_scrolling_event,
    refine_boundary_changepoint,
    score_gradients_against_template,
    score_window_against_template,
    segment_visual_events,
)

ProgressCallback = Callable[[float, str], None]
LiveEntryCallback = Callable[[SubtitleEntry], None]

_EMPTY_F32 = np.empty(0, dtype=np.float32)
_STAGE2_WORKERS = 4
_STAGE2_PREFETCH = 4
_STAGE2_COALESCE_GAP_SEC = 2.5
_STAGE2_MAX_CHUNK_SPAN_SEC = 16.0
_STAGE2_MAX_KEPT_BYTES = 128 * 1024 * 1024
_STAGE2_MAX_FPS = 25.0
_AMBIGUOUS_MARGIN_THRESH = 0.15
_STAGE3_EVENT_CHUNK = 64
_STAGE3_REC_BATCH_CHUNK = 1024
_STAGE3_REC_SUB_BATCH = 256
_STAGE3_AMB_CROP_CHUNK = 256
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
    try:
        total_ram = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        if total_ram >= 16 * 1024 * 1024 * 1024:
            return 384 * 1024 * 1024
    except (AttributeError, OSError, ValueError):
        pass
    return 192 * 1024 * 1024


def _resolve_stage2_max_pending_bytes() -> int:
    """Cap Stage 2 pending raw-frame compute bytes according to physical RAM."""
    try:
        total_ram = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        if total_ram >= 16 * 1024 * 1024 * 1024:
            return 512 * 1024 * 1024
    except (AttributeError, OSError, ValueError):
        pass
    return 256 * 1024 * 1024


def _predict_crop_rec_bucket(crop: np.ndarray | None) -> int:
    """Predict static recognition width bucket for a crop without resizing it."""
    if crop is None or crop.size == 0 or crop.ndim < 2:
        return REC_WIDTH_BUCKETS[0]
    ch, cw = crop.shape[:2]
    if ch <= 0 or cw <= 0:
        return REC_WIDTH_BUCKETS[0]
    return select_rec_width_bucket(_calc_rec_resized_w(ch, cw))

# Legacy mock-pipeline Stage 2 constants
_LEGACY_STAGE2_COALESCE_GAP_SEC = 3.5
_LEGACY_STAGE2_MAX_CHUNK_BYTES = 80 * 1024 * 1024
_LEGACY_STAGE2_POOL_BYTES_CAP = 64 * 1024 * 1024
_LEGACY_STAGE2_PREFETCH_WORKERS = 3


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
    if has_known_span:
        safe_span = max(0.0, float(span_sec))
        clamped_sec = min(safe_span, scanned_sec)
        return (
            "阶段1/3：GPU 检测与背景过滤 "
            f"(已扫描 {_format_progress_tc(clamped_sec)} / {_format_progress_tc(safe_span)})"
        )
    return f"阶段1/3：GPU 检测与背景过滤 (已扫描 {_format_progress_tc(scanned_sec)})"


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
        return self._internal.is_set() or (
            self._external is not None and self._external.is_set()
        )


@dataclass(slots=True)
class _Stage1RawRecord:
    frame_idx: int
    timestamp_sec: float
    ori_w: int
    ori_h: int
    boxes: list[np.ndarray]
    visuals: list[Any]
    prob_map_u8: np.ndarray
    grad_x: np.ndarray | None
    grad_y: np.ndarray | None


@dataclass(slots=True)
class _V2BoundaryTask:
    task_id: int
    mode: str  # "appear" | "disappear" | "switch"
    left_idx: int | None
    right_idx: int | None
    win_start: float
    win_end: float


@dataclass(slots=True)
class _V2FetchChunk:
    start_sec: float
    end_sec: float
    keep_ranges: list[tuple[float, float]] = field(default_factory=list)
    interior_targets: list[tuple[int, float]] = field(default_factory=list)
    scroll_probes: list[tuple[int, float]] = field(default_factory=list)
    boundary_tasks: list[_V2BoundaryTask] = field(default_factory=list)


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

    margin = (
        min(0.10, 0.20 * span) if float(step_sec) <= 0.12 else min(0.06, 0.15 * span)
    )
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
class _AmbiguousBoundary:
    role: RoiRole
    mode: str
    left_idx: int | None
    right_idx: int | None
    timestamps: list[float]
    line_boxes: list[ConsensusLineBox]
    crops_per_frame: list[list[np.ndarray]]
    old_margin: float


@dataclass(slots=True)
class _LegacyBoundaryTask:
    role: RoiRole
    seg_idx: int
    edge: str
    win_start: float
    win_end: float
    ext_end: float
    rep_text: str
    neighbor_text: str = ""


@dataclass(slots=True)
class _LegacyWindowChunk:
    role: RoiRole
    start_sec: float
    end_sec: float
    tasks: list[_LegacyBoundaryTask] = field(default_factory=list)


@dataclass(slots=True)
class _BinarySearchState:
    task: _LegacyBoundaryTask
    frames: list[tuple[float, np.ndarray]]
    lo: int
    hi: int
    best_idx: int | None = None


def _infer_default_polarity(frame_boxes: list[list[DetBox]]) -> str:
    p05s: list[float] = []
    p50s: list[float] = []
    p95s: list[float] = []
    for boxes in frame_boxes:
        for b in boxes:
            p05s.append(b.visual.p05)
            p50s.append(b.visual.p50)
            p95s.append(b.visual.p95)
            if len(p05s) >= 64:
                break
        if len(p05s) >= 64:
            break
    if not p05s:
        return "light"
    mp05 = float(np.median(p05s))
    mp50 = float(np.median(p50s))
    mp95 = float(np.median(p95s))
    if mp05 < 90.0 and mp50 > 155.0 and (mp50 - mp05) > 1.8 * max(0.0, mp95 - mp50):
        return "dark"
    return "light"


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
    if not items:
        return "", 0.0

    rendered_lines: list[str] = []
    used_confs: list[float] = []
    for line in group_items_into_lines(items):
        row_txt = join_same_line_segments(
            [(x[0], x[2], max(1.0, x[3] - x[1]), x[4][0]) for x in line]
        )
        if row_txt:
            rendered_lines.append(row_txt)
            used_confs.extend(x[4][1] for x in line)
    if not rendered_lines or not used_confs:
        return "", 0.0
    return "\n".join(rendered_lines), float(sum(used_confs) / len(used_confs))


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


def _min_conflict_event_frames(sample_fps: float) -> int:
    """Minimum sampled frames (~0.40s span) required before intra-event conflict splitting."""
    return max(3, int(round(0.40 * max(0.2, float(sample_fps)))) + 1)


class SubtitleOcrPipeline:
    """Extracts timed subtitles for MAIN and optional TOP_NOTE ROIs."""

    def __init__(self, ocr_engine: OcrEngine, ffmpeg_path: Path) -> None:
        self.ocr_engine = ocr_engine
        self.ffmpeg_path = ffmpeg_path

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

        if getattr(self.ocr_engine, "supports_v2_pipeline", False):
            return self._run_v2_pipeline(
                video_path=video_path,
                meta=meta,
                pixel_rects=pixel_rects,
                settings=settings,
                safe_start=safe_start,
                safe_end=safe_end,
                span_sec=span_sec,
                cancel_event=cancel_event,
                on_progress=on_progress,
                on_live_entry=on_live_entry,
            )

        return self._run_legacy_mock_pipeline(
            video_path=video_path,
            meta=meta,
            pixel_rects=pixel_rects,
            settings=settings,
            safe_start=safe_start,
            safe_end=safe_end,
            span_sec=span_sec,
            cancel_event=cancel_event,
            on_progress=on_progress,
            on_live_entry=on_live_entry,
        )

    # ------------------------------------------------------------------
    # V2 Pipeline: Sharded HDR Decode -> Decoupled GPU Det -> 4D Filter
    # -> Visual Tracking -> 1D Changepoint + Temporal Cleaning -> CTC Fusion
    # ------------------------------------------------------------------

    def _run_v2_pipeline(
        self,
        video_path: Path,
        meta: VideoMeta,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
        span_sec: float,
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
        on_live_entry: LiveEntryCallback | None,
    ) -> list[SubtitleEntry]:
        hdr_lut = build_hdr_to_sdr_lut(meta.color_transfer) if meta.is_hdr else None

        # Stage 1 (0.0 -> 0.45): Async GPU Det + DBPostProcess + Compact Features
        if on_progress:
            on_progress(0.0, "阶段1/3：GPU 检测与背景过滤...")

        raw_records_by_role = self._run_v2_stage1(
            video_path=video_path,
            meta=meta,
            pixel_rects=pixel_rects,
            settings=settings,
            safe_start=safe_start,
            safe_end=safe_end,
            span_sec=span_sec,
            hdr_lut=hdr_lut,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        if raw_records_by_role is None or (cancel_event is not None and cancel_event.is_set()):
            return []

        # Stage 1.5 (0.45 -> 0.50): 4D Spatio-Temporal Filtering + Visual Segmentation
        stage1_5_res = self._run_v2_stage1_5(
            pixel_rects=pixel_rects,
            raw_records_by_role=raw_records_by_role,
            meta=meta,
            settings=settings,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        raw_records_by_role.clear()
        del raw_records_by_role
        if stage1_5_res is None or (cancel_event is not None and cancel_event.is_set()):
            return []
        profiles_by_role, events_by_role = stage1_5_res

        # Stage 2 (0.50 -> 0.75): Coalesced Frame Pull + Changepoint Refinement + Aligned Views
        line_views_by_role, ambiguous_boundaries = self._run_v2_stage2(
            video_path=video_path,
            meta=meta,
            pixel_rects=pixel_rects,
            events_by_role=events_by_role,
            settings=settings,
            safe_start=safe_start,
            safe_end=safe_end,
            hdr_lut=hdr_lut,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        if cancel_event is not None and cancel_event.is_set():
            return []

        # Stage 3 (0.75 -> 1.00): Batched GPU Rec + Aligned CTC Fusion + Consolidation
        final_entries = self._run_v2_stage3(
            meta=meta,
            pixel_rects=pixel_rects,
            events_by_role=events_by_role,
            line_views_by_role=line_views_by_role,
            ambiguous_boundaries=ambiguous_boundaries,
            profiles_by_role=profiles_by_role,
            settings=settings,
            cancel_event=cancel_event,
            on_progress=on_progress,
            video_path=video_path,
            hdr_lut=hdr_lut,
        )
        events_by_role.clear()
        line_views_by_role.clear()
        ambiguous_boundaries.clear()
        profiles_by_role.clear()
        gc.collect()
        if cancel_event is not None and cancel_event.is_set():
            return []

        if on_live_entry is not None:
            for entry in final_entries:
                on_live_entry(entry)

        if on_progress:
            on_progress(1.0, "识别完成")

        return final_entries

    def _run_v2_stage1_5(
        self,
        *,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        raw_records_by_role: dict[RoiRole, list[_Stage1RawRecord]],
        meta: VideoMeta,
        settings: OcrSettings,
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
    ) -> tuple[
        dict[RoiRole, SubtitleProfile | None],
        dict[RoiRole, list[VisualSubtitleEvent]],
    ] | None:
        if on_progress:
            on_progress(0.45, "阶段1/3：GPU 检测与背景过滤 (全局特征过滤)")

        profiles_by_role: dict[RoiRole, SubtitleProfile | None] = {}
        events_by_role: dict[RoiRole, list[VisualSubtitleEvent]] = {}
        roles_list = list(pixel_rects.keys())
        for r_idx, role in enumerate(roles_list):
            if cancel_event is not None and cancel_event.is_set():
                return None
            raw_list = raw_records_by_role.pop(role, [])
            raw_list.sort(key=lambda r: (r.frame_idx, r.timestamp_sec))

            # Deduplicate defensively on frame_idx
            dedup_raw: list[_Stage1RawRecord] = []
            seen_fidx: set[int] = set()
            for rec in raw_list:
                if rec.frame_idx not in seen_fidx:
                    seen_fidx.add(rec.frame_idx)
                    dedup_raw.append(rec)
            raw_list.clear()

            timestamps = [r.timestamp_sec for r in dedup_raw]
            det_frames: list[list[DetBox]] = []
            for r in dedup_raw:
                frame_boxes: list[DetBox] = []
                for box, vis in zip(r.boxes, r.visuals):
                    db = build_det_box(box, r.ori_w, r.ori_h, vis)
                    if db is not None:
                        frame_boxes.append(db)
                det_frames.append(frame_boxes)

            if settings.filter_background_text:
                f1 = filter_moving_scene_boxes(det_frames, timestamps)
                wm_zones = detect_static_watermark_zones(f1, timestamps)
                f2 = apply_watermark_zones(f1, wm_zones)
                profile = fit_visual_subtitle_profile(role, f2, timestamps)
                profiles_by_role[role] = profile
                if profile is not None:
                    band_boxes_list = [
                        profile.filter_det_boxes(fb, roi_height=pixel_rects[role][3])
                        for fb in f2
                    ]
                    band_pols = {
                        b_idx: (band.polarity or profile.polarity)
                        for b_idx, band in enumerate(profile.bands)
                    }
                else:
                    band_boxes_list = [({0: fb} if fb else {}) for fb in f2]
                    band_pols = {0: _infer_default_polarity(f2)}
            else:
                profiles_by_role[role] = None
                band_boxes_list = [({0: fb} if fb else {}) for fb in det_frames]
                band_pols = {0: _infer_default_polarity(det_frames)}

            visual_records: list[VisualFrameRecord] = []
            for r, b_map in zip(dedup_raw, band_boxes_list):
                has_kept = any(bool(v) for v in b_map.values())
                visual_records.append(
                    VisualFrameRecord(
                        frame_idx=r.frame_idx,
                        timestamp_sec=r.timestamp_sec,
                        det_prob_map=r.prob_map_u8,
                        grad_x=r.grad_x if has_kept else None,
                        grad_y=r.grad_y if has_kept else None,
                        band_boxes=b_map,
                    )
                )
            dedup_raw.clear()

            events_by_role[role] = segment_visual_events(
                role=role,
                records=visual_records,
                sample_fps=settings.sample_fps,
                video_duration_sec=meta.duration_sec,
                band_polarities=band_pols,
            )
            visual_records.clear()

            if on_progress:
                pct = 0.45 + 0.05 * ((r_idx + 1) / max(1, len(roles_list)))
                on_progress(pct, "阶段1/3：GPU 检测与背景过滤")

        return profiles_by_role, events_by_role

    def _run_v2_stage1(
        self,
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
    ) -> dict[RoiRole, list[_Stage1RawRecord]] | None:
        cpu_cores = os.cpu_count() or 4
        n_prep = min(4, max(2, cpu_cores // 3))
        det_workers = max(1, int(getattr(self.ocr_engine, "det_gpu_workers", 1)))
        n_post = min(6, max(2, cpu_cores // 2))
        is_cpu_fallback = getattr(self.ocr_engine, "_static_coreml", None) is None

        stop_event = threading.Event()
        stream_cancel = _CombinedStopEvent(stop_event, cancel_event)
        err_lock = threading.Lock()
        errors: list[BaseException] = []

        def _should_stop() -> bool:
            return stop_event.is_set() or (
                cancel_event is not None and cancel_event.is_set()
            )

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
                while not _should_stop():
                    try:
                        q.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        continue
                else:
                    # Stopped/cancelled: drain if full so exiting threads never hang
                    while True:
                        try:
                            q.put(None, timeout=0.02)
                            break
                        except queue.Full:
                            try:
                                q.get_nowait()
                            except queue.Empty:
                                pass

        raw_q: queue.Queue[tuple[int, float, RoiRole, np.ndarray] | None] = queue.Queue(
            maxsize=24
        )
        prep_q: queue.Queue[tuple[int, float, RoiRole, PreparedDetItem] | None] = (
            queue.Queue(maxsize=48)
        )
        gpu_q: queue.Queue[
            tuple[
                int,
                int,
                list[tuple[int, float, RoiRole, PreparedDetItem]],
                np.ndarray,
            ]
            | None
        ] = queue.Queue(maxsize=max(4, det_workers * 3))
        post_q: queue.Queue[
            tuple[list[tuple[int, float, RoiRole, PreparedDetItem]], np.ndarray | None]
            | None
        ] = queue.Queue(maxsize=12)

        raw_records_by_role: dict[RoiRole, list[_Stage1RawRecord]] = {
            role: [] for role in pixel_rects
        }
        records_lock = threading.Lock()
        done_items = 0
        eff_fps = max(0.2, float(settings.sample_fps))
        role_count = max(1, len(pixel_rects))
        has_known_span = (
            safe_end is not None and safe_end > safe_start
        ) or meta.duration_sec > 0.0
        est_total = max(
            1,
            int(round(span_sec * eff_fps)) * role_count,
        )

        prep_left_lock = threading.Lock()
        prep_left = n_prep
        gpu_left_lock = threading.Lock()
        gpu_left = det_workers

        def _append_record(role: RoiRole, rec: _Stage1RawRecord) -> None:
            nonlocal done_items
            with records_lock:
                raw_records_by_role[role].append(rec)
                done_items += 1

        def _decode_worker() -> None:
            try:
                for global_idx, ts, role_frames in stream_roi_frames_sharded(
                    video_path=video_path,
                    roi_pixel_rects=pixel_rects,
                    sample_fps=settings.sample_fps,
                    ffmpeg_path=self.ffmpeg_path,
                    start_sec=safe_start,
                    end_sec=safe_end,
                    duration_sec=meta.duration_sec,
                    cancel_event=stream_cancel,  # type: ignore[arg-type]
                    hdr_lut=hdr_lut,
                    ordered=False,
                ):
                    if _should_stop():
                        break
                    for role, frame_bgr in role_frames.items():
                        if not _safe_put(raw_q, (global_idx, ts, role, frame_bgr)):
                            return
            except BaseException as exc:
                if not _should_stop():
                    _record_error(exc)
            finally:
                _send_sentinels(raw_q, n_prep)

        def _prep_worker() -> None:
            nonlocal prep_left
            try:
                while True:
                    ok, payload = _safe_get(raw_q)
                    if not ok or payload is None:
                        break
                    global_idx, ts, role, frame_bgr = payload
                    item = self.ocr_engine.prepare_det_item(frame_bgr)
                    if item is None:
                        _append_record(
                            role,
                            _Stage1RawRecord(
                                frame_idx=global_idx,
                                timestamp_sec=ts,
                                ori_w=0,
                                ori_h=0,
                                boxes=[],
                                visuals=[],
                                prob_map_u8=np.zeros((32, 192), dtype=np.uint8),
                                grad_x=None,
                                grad_y=None,
                            ),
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
                if is_cpu_fallback:
                    batch_tensor = _EMPTY_F32
                else:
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
                    bs = max(1, int(self.ocr_engine.det_batch_size_for_bucket(*bkey)))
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
                    pred_batch: np.ndarray | None
                    if is_cpu_fallback:
                        pred_batch = None
                    else:
                        pred_batch = self.ocr_engine.run_det_tensor(
                            bh, bw, batch_tensor, worker_idx=worker_idx
                        )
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

        def _post_worker() -> None:
            try:
                while True:
                    ok, payload = _safe_get(post_q)
                    if not ok or payload is None:
                        break
                    entries, pred_batch = payload
                    for local_i, (global_idx, ts, role, item) in enumerate(entries):
                        if _should_stop():
                            return
                        ori_view = item.work_img[
                            item.pad_top : item.pad_top + item.ori_h, : item.ori_w
                        ]
                        if pred_batch is not None:
                            det_res = self.ocr_engine.postprocess_det_map(
                                pred_batch[local_i : local_i + 1],
                                item,
                                prob_map_size=(32, 192),
                            )
                        else:
                            det_res = self.ocr_engine.detect_frame_raw(
                                ori_view, prob_map_size=(32, 192)
                            )

                        if det_res.boxes:
                            gx, gy = extract_compact_gradients(ori_view)
                        else:
                            gx, gy = None, None

                        _append_record(
                            role,
                            _Stage1RawRecord(
                                frame_idx=global_idx,
                                timestamp_sec=ts,
                                ori_w=det_res.ori_w,
                                ori_h=det_res.ori_h,
                                boxes=det_res.boxes,
                                visuals=det_res.visuals,
                                prob_map_u8=det_res.prob_map_u8,
                                grad_x=gx,
                                grad_y=gy,
                            ),
                        )
                    del entries, pred_batch
            except BaseException as exc:
                if not _should_stop():
                    _record_error(exc)

        decode_t = threading.Thread(target=_decode_worker, name="Stage1Decode", daemon=True)
        prep_threads = [
            threading.Thread(target=_prep_worker, name=f"Stage1Prep-{i}", daemon=True)
            for i in range(n_prep)
        ]
        batcher_t = threading.Thread(target=_batcher_worker, name="Stage1Batcher", daemon=True)
        gpu_threads = [
            threading.Thread(
                target=_gpu_worker, args=(wid,), name=f"Stage1DetGPU-{wid}", daemon=True
            )
            for wid in range(det_workers)
        ]
        post_threads = [
            threading.Thread(target=_post_worker, name=f"Stage1DBPost-{i}", daemon=True)
            for i in range(n_post)
        ]

        all_threads = [decode_t, *prep_threads, batcher_t, *gpu_threads, *post_threads]
        for t in all_threads:
            t.start()

        last_reported_done = -1
        try:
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
                        0.45 * frac,
                        _format_stage1_progress_msg(
                            done_items=cur_done,
                            sample_fps=eff_fps,
                            role_count=role_count,
                            span_sec=span_sec,
                            has_known_span=has_known_span,
                        ),
                    )
                for t in post_threads:
                    t.join(timeout=0.05)
                    if _should_stop() or not any(th.is_alive() for th in all_threads):
                        break
        finally:
            if _should_stop():
                _signal_stop()
            for t in all_threads:
                t.join(timeout=5.0)

        if errors:
            raise errors[0]
        if _should_stop():
            return None
        return raw_records_by_role

    def _build_stage2_role_chunks(
        self,
        meta: VideoMeta,
        crop_rect: tuple[int, int, int, int],
        events: list[VisualSubtitleEvent],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
    ) -> tuple[list[_V2FetchChunk], dict[int, int], dict[int, int]]:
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
        boundary_tasks: list[_V2BoundaryTask] = []

        for idx, ev in enumerate(events):
            targets = _build_stage2_interior_targets(ev, step_sec)
            probe_t = (
                float(ev.timestamps[0]) if ev.timestamps else float(ev.first_seen_t)
            )
            for t_i, t in enumerate(targets):
                ws = max(safe_start, min(t - 0.05, max_end - 0.11))
                we = min(max_end, max(t + 0.06, ws + 0.11))
                ks = max(safe_start, float(t) - int_keep_half)
                ke = min(max_end, float(t) + int_keep_half)
                if (
                    settings.filter_background_text
                    and t_i == 0
                    and _needs_stage2_scroll_probe(ev)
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

            if not ev.abut_prev:
                raw_start = (
                    ev.prev_diff_t
                    if ev.prev_diff_t is not None
                    else (ev.first_seen_t - step_sec)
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
                    bt = _V2BoundaryTask(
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
                    bt = _V2BoundaryTask(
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
                raw_end = (
                    ev.next_diff_t
                    if ev.next_diff_t is not None
                    else (ev.last_seen_t + step_sec)
                )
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
                    bt = _V2BoundaryTask(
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
        chunks: list[_V2FetchChunk] = []
        int_chunk_sets: dict[int, set[int]] = {}
        bt_ref_count: dict[int, int] = {}

        cur_chunk: _V2FetchChunk | None = None
        for ws, we, ks, ke, kind, payload in raw_intervals:
            item_start = min(ws, ks)
            item_end = min(max_end, max(we, ke + 0.02))
            if cur_chunk is None:
                init_ranges, _ = _merge_time_ranges([(ks, ke)])
                cur_chunk = _V2FetchChunk(
                    start_sec=item_start,
                    end_sec=item_end,
                    keep_ranges=init_ranges,
                )
            else:
                new_start = min(cur_chunk.start_sec, item_start)
                new_end = max(cur_chunk.end_sec, item_end)
                cand_ranges, kept_span_sec = _merge_time_ranges(
                    [*cur_chunk.keep_ranges, (ks, ke)]
                )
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
                    cur_chunk = _V2FetchChunk(
                        start_sec=item_start,
                        end_sec=item_end,
                        keep_ranges=init_ranges,
                    )

            c_idx = len(chunks)
            if kind == "int":
                ev_idx, t, maybe_probe_t = payload
                cur_chunk.interior_targets.append((ev_idx, t))
                int_chunk_sets.setdefault(ev_idx, set()).add(c_idx)
                if maybe_probe_t is not None:
                    cur_chunk.scroll_probes.append((ev_idx, maybe_probe_t))
            else:
                bt: _V2BoundaryTask = payload
                cur_chunk.boundary_tasks.append(bt)
                if bt.left_idx is not None:
                    bt_ref_count[bt.left_idx] = bt_ref_count.get(bt.left_idx, 0) + 1
                if bt.right_idx is not None:
                    bt_ref_count[bt.right_idx] = bt_ref_count.get(bt.right_idx, 0) + 1

        if cur_chunk is not None:
            chunks.append(cur_chunk)

        int_chunk_counts = {ev_idx: len(cset) for ev_idx, cset in int_chunk_sets.items()}
        return chunks, int_chunk_counts, bt_ref_count

    def _run_v2_stage2(
        self,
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
    ) -> tuple[dict[RoiRole, dict[int, list[AlignedLineViews]]], list[_AmbiguousBoundary]]:
        line_views_by_role: dict[RoiRole, dict[int, list[AlignedLineViews]]] = {
            role: {} for role in pixel_rects
        }
        amb_results: list[tuple[str, int, _AmbiguousBoundary]] = []

        role_chunks: list[
            tuple[RoiRole, list[_V2FetchChunk], dict[int, int], dict[int, int]]
        ] = []
        total_work = 0
        for role, events in events_by_role.items():
            chunks, int_chunk_counts, bt_ref_count = self._build_stage2_role_chunks(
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
                on_progress(0.75, "阶段2/3：视觉切段与时间轴精修")
            return line_views_by_role, []

        if on_progress:
            on_progress(0.50, f"阶段2/3：视觉切段与时间轴精修 (0/{total_work})")

        done_work = 0
        step_sec = 1.0 / max(0.2, float(settings.sample_fps))
        max_end = (
            safe_end
            if safe_end is not None
            else (meta.duration_sec if meta.duration_sec > 0.0 else 1e9)
        )

        flat_items: list[tuple[RoiRole, int, _V2FetchChunk]] = []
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
        pending_bnds: dict[
            RoiRole, list[tuple[_V2BoundaryTask, list[tuple[float, np.ndarray]]]]
        ] = {role: [] for role in pixel_rects}

        def _update_stage2_progress() -> None:
            if on_progress:
                pct = 0.50 + 0.25 * min(1.0, done_work / float(total_work))
                on_progress(
                    pct,
                    f"阶段2/3：视觉切段与时间轴精修 ({done_work}/{total_work})",
                )

        def _finalize_event_task(
            crop_rect: tuple[int, int, int, int],
            roi_w: int,
            roi_h: int,
            ev: VisualSubtitleEvent,
            need_template: bool,
            frames_for_ev: list[np.ndarray],
            scroll_probe_frames: list[tuple[float, np.ndarray]],
        ) -> tuple[Any, list[AlignedLineViews]]:
            if (
                settings.filter_background_text
                and scroll_probe_frames
                and ev.band_boxes_per_frame
            ):
                anchor_boxes = [
                    b for blist in ev.band_boxes_per_frame[0].values() for b in blist
                ]
                if anchor_boxes:
                    box_norm = (
                        max(0.0, min(b.x1 for b in anchor_boxes)),
                        max(0.0, min(b.y1 for b in anchor_boxes)),
                        min(1.0, max(b.x2 for b in anchor_boxes)),
                        min(1.0, max(b.y2 for b in anchor_boxes)),
                    )
                    probe_t = (
                        float(ev.timestamps[0])
                        if ev.timestamps
                        else float(ev.first_seen_t)
                    )
                    if is_vertically_scrolling_event(
                        scroll_probe_frames, probe_t, box_norm
                    ):
                        return None, []

            if not frames_for_ev:
                fallback = extract_single_frame(
                    video_path=video_path,
                    timestamp_sec=ev.first_seen_t,
                    ffmpeg_path=self.ffmpeg_path,
                    crop_rect=crop_rect,
                    hdr_lut=hdr_lut,
                )
                if fallback is not None:
                    frames_for_ev = [fallback]

            if not frames_for_ev:
                return None, []

            tmpl = None
            if need_template:
                ev_boxes = [
                    b
                    for f_map in ev.band_boxes_per_frame
                    for blist in f_map.values()
                    for b in blist
                ]
                tmpl = build_stroke_template(frames_for_ev, ev_boxes)

            line_boxes = compute_consensus_line_boxes(
                ev.band_boxes_per_frame,
                roi_width=roi_w,
                roi_height=roi_h,
                band_polarities=ev.band_polarities,
            )
            if line_boxes and frames_for_ev:
                line_boxes = refine_line_boxes_with_frames(
                    frames_for_ev, line_boxes, max_frames=11
                )
            views: list[AlignedLineViews] = []
            for lb in line_boxes:
                alv = synthesize_aligned_line_views(frames_for_ev, lb, max_frames=11)
                if alv.views:
                    # Downscale synthesized views after cleaning so Stage 2/3 hold 7-8x fewer bytes.
                    alv.views = [downscale_crop_for_rec(v) for v in alv.views]
                views.append(alv)
            return tmpl, views

        def _resolve_boundary_task(
            role: RoiRole,
            bt: _V2BoundaryTask,
            sub_frames: list[tuple[float, np.ndarray]],
            tmpl_l: Any,
            tmpl_r: Any,
            l_boxes: list[ConsensusLineBox],
            r_boxes: list[ConsensusLineBox],
            left_first_seen_t: float | None,
            right_last_seen_t: float | None,
        ) -> tuple[float | None, float | None, _AmbiguousBoundary | None]:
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
                    new_left_end = min(max_end, boundary_ts)
            elif (
                eff_mode == "switch"
                and left_first_seen_t is not None
                and right_last_seen_t is not None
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

            amb_obj: _AmbiguousBoundary | None = None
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
                    amb_obj = _AmbiguousBoundary(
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
            Future[list[tuple[float, np.ndarray]]], tuple[RoiRole, int, _V2FetchChunk]
        ] = {}
        active_event_futs: dict[
            Future[tuple[Any, list[AlignedLineViews]]], tuple[RoiRole, int]
        ] = {}
        active_bnd_futs: dict[
            Future[tuple[float | None, float | None, _AmbiguousBoundary | None]],
            tuple[RoiRole, _V2BoundaryTask],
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
                    has_active_work = bool(
                        in_flight_fetches or active_event_futs or active_bnd_futs
                    )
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
                    fut = fetch_pool.submit(
                        extract_window_frames,
                        video_path=video_path,
                        meta=meta,
                        crop_rect=pixel_rects[role],
                        start_sec=ch.start_sec,
                        end_sec=ch.end_sec,
                        ffmpeg_path=self.ffmpeg_path,
                        cancel_event=cancel_event,
                        max_fps=_STAGE2_MAX_FPS,
                        hdr_lut=hdr_lut,
                        keep_ranges=ch.keep_ranges,
                    )
                    in_flight_fetches[fut] = (role, c_idx, ch)

            def _dispatch_ready_boundaries(role: RoiRole) -> None:
                nonlocal in_flight_bnd_bytes
                events = events_by_role[role]
                role_views = line_views_by_role[role]
                still_pending: list[
                    tuple[_V2BoundaryTask, list[tuple[float, np.ndarray]]]
                ] = []
                for bt, sub_frames in pending_bnds[role]:
                    left_ready = bt.left_idx is None or bt.left_idx in role_views
                    right_ready = bt.right_idx is None or bt.right_idx in role_views
                    if not (left_ready and right_ready):
                        still_pending.append((bt, sub_frames))
                        continue

                    tmpl_l = (
                        templates.get((role, bt.left_idx))
                        if bt.left_idx is not None
                        else None
                    )
                    tmpl_r = (
                        templates.get((role, bt.right_idx))
                        if bt.right_idx is not None
                        else None
                    )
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
                        events[bt.left_idx].first_seen_t
                        if bt.left_idx is not None
                        else None
                    )
                    right_last_seen = (
                        events[bt.right_idx].last_seen_t
                        if bt.right_idx is not None
                        else None
                    )
                    bnd_bytes = sum(
                        int(img.nbytes) for _, img in sub_frames if img is not None
                    )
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
                        if ch.interior_targets:
                            frame_ts_arr = (
                                np.array(
                                    [fts for fts, _ in chunk_frames], dtype=np.float64
                                )
                                if chunk_frames
                                else None
                            )
                            for ev_idx, target_t in ch.interior_targets:
                                touched_events.add(ev_idx)
                                if frame_ts_arr is not None:
                                    pos = _select_nearest_frame_index(frame_ts_arr, target_t)
                                    if abs(float(frame_ts_arr[pos]) - target_t) <= match_tol:
                                        interior_buf.setdefault((role, ev_idx), []).append(
                                            (float(target_t), chunk_frames[pos][1])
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
                        done_futs, _ = wait(
                            set(active_bnd_futs.keys()), return_when=FIRST_COMPLETED
                        )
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

    def _decode_frame_crops_joined(
        self,
        frames_bgr: list[np.ndarray],
        line_boxes: list[ConsensusLineBox],
        character: list[str],
    ) -> list[tuple[str, str, float]]:
        """Batch-recognize ``line_boxes`` across ``frames_bgr`` returning ``(raw, norm, conf)``."""
        if not frames_bgr or not line_boxes:
            return []
        m = len(line_boxes)
        frame_chunk = max(1, 64 // m)
        run_texts_fn = getattr(self.ocr_engine, "run_rec_texts_batch", None)
        results: list[tuple[str, str, float]] = []

        for f_start in range(0, len(frames_bgr), frame_chunk):
            sub_frames = frames_bgr[f_start : f_start + frame_chunk]
            chunk_crops: list[np.ndarray] = []
            for frame_bgr in sub_frames:
                chunk_crops.extend(_crop_frame_for_boxes(frame_bgr, line_boxes))

            if callable(run_texts_fn):
                decoded_pairs = [
                    (txt, float(conf)) for txt, conf in run_texts_fn(chunk_crops)
                ]
            else:
                probs_batch = self.ocr_engine.run_rec_probs_batch(chunk_crops)
                decoded_pairs = []
                for po in probs_batch:
                    arr = np.asarray(po.probs, dtype=np.float32)
                    if arr.ndim == 3 and arr.shape[0] == 1:
                        arr = arr[0]
                    vt = max(1, min(int(po.valid_steps), arr.shape[0]))
                    txt, conf = decode_ctc_with_spaces(
                        arr[:vt][np.newaxis, ...], [vt], character
                    )[0]
                    decoded_pairs.append((txt, float(conf)))
            del chunk_crops

            for fi in range(len(sub_frames)):
                sl = decoded_pairs[fi * m : (fi + 1) * m]
                f_txts = [t for t, _ in sl]
                f_confs = [c for _, c in sl]
                joined, mean_conf = _join_line_boxes_and_texts(
                    line_boxes, f_txts, f_confs
                )
                norm = (
                    normalize_for_compare(joined, fold_cjk_variants=True)
                    if joined
                    else ""
                )
                results.append((joined, norm, float(mean_conf)))

        return results

    @staticmethod
    def _build_probe_boxes_for_event(
        ev: VisualSubtitleEvent,
        roi_w: int,
        roi_h: int,
        base_lboxes: list[ConsensusLineBox],
    ) -> list[ConsensusLineBox]:
        """Build padded per-row union crop boxes covering all text shifts inside ``ev``."""
        all_items: list[tuple[float, float, float, float, int]] = []
        for frame_map in ev.band_boxes_per_frame:
            for band_idx, boxes in frame_map.items():
                for box in boxes:
                    raw_pts = getattr(box, "box", None)
                    if raw_pts is not None:
                        pts = np.asarray(raw_pts, dtype=np.float32)
                        if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                            px1 = float(np.min(pts[:, 0]))
                            py1 = float(np.min(pts[:, 1]))
                            px2 = float(np.max(pts[:, 0]))
                            py2 = float(np.max(pts[:, 1]))
                        else:
                            px1, py1, px2, py2 = (
                                float(box.x1) * roi_w,
                                float(box.y1) * roi_h,
                                float(box.x2) * roi_w,
                                float(box.y2) * roi_h,
                            )
                    else:
                        px1, py1, px2, py2 = (
                            float(box.x1) * roi_w,
                            float(box.y1) * roi_h,
                            float(box.x2) * roi_w,
                            float(box.y2) * roi_h,
                        )
                    all_items.append((px1, py1, px2, py2, band_idx))

        if not all_items:
            return list(base_lboxes)

        probe_boxes: list[ConsensusLineBox] = []
        for row_items in group_items_into_lines(all_items):
            bx1 = min(it[0] for it in row_items)
            by1 = min(it[1] for it in row_items)
            bx2 = max(it[2] for it in row_items)
            by2 = max(it[3] for it in row_items)
            x1 = max(0, min(roi_w - 1, int(np.floor(bx1)) - 4))
            y1 = max(0, min(roi_h - 1, int(np.floor(by1)) - 2))
            x2 = max(min(roi_w, x1 + 4), min(roi_w, int(np.ceil(bx2)) + 4))
            y2 = max(min(roi_h, y1 + 4), min(roi_h, int(np.ceil(by2)) + 2))
            if x2 > x1 and y2 > y1:
                band_counts: dict[int, int] = {}
                for it in row_items:
                    b_idx = it[4]
                    band_counts[b_idx] = band_counts.get(b_idx, 0) + 1
                dom_band = min(band_counts.keys(), key=lambda b: (-band_counts[b], b))
                probe_boxes.append(
                    ConsensusLineBox(
                        band_idx=dom_band,
                        line_order=0,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        polarity=ev.band_polarities.get(dom_band, "light"),
                    )
                )

        if not probe_boxes:
            return list(base_lboxes)

        ordered: list[ConsensusLineBox] = []
        order_idx = 0
        for line in group_items_into_lines(
            [(float(b.x1), float(b.y1), float(b.x2), float(b.y2), b) for b in probe_boxes]
        ):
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

    def _resolve_intra_event_conflict(
        self,
        video_path: Path,
        meta: VideoMeta,
        ev: VisualSubtitleEvent,
        crop_rect: tuple[int, int, int, int],
        base_lboxes: list[ConsensusLineBox],
        settings: OcrSettings,
        hdr_lut: np.ndarray | None,
        cancel_event: threading.Event | None,
        character: list[str],
    ) -> list[tuple[float, float, str, float, list[ConsensusLineBox]]] | None:
        """Split a merged VisualSubtitleEvent when Stage 3 detects genuine internal cue switches."""
        if cancel_event is not None and cancel_event.is_set():
            return None
        if len(ev.timestamps) < _min_conflict_event_frames(settings.sample_fps):
            return None

        ev_start = max(0.0, float(ev.start_sec))
        ev_end = (
            min(meta.duration_sec, float(ev.end_sec))
            if meta.duration_sec > 0.0
            else float(ev.end_sec)
        )
        if ev_end <= ev_start + 0.05:
            return None

        win_frames = extract_window_frames(
            video_path=video_path,
            meta=meta,
            crop_rect=crop_rect,
            start_sec=max(0.0, ev_start - 0.04),
            end_sec=(
                min(meta.duration_sec, ev_end + 0.04)
                if meta.duration_sec > 0.0
                else (ev_end + 0.04)
            ),
            ffmpeg_path=self.ffmpeg_path,
            cancel_event=cancel_event,
            max_fps=_STAGE2_MAX_FPS,
            hdr_lut=hdr_lut,
        )
        if len(win_frames) < 4:
            return None
        win_frames.sort(key=lambda pair: pair[0])
        win_ts_arr = np.array([fts for fts, _ in win_frames], dtype=np.float64)

        _, _, roi_w, roi_h = crop_rect
        probe_boxes = self._build_probe_boxes_for_event(ev, roi_w, roi_h, base_lboxes)
        if not probe_boxes:
            return None

        coarse_frames: list[np.ndarray] = []
        for t in ev.timestamps:
            pos = _select_nearest_frame_index(win_ts_arr, float(t))
            coarse_frames.append(win_frames[pos][1])

        coarse_decoded = self._decode_frame_crops_joined(
            coarse_frames, probe_boxes, character
        )
        # Anchor tuple: (coarse_idx, ts, raw_txt, norm_txt, conf)
        anchors: list[tuple[int, float, str, str, float]] = [
            (ci, float(ev.timestamps[ci]), raw_t, norm_t, conf)
            for ci, (raw_t, norm_t, conf) in enumerate(coarse_decoded)
            if conf >= 0.85 and norm_t
        ]
        if len(anchors) < 2:
            return None

        # Compress consecutive identical norm_txt into runs
        runs: list[list[tuple[int, float, str, str, float]]] = [[anchors[0]]]
        for item in anchors[1:]:
            if item[3] == runs[-1][0][3]:
                runs[-1].append(item)
            else:
                runs.append([item])

        # Bridge brief A, X(noise), A noise islands
        max_island_frames = max(
            1, int(round(max(0.2, float(settings.sample_fps)) / 5.0))
        )
        changed = True
        while changed and len(runs) >= 3:
            changed = False
            bridged: list[list[tuple[int, float, str, str, float]]] = []
            ri = 0
            while ri < len(runs):
                if (
                    bridged
                    and ri + 1 < len(runs)
                    and len(runs[ri]) <= max_island_frames
                    and bridged[-1][0][3] == runs[ri + 1][0][3]
                ):
                    bridged[-1].extend(runs[ri + 1])
                    ri += 2
                    changed = True
                elif bridged and bridged[-1][0][3] == runs[ri][0][3]:
                    bridged[-1].extend(runs[ri])
                    ri += 1
                    changed = True
                else:
                    bridged.append(runs[ri])
                    ri += 1
            runs = bridged

        min_run_frames = max(
            1, int(0.30 * max(0.2, float(settings.sample_fps)) + 0.5)
        )

        def _filter_and_coalesce(
            cand_runs: list[list[tuple[int, float, str, str, float]]],
        ) -> list[list[tuple[int, float, str, str, float]]]:
            out_runs: list[list[tuple[int, float, str, str, float]]] = []
            for r in cand_runs:
                if len(r) < min_run_frames:
                    continue
                if min_run_frames == 1 and max(it[4] for it in r) < 0.94:
                    continue
                if out_runs and out_runs[-1][0][3] == r[0][3]:
                    out_runs[-1].extend(r)
                else:
                    out_runs.append(list(r))
            return out_runs

        kept_runs = _filter_and_coalesce(runs)
        # Drop any ultra-short spurious runs shorter than min_duration_sec
        while len(kept_runs) >= 2:
            dur_ok: list[list[tuple[int, float, str, str, float]]] = []
            n_k = len(kept_runs)
            dropped_any = False
            for r_i, run in enumerate(kept_runs):
                approx_s = (
                    ev_start
                    if r_i == 0
                    else 0.5 * (kept_runs[r_i - 1][-1][1] + run[0][1])
                )
                approx_e = (
                    ev_end
                    if r_i == n_k - 1
                    else 0.5 * (run[-1][1] + kept_runs[r_i + 1][0][1])
                )
                if (approx_e - approx_s) + 1e-4 >= settings.min_duration_sec:
                    dur_ok.append(run)
                else:
                    dropped_any = True
            if not dropped_any:
                break
            kept_runs = _filter_and_coalesce(dur_ok)

        if len(kept_runs) < 2:
            return None

        # Find exact native-FPS changepoint for each internal switch boundary
        split_points: list[float] = []
        for r_i in range(len(kept_runs) - 1):
            left_run = kept_runs[r_i]
            right_run = kept_runs[r_i + 1]
            t_l = left_run[-1][1]
            t_r = right_run[0][1]
            mid_fallback = 0.5 * (t_l + t_r)
            bnd_pairs = [
                (fts, fimg)
                for fts, fimg in win_frames
                if (t_l - 0.04) <= fts <= (t_r + 0.04)
            ]
            split_ts = mid_fallback
            if len(bnd_pairs) >= 2:
                bnd_decoded = self._decode_frame_crops_joined(
                    [fimg for _, fimg in bnd_pairs], probe_boxes, character
                )
                rep_l_raw = max(left_run, key=lambda it: it[4])[2]
                rep_r_raw = max(right_run, key=lambda it: it[4])[2]
                rep_l_norm = left_run[0][3]
                rep_r_norm = right_run[0][3]
                s_l = np.array(
                    [
                        1.0
                        if nt == rep_l_norm
                        else (
                            text_similarity(rt, rep_l_raw, fold_cjk_variants=True)
                            if rt
                            else 0.0
                        )
                        for rt, nt, _ in bnd_decoded
                    ],
                    dtype=np.float32,
                )
                s_r = np.array(
                    [
                        1.0
                        if nt == rep_r_norm
                        else (
                            text_similarity(rt, rep_r_raw, fold_cjk_variants=True)
                            if rt
                            else 0.0
                        )
                        for rt, nt, _ in bnd_decoded
                    ],
                    dtype=np.float32,
                )
                cand_ts, _ = refine_boundary_changepoint(
                    [fts for fts, _ in bnd_pairs],
                    s_l,
                    s_r,
                    mode="switch",
                    thresh=0.52,
                )
                prev_bound = split_points[-1] if split_points else ev_start
                if (prev_bound + 0.02) < cand_ts < (ev_end - 0.02):
                    split_ts = float(cand_ts)
            prev_bound = split_points[-1] if split_points else ev_start
            if not (prev_bound < split_ts < ev_end):
                split_ts = max(prev_bound + 0.01, min(ev_end - 0.01, mid_fallback))
            split_points.append(split_ts)

        # Build sub-intervals and re-synthesize multi-view aligned CTC fusion per sub-event
        bounds = [ev_start, *split_points, ev_end]
        resolved: list[tuple[float, float, str, float, list[ConsensusLineBox]]] = []
        sub_count = 0

        for r_i, run in enumerate(kept_runs):
            sub_s = bounds[r_i]
            sub_e = bounds[r_i + 1]
            if sub_e <= sub_s + 0.01:
                continue
            sub_count += 1
            sub_band_boxes = [
                ev.band_boxes_per_frame[idx]
                for idx, ts_val in enumerate(ev.timestamps)
                if (sub_s - 0.02) <= ts_val <= (sub_e + 0.02)
            ]
            if not sub_band_boxes:
                c_lo = run[0][0]
                c_hi = run[-1][0]
                sub_band_boxes = ev.band_boxes_per_frame[c_lo : c_hi + 1]
            sub_lboxes = compute_consensus_line_boxes(
                sub_band_boxes, roi_w, roi_h, ev.band_polarities
            )
            if not sub_lboxes:
                sub_lboxes = list(base_lboxes)

            sub_frames = [
                fimg
                for fts, fimg in win_frames
                if (sub_s - 1e-4) <= fts < (sub_e - 1e-4)
            ]
            if len(sub_frames) >= 3:
                sub_frames = sub_frames[1:-1]
            elif not sub_frames:
                mid_pos = _select_nearest_frame_index(win_ts_arr, 0.5 * (sub_s + sub_e))
                sub_frames = [win_frames[mid_pos][1]]

            if sub_lboxes and sub_frames:
                sub_lboxes = refine_line_boxes_with_frames(
                    sub_frames, sub_lboxes, max_frames=11
                )

            sub_views = [
                synthesize_aligned_line_views(sub_frames, lb, max_frames=11)
                for lb in sub_lboxes
            ]
            parts: list[tuple[ConsensusLineBox, str, float]] = []
            for alv in sub_views:
                if not alv.views:
                    continue
                alv_crops = [downscale_crop_for_rec(v) for v in alv.views]
                alv.views.clear()
                alv_probs = self.ocr_engine.run_rec_probs_batch(alv_crops)
                txt, conf, fused_2d = fuse_aligned_ctc_probs_with_diagnostics(
                    alv_probs,
                    alv.weights,
                    character,
                    has_cleaned_view=alv.has_cleaned_view,
                )
                del alv_probs
                suspected = detect_ctc_narrow_punct_squeeze(fused_2d, character)
                if suspected and alv_crops:
                    shifted_crops = [shift_rec_crop_half_stride(c) for c in alv_crops]
                    shift_probs = self.ocr_engine.run_rec_probs_batch(shifted_crops)
                    del shifted_crops
                    s_txt, s_conf, s_fused = fuse_aligned_ctc_probs_with_diagnostics(
                        shift_probs,
                        alv.weights,
                        character,
                        has_cleaned_view=alv.has_cleaned_view,
                    )
                    del shift_probs
                    if should_accept_phase_shifted_result(
                        txt, conf, s_txt, s_conf, s_fused, character, suspected
                    ):
                        txt, conf = s_txt, s_conf
                del alv_crops
                parts.append((alv.line_box, txt, conf))
            if not parts:
                continue
            lboxes = [p[0] for p in parts]
            ltexts = [p[1] for p in parts]
            lconfs = [p[2] for p in parts]
            joined_txt, mean_conf = _join_line_boxes_and_texts(lboxes, ltexts, lconfs)
            if joined_txt:
                resolved.append((sub_s, sub_e, joined_txt, float(mean_conf), lboxes))

        if sub_count < 2:
            return None
        return resolved if len(resolved) >= 2 else None

    def _run_v2_stage3(
        self,
        meta: VideoMeta,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        events_by_role: dict[RoiRole, list[VisualSubtitleEvent]],
        line_views_by_role: dict[RoiRole, dict[int, list[AlignedLineViews]]],
        ambiguous_boundaries: list[_AmbiguousBoundary],
        profiles_by_role: dict[RoiRole, SubtitleProfile | None],
        settings: OcrSettings,
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
        video_path: Path | None = None,
        hdr_lut: np.ndarray | None = None,
    ) -> list[SubtitleEntry]:
        if on_progress:
            on_progress(0.75, "阶段3/3：去背景融合识别...")

        event_keys: list[tuple[RoiRole, int]] = [
            (role, ev_idx)
            for role, events in events_by_role.items()
            for ev_idx in range(len(events))
        ]
        total_event_crops = sum(
            len(alv.views)
            for role, ev_idx in event_keys
            for alv in line_views_by_role.get(role, {}).get(ev_idx, ())
        )
        total_amb_crops = sum(
            len(fc) for amb in ambiguous_boundaries for fc in amb.crops_per_frame
        )
        total_crops = total_event_crops + total_amb_crops
        if total_crops == 0:
            return []

        character = self.ocr_engine.character_list
        processed_crops = 0
        decoded_lines: dict[
            tuple[RoiRole, int], list[tuple[ConsensusLineBox, str, float]]
        ] = {}
        conflict_event_keys: set[tuple[RoiRole, int]] = set()
        amb_box_decoded: dict[tuple[int, int, int], tuple[str, float]] = {}

        # Group all lines and ambiguous boundary crops by width bucket so each Rec
        # CoreML session loads at most once across the entire video.
        event_lines_by_bucket: dict[
            int, list[tuple[RoiRole, int, AlignedLineViews]]
        ] = {}
        for role, ev_idx in event_keys:
            views_map = line_views_by_role.get(role)
            ev_views = views_map.pop(ev_idx, []) if views_map is not None else []
            for alv in ev_views:
                if not alv.views:
                    continue
                bw = _predict_crop_rec_bucket(alv.views[0])
                event_lines_by_bucket.setdefault(bw, []).append((role, ev_idx, alv))
        line_views_by_role.clear()

        amb_items_by_bucket: dict[
            int, list[tuple[int, int, int, np.ndarray]]
        ] = {}
        for a_idx, amb in enumerate(ambiguous_boundaries):
            for f_idx, frame_crops in enumerate(amb.crops_per_frame):
                if not frame_crops:
                    continue
                for b_idx, crop in enumerate(frame_crops):
                    bw = _predict_crop_rec_bucket(crop)
                    amb_items_by_bucket.setdefault(bw, []).append(
                        (a_idx, f_idx, b_idx, crop)
                    )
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
                int(item[3].nbytes)
                for item in amb_items_by_bucket.get(bw, ())
                if item[3] is not None
            )
            bucket_bytes[bw] = ev_bytes + amb_bytes

        cached_order = [
            int(bw) for bw in getattr(self.ocr_engine, "cached_rec_buckets", ())
        ]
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
        ) -> tuple[
            list[
                tuple[
                    RoiRole,
                    int,
                    ConsensusLineBox,
                    str,
                    float,
                    tuple[AlignedLineViews, set[str], list[np.ndarray]] | None,
                ]
            ],
            list[tuple[RoiRole, int]],
        ]:
            out_lines: list[
                tuple[
                    RoiRole,
                    int,
                    ConsensusLineBox,
                    str,
                    float,
                    tuple[AlignedLineViews, set[str], list[np.ndarray]] | None,
                ]
            ] = []
            out_conflicts: list[tuple[RoiRole, int]] = []
            for role, ev_idx, slice_probs, alv in ready_lines:
                try:
                    txt, conf, fused_2d = fuse_aligned_ctc_probs_with_diagnostics(
                        slice_probs,
                        alv.weights,
                        character,
                        has_cleaned_view=alv.has_cleaned_view,
                    )
                    suspected = detect_ctc_narrow_punct_squeeze(fused_2d, character)
                    retry_info: tuple[AlignedLineViews, set[str], list[np.ndarray]] | None = None
                    if suspected and alv.views:
                        retry_info = (
                            alv,
                            suspected,
                            [shift_rec_crop_half_stride(c) for c in alv.views],
                        )
                finally:
                    alv.views.clear()
                out_lines.append((role, ev_idx, alv.line_box, txt, conf, retry_info))
                if (
                    video_path is not None
                    and len(events_by_role[role][ev_idx].timestamps)
                    >= _min_conflict_event_frames(settings.sample_fps)
                    and detect_raw_view_text_conflict(
                        slice_probs,
                        alv.raw_view_offset,
                        alv.raw_view_frame_indices,
                        character,
                    )
                ):
                    out_conflicts.append((role, ev_idx))
            return out_lines, out_conflicts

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

        def _emit_stage3_progress() -> None:
            if on_progress:
                pct = 0.75 + 0.20 * min(1.0, processed_crops / float(total_crops))
                on_progress(
                    pct,
                    f"阶段3/3：去背景融合识别 ({processed_crops}/{total_crops})",
                )

        n_fuse = min(4, max(1, (os.cpu_count() or 4) // 2))
        pending_fuses: deque[tuple[str, int, Future[Any]]] = deque()
        phase_retries_by_bucket: dict[
            int,
            list[
                tuple[
                    RoiRole,
                    int,
                    int,
                    AlignedLineViews,
                    str,
                    float,
                    set[str],
                    list[np.ndarray],
                ]
            ],
        ] = {}

        def _drain_one_fuse() -> None:
            nonlocal processed_crops
            kind, n_crops, fut = pending_fuses.popleft()
            res = fut.result()
            if kind == "event":
                out_lines, out_conflicts = res
                for role, ev_idx, lbox, txt, conf, retry_info in out_lines:
                    line_list = decoded_lines.setdefault((role, ev_idx), [])
                    line_pos = len(line_list)
                    line_list.append((lbox, txt, conf))
                    if retry_info is not None:
                        alv_ref, suspected, shifted_crops = retry_info
                        retry_bw = _predict_crop_rec_bucket(shifted_crops[0])
                        phase_retries_by_bucket.setdefault(retry_bw, []).append(
                            (
                                role,
                                ev_idx,
                                line_pos,
                                alv_ref,
                                txt,
                                conf,
                                suspected,
                                shifted_crops,
                            )
                        )
                for ckey in out_conflicts:
                    conflict_event_keys.add(ckey)
            else:
                for a_idx, f_idx, b_idx, txt, conf in res:
                    amb_box_decoded[(a_idx, f_idx, b_idx)] = (txt, conf)
            processed_crops += n_crops
            _emit_stage3_progress()

        iter_bucket_fn = getattr(self.ocr_engine, "iter_rec_probs_bucket", None)
        run_texts_fn = getattr(self.ocr_engine, "run_rec_texts_batch", None)
        bs_fn = getattr(self.ocr_engine, "rec_batch_size_for_bucket", None)

        def _apply_phase_retry_result(
            item: tuple[
                RoiRole,
                int,
                int,
                AlignedLineViews,
                str,
                float,
                set[str],
                list[np.ndarray],
            ],
            shift_probs: list[Any],
        ) -> None:
            role, ev_idx, line_pos, alv_ref, orig_txt, orig_conf, suspected, _ = item
            s_txt, s_conf, s_fused = fuse_aligned_ctc_probs_with_diagnostics(
                shift_probs,
                alv_ref.weights,
                character,
                has_cleaned_view=alv_ref.has_cleaned_view,
            )
            if should_accept_phase_shifted_result(
                orig_txt,
                orig_conf,
                s_txt,
                s_conf,
                s_fused,
                character,
                suspected,
            ):
                decoded_lines[(role, ev_idx)][line_pos] = (
                    alv_ref.line_box,
                    s_txt,
                    s_conf,
                )

        def _run_phase_retries_for_bucket(
            retry_bw: int,
            retry_items: list[
                tuple[
                    RoiRole,
                    int,
                    int,
                    AlignedLineViews,
                    str,
                    float,
                    set[str],
                    list[np.ndarray],
                ]
            ],
        ) -> bool:
            if not retry_items:
                return True
            if callable(iter_bucket_fn):
                r_counts = [len(item[7]) for item in retry_items]

                def _iter_retry_crops() -> Iterator[np.ndarray]:
                    for item in retry_items:
                        crops = item[7]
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
                                _apply_phase_retry_result(retry_items[r_pos], cur_probs)
                                r_pos += 1
                                cur_probs = []
                                cur_need = r_counts[r_pos] if r_pos < len(r_counts) else 0
                finally:
                    close_fn = getattr(prob_iter, "close", None)
                    if callable(close_fn):
                        close_fn()
                if r_pos != len(retry_items):
                    raise RuntimeError(
                        f"Stage 3 phase-retry streaming Rec count mismatch for bucket {retry_bw}: "
                        f"consumed {r_pos}/{len(retry_items)} lines"
                    )
                return True

            sub_limit = 64 if retry_bw >= 640 else 128
            batch_items: list[
                tuple[
                    RoiRole,
                    int,
                    int,
                    AlignedLineViews,
                    str,
                    float,
                    set[str],
                    list[np.ndarray],
                ]
            ] = []
            batch_crops: list[np.ndarray] = []

            def _flush_retry_batch() -> bool:
                if not batch_crops:
                    return True
                if cancel_event is not None and cancel_event.is_set():
                    return False
                all_probs = self.ocr_engine.run_rec_probs_batch(batch_crops)
                off = 0
                for item in batch_items:
                    cnt = len(item[7])
                    _apply_phase_retry_result(item, all_probs[off : off + cnt])
                    item[7].clear()
                    off += cnt
                batch_items.clear()
                batch_crops.clear()
                return True

            for item in retry_items:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                crops = item[7]
                if batch_crops and len(batch_crops) + len(crops) > sub_limit:
                    if not _flush_retry_batch():
                        return False
                batch_items.append(item)
                batch_crops.extend(crops)
                if len(batch_crops) >= sub_limit:
                    if not _flush_retry_batch():
                        return False
            return _flush_retry_batch()

        with ThreadPoolExecutor(
            max_workers=n_fuse, thread_name_prefix="Stage3Fuse"
        ) as fuse_pool:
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
                                            cur_need = (
                                                plan[plan_pos][3]
                                                if plan_pos < len(plan)
                                                else 0
                                            )
                                    if ready_items:
                                        fut = fuse_pool.submit(
                                            _fuse_event_lines, ready_items
                                        )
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
                            chunk_meta: list[
                                tuple[RoiRole, int, int, int, AlignedLineViews]
                            ] = []

                            def _flush_event_subbatch() -> bool:
                                if not chunk_crops:
                                    return True
                                if cancel_event is not None and cancel_event.is_set():
                                    return False
                                n_c = len(chunk_crops)
                                chunk_probs = self.ocr_engine.run_rec_probs_batch(chunk_crops)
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

                    same_bw_retries = phase_retries_by_bucket.pop(bucket_w, [])
                    if same_bw_retries:
                        if not _run_phase_retries_for_bucket(bucket_w, same_bw_retries):
                            return []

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
                                for (a_idx, f_idx, b_idx), (txt, conf) in zip(
                                    amb_meta, decoded
                                ):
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
                                amb_probs = self.ocr_engine.run_rec_probs_batch(amb_crops)
                                fut = fuse_pool.submit(
                                    _decode_amb_subbatch, amb_probs, amb_meta
                                )
                                pending_fuses.append(("amb", len(amb_crops), fut))
                                while len(pending_fuses) >= 2:
                                    if cancel_event is not None and cancel_event.is_set():
                                        return []
                                    _drain_one_fuse()

                while pending_fuses:
                    if cancel_event is not None and cancel_event.is_set():
                        return []
                    _drain_one_fuse()

                for rem_bw in sorted(phase_retries_by_bucket):
                    if cancel_event is not None and cancel_event.is_set():
                        return []
                    if not _run_phase_retries_for_bucket(
                        rem_bw, phase_retries_by_bucket.pop(rem_bw)
                    ):
                        return []
            finally:
                for _, _, fut in pending_fuses:
                    fut.cancel()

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
                if joined_txt:
                    event_texts[(role, ev_idx)] = (joined_txt, mean_conf, lboxes)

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
                            if matches_boundary_text(
                                ft, rep_r, settings.similarity_threshold
                            )
                            else (
                                text_similarity(ft, rep_r, fold_cjk_variants=True)
                                if ft
                                else 0.0
                            )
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
                            if matches_boundary_text(
                                ft, rep_l, settings.similarity_threshold
                            )
                            else (
                                text_similarity(ft, rep_l, fold_cjk_variants=True)
                                if ft
                                else 0.0
                            )
                            for ft in texts
                        ],
                        dtype=np.float32,
                    )
                    b_ts, new_margin = refine_boundary_changepoint(
                        amb.timestamps, s_l, None, mode="disappear", thresh=0.52
                    )
                    ev_l = events[amb.left_idx]
                    if new_margin > amb.old_margin and b_ts >= ev_l.first_seen_t - 0.04:
                        ev_l.end_sec = (
                            min(meta.duration_sec, b_ts)
                            if meta.duration_sec > 0.0
                            else b_ts
                        )
                elif (
                    amb.mode == "switch"
                    and amb.left_idx is not None
                    and amb.right_idx is not None
                ):
                    rep_l = event_texts.get((amb.role, amb.left_idx), ("", 0.0, []))[0]
                    rep_r = event_texts.get((amb.role, amb.right_idx), ("", 0.0, []))[0]
                    if not rep_l or not rep_r:
                        continue
                    s_l = np.array(
                        [
                            text_similarity(ft, rep_l, fold_cjk_variants=True)
                            if ft
                            else 0.0
                            for ft in texts
                        ],
                        dtype=np.float32,
                    )
                    s_r = np.array(
                        [
                            text_similarity(ft, rep_r, fold_cjk_variants=True)
                            if ft
                            else 0.0
                            for ft in texts
                        ],
                        dtype=np.float32,
                    )
                    b_ts, new_margin = refine_boundary_changepoint(
                        amb.timestamps, s_l, s_r, mode="switch", thresh=0.52
                    )
                    ev_l = events[amb.left_idx]
                    ev_r = events[amb.right_idx]
                    if new_margin > amb.old_margin and (
                        ev_l.first_seen_t - 0.04
                    ) <= b_ts <= (ev_r.last_seen_t + 0.04):
                        ev_l.end_sec = b_ts
                        ev_r.start_sec = b_ts

        # Intra-event conflict resolution AFTER boundary refinement (so amb indices stay valid)
        split_events_map: dict[
            tuple[RoiRole, int],
            list[tuple[float, float, str, float, list[ConsensusLineBox]]],
        ] = {}
        if video_path is not None and conflict_event_keys:
            for role, ev_idx in sorted(conflict_event_keys, key=lambda it: (it[0].value, it[1])):
                if cancel_event is not None and cancel_event.is_set():
                    return []
                et = event_texts.get((role, ev_idx))
                base_lboxes = et[2] if et is not None else []
                resolved_subs = self._resolve_intra_event_conflict(
                    video_path=video_path,
                    meta=meta,
                    ev=events_by_role[role][ev_idx],
                    crop_rect=pixel_rects[role],
                    base_lboxes=base_lboxes,
                    settings=settings,
                    hdr_lut=hdr_lut,
                    cancel_event=cancel_event,
                    character=character,
                )
                if resolved_subs is not None:
                    split_events_map[(role, ev_idx)] = resolved_subs

        # Dim 4 Post-Rec Watermark Check + Confidence/Duration Filtering
        raw_entries: list[SubtitleEntry] = []
        for role, events in events_by_role.items():
            _, _, roi_w, roi_h = pixel_rects[role]
            rw = float(max(1, roi_w))
            rh = float(max(1, roi_h))
            prof = profiles_by_role.get(role)
            role_min_conf = (
                profile_matched_min_confidence(settings.min_confidence)
                if prof is not None
                else settings.min_confidence
            )

            resolved_items: list[
                tuple[float, float, str, float, list[ConsensusLineBox]]
            ] = []
            for ev_idx in range(len(events)):
                split_subs = split_events_map.get((role, ev_idx))
                if split_subs is not None:
                    resolved_items.extend(split_subs)
                    continue
                et = event_texts.get((role, ev_idx))
                if et is None:
                    continue
                txt, conf, lboxes = et
                ev = events[ev_idx]
                resolved_items.append(
                    (float(ev.start_sec), float(ev.end_sec), txt, float(conf), lboxes)
                )

            event_specs: list[tuple[tuple[float, float, float, float], str]] = []
            for _, _, txt, _, lboxes in resolved_items:
                bbox = (
                    min(b.x1 for b in lboxes) / rw,
                    min(b.y1 for b in lboxes) / rh,
                    max(b.x2 for b in lboxes) / rw,
                    max(b.y2 for b in lboxes) / rh,
                )
                event_specs.append((bbox, txt))

            dropped_local = (
                filter_post_rec_watermarks(event_specs, profile=prof)
                if settings.filter_background_text
                else set()
            )

            role_entries: list[SubtitleEntry] = []
            for local_i, (ev_start_s, ev_end_s, txt, conf, _) in enumerate(resolved_items):
                if local_i in dropped_local:
                    continue
                if not txt or conf < role_min_conf:
                    continue
                start_t = max(0.0, float(ev_start_s))
                end_t = (
                    min(meta.duration_sec, float(ev_end_s))
                    if meta.duration_sec > 0.0
                    else float(ev_end_s)
                )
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
                        text=txt,
                        confidence=conf,
                    )
                )
            raw_entries.extend(role_entries)

        if on_progress:
            on_progress(0.98, "阶段3/3：去背景融合识别 (合并收敛)")

        return consolidate_final_entries(
            raw_entries,
            similarity_threshold=settings.similarity_threshold,
            max_gap_sec=0.35,
        )

    # ------------------------------------------------------------------
    # Legacy Mock-Engine Compatibility Path (for duck-typed test doubles)
    # ------------------------------------------------------------------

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

    def _run_legacy_mock_pipeline(
        self,
        video_path: Path,
        meta: VideoMeta,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
        span_sec: float,
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
        on_live_entry: LiveEntryCallback | None,
    ) -> list[SubtitleEntry]:
        stage1_weight = 0.75 if settings.enable_boundary_refine else 1.0
        total_stages = 2 if settings.enable_boundary_refine else 1
        stage1_prefix = f"阶段1/{total_stages}：识别字幕内容"
        if on_progress:
            on_progress(0.0, f"{stage1_prefix}...")

        samples_by_role: dict[RoiRole, list[FrameOcrSample]] = {
            role: [] for role in pixel_rects
        }
        frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]] = {
            role: [] for role in pixel_rects
        }
        ocr_frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]] = {
            role: [] for role in pixel_rects
        }
        live_active_text: dict[RoiRole, str] = {}
        live_active_start: dict[RoiRole, float] = {}
        live_active_conf: dict[RoiRole, list[float]] = {}

        completed = self._run_legacy_stage1_sync(
            video_path=video_path,
            pixel_rects=pixel_rects,
            settings=settings,
            safe_start=safe_start,
            safe_end=safe_end,
            span_sec=span_sec,
            stage1_weight=stage1_weight,
            stage1_prefix=stage1_prefix,
            samples_by_role=samples_by_role,
            frame_boxes_by_role=frame_boxes_by_role,
            live_active_text=live_active_text,
            live_active_start=live_active_start,
            live_active_conf=live_active_conf,
            cancel_event=cancel_event,
            on_progress=on_progress,
            on_live_entry=on_live_entry,
            ocr_frame_boxes_by_role=ocr_frame_boxes_by_role,
        )
        if not completed or (cancel_event is not None and cancel_event.is_set()):
            return []

        if on_live_entry is not None:
            for role in pixel_rects:
                if role in live_active_text:
                    end_t = (
                        safe_end
                        if safe_end is not None
                        else live_active_start[role]
                        + (1.0 / max(0.2, settings.sample_fps))
                    )
                    confs = live_active_conf[role]
                    mean_conf = sum(confs) / len(confs)
                    if (
                        (end_t - live_active_start[role]) + 1e-4
                        >= settings.min_duration_sec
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
        if settings.filter_background_text and hasattr(
            self.ocr_engine, "recognize_boxes_batch"
        ):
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

        segments_by_role: dict[RoiRole, list[CoarseSegment]] = {
            role: build_coarse_segments(
                role=role,
                samples=samples,
                similarity_threshold=settings.similarity_threshold,
                sample_fps=settings.sample_fps,
                video_duration_sec=meta.duration_sec,
            )
            for role, samples in samples_by_role.items()
        }

        if settings.enable_boundary_refine:
            self._refine_legacy_boundaries(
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
                end_t = (
                    min(meta.duration_sec, seg.end_sec)
                    if meta.duration_sec > 0
                    else seg.end_sec
                )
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

    def _run_legacy_stage1_sync(
        self,
        video_path: Path,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
        span_sec: float,
        stage1_weight: float,
        stage1_prefix: str,
        samples_by_role: dict[RoiRole, list[FrameOcrSample]],
        frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]],
        live_active_text: dict[RoiRole, str],
        live_active_start: dict[RoiRole, float],
        live_active_conf: dict[RoiRole, list[float]],
        cancel_event: threading.Event | None,
        on_progress: ProgressCallback | None,
        on_live_entry: LiveEntryCallback | None,
        ocr_frame_boxes_by_role: dict[RoiRole, list[list[BoxFeature]]],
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

                samples_by_role[role].append(
                    FrameOcrSample(timestamp_sec=ts, text=text, confidence=conf)
                )
                frame_boxes_by_role[role].append(feats)
                if img_idx is not None and feats:
                    ocr_frame_boxes_by_role[role].append(feats)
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
                last_ts = ts

            timeline.clear()
            pending_imgs.clear()
            if on_progress and span_sec > 0:
                frac = min(1.0, max(0.0, (last_ts - safe_start) / span_sec))
                on_progress(
                    frac * stage1_weight,
                    f"{stage1_prefix} ({_format_progress_tc(last_ts)})",
                )

        for ts, role_frames in stream_roi_frames(
            video_path=video_path,
            roi_pixel_rects=pixel_rects,
            sample_fps=settings.sample_fps,
            ffmpeg_path=self.ffmpeg_path,
            start_sec=safe_start,
            end_sec=safe_end,
            cancel_event=cancel_event,
        ):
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

    def _build_legacy_boundary_chunks(
        self,
        meta: VideoMeta,
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        segments_by_role: dict[RoiRole, list[CoarseSegment]],
        settings: OcrSettings,
        safe_start: float,
        safe_end: float | None,
    ) -> tuple[list[_LegacyWindowChunk], int]:
        step_sec = 1.0 / max(0.2, settings.sample_fps)
        pad = 0.25 * step_sec
        max_end = safe_end if safe_end is not None else meta.duration_sec
        target_fps = max(15.0, min(_STAGE2_MAX_FPS, float(meta.fps or 25.0)))

        tasks_by_role: dict[RoiRole, list[_LegacyBoundaryTask]] = {}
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
                        _LegacyBoundaryTask(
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
                            _LegacyBoundaryTask(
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

        chunks: list[_LegacyWindowChunk] = []
        for role, rtasks in tasks_by_role.items():
            rtasks.sort(key=lambda t: (t.win_start, t.win_end))
            _, _, rw, rh = pixel_rects[role]
            frame_bytes = max(1, rw * rh * 3)
            max_chunk_sec = min(
                8.0,
                max(2.0, _LEGACY_STAGE2_MAX_CHUNK_BYTES / float(frame_bytes * target_fps)),
            )

            cur_chunk: _LegacyWindowChunk | None = None
            for task in rtasks:
                if cur_chunk is None:
                    cur_chunk = _LegacyWindowChunk(
                        role=role,
                        start_sec=task.win_start,
                        end_sec=task.ext_end,
                        tasks=[task],
                    )
                    continue
                new_end = max(cur_chunk.end_sec, task.ext_end)
                if (
                    task.win_start - cur_chunk.end_sec <= _LEGACY_STAGE2_COALESCE_GAP_SEC
                    and (new_end - cur_chunk.start_sec) <= max_chunk_sec
                ):
                    cur_chunk.end_sec = new_end
                    cur_chunk.tasks.append(task)
                else:
                    chunks.append(cur_chunk)
                    cur_chunk = _LegacyWindowChunk(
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

    def _refine_legacy_boundaries(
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
        chunks, total = self._build_legacy_boundary_chunks(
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
            chunk: _LegacyWindowChunk, chunk_frames: list[tuple[float, np.ndarray]]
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
        in_flight: deque[
            tuple[_LegacyWindowChunk, Future[list[tuple[float, np.ndarray]]]]
        ] = deque()

        with ThreadPoolExecutor(
            max_workers=_LEGACY_STAGE2_PREFETCH_WORKERS,
            thread_name_prefix="LegacyStage2Prefetch",
        ) as pool:
            def _fill_prefetch() -> None:
                while len(in_flight) < _LEGACY_STAGE2_PREFETCH_WORKERS:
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
                        or (
                            len(active_states) < target_batch
                            and active_bytes < _LEGACY_STAGE2_POOL_BYTES_CAP
                        )
                    ):
                        ch, fut = in_flight.popleft()
                        chunk_frames = fut.result()
                        _fill_prefetch()
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        _enqueue_chunk_states(ch, chunk_frames)

                    if not active_states:
                        continue

                    ocr_out = _recognize_stage2_states(
                        active_states, settings.min_confidence
                    )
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
                            active_bytes = max(
                                0, active_bytes - sum(img.nbytes for _, img in st.frames)
                            )
                            _finish_task(st)

                    active_states = still_active
            finally:
                for _, fut in in_flight:
                    fut.cancel()
