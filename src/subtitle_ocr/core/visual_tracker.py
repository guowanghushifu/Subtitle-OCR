"""Visual stroke tracking, continuity grouping, and 1D global optimal changepoint refinement."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ..models import RoiRole
from .measurements import DetBox

if TYPE_CHECKING:
    from .revision import Seam

_DEFAULT_GRAD_SIZE: tuple[int, int] = (48, 384)
_DEFAULT_TEMPLATE_SIZE: tuple[int, int] = (56, 768)
_MIN_COMPACT_STROKE_MAG = 12.0
_MIN_TEMPLATE_STROKE_MAG = 48.0
_MIN_MISSING_STROKE_MAG = 16.0
_TEMPLATE_NORM_FLOOR_RATIO = 0.15


@dataclass(slots=True)
class VisualFrameRecord:
    """Compact per-frame visual descriptor for Stage 1 segmentation (zero raw frame retention)."""

    frame_idx: int
    timestamp_sec: float
    det_prob_map: np.ndarray  # uint8[H, W], typically (32, 192)
    grad_x: np.ndarray | None = None  # int8[48, 384], present only when frame has boxes
    grad_y: np.ndarray | None = None  # int8[48, 384], present only when frame has boxes
    band_boxes: dict[int, list[DetBox]] = field(default_factory=dict)


@dataclass(slots=True)
class ContinuityResult:
    """Visual continuity verdict and similarity metrics between two frames."""

    same_cue: bool
    stroke_grad_cos: float
    det_iou: float
    span_iou: float
    per_band: dict[int, dict[str, float | bool]] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


@dataclass(slots=True)
class VisualSubtitleEvent:
    """Timed event with evidence for local boundary measurement and readout."""

    role: RoiRole
    event_idx: int
    start_sec: float
    end_sec: float
    first_seen_t: float
    last_seen_t: float
    prev_diff_t: float | None
    next_diff_t: float | None
    abut_prev: bool
    abut_next: bool
    frame_indices: list[int]
    timestamps: list[float]
    band_boxes_per_frame: list[dict[int, list[DetBox]]]
    band_polarities: dict[int, str]
    interior_timestamps: list[float]
    readings: list[tuple[str, float]] = field(default_factory=list)
    row_readings: list[list[tuple[str, float]]] = field(default_factory=list)
    seam: Seam | None = None
    center_axis: float | None = None


def _to_gray_float32(image_bgr: np.ndarray) -> np.ndarray:
    """Convert uint8/float32 BGR or gray image to float32 grayscale in [0, 255]."""
    arr = np.asarray(image_bgr)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        if arr.shape[2] == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[:, :, 0]
    else:
        gray = arr

    gray_f = gray.astype(np.float32, copy=False)
    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.max(gray_f)) if gray_f.size > 0 else 0.0
        min_val = float(np.min(gray_f)) if gray_f.size > 0 else 0.0
        if max_val <= 1.0 + 1e-5 and min_val >= -1e-5:
            gray_f = gray_f * 255.0
    return gray_f


def _resize_gray(gray_f: np.ndarray, height: int, width: int) -> np.ndarray:
    sh, sw = gray_f.shape[:2]
    if sh == height and sw == width:
        return gray_f
    interp = cv2.INTER_AREA if (sh >= height and sw >= width) else cv2.INTER_LINEAR
    return cv2.resize(gray_f, (width, height), interpolation=interp)


def extract_compact_gradients(
    image_bgr: np.ndarray,
    size: tuple[int, int] = _DEFAULT_GRAD_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute int8 quantized Sobel (gx, gy) at ``size=(H, W)`` for compact storage."""
    gh = max(1, int(size[0]))
    gw = max(1, int(size[1]))
    if image_bgr is None or image_bgr.size == 0:
        return np.zeros((gh, gw), dtype=np.int8), np.zeros((gh, gw), dtype=np.int8)

    gray_f = _to_gray_float32(image_bgr)
    resized = _resize_gray(gray_f, gh, gw)
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)

    max_abs = max(
        float(np.max(np.abs(gx))) if gx.size > 0 else 0.0,
        float(np.max(np.abs(gy))) if gy.size > 0 else 0.0,
    )
    # Preserve direction exactly without per-axis clipping while keeping flat noise < 12.0
    scale = max(6.0, max_abs / 127.0)
    qx = np.clip(np.rint(gx / scale), -127, 127).astype(np.int8)
    qy = np.clip(np.rint(gy / scale), -127, 127).astype(np.int8)
    return qx, qy


def _union_bbox(boxes: list[DetBox]) -> tuple[float, float, float, float]:
    x1 = max(0.0, min(b.x1 for b in boxes))
    y1 = max(0.0, min(b.y1 for b in boxes))
    x2 = min(1.0, max(b.x2 for b in boxes))
    y2 = min(1.0, max(b.y2 for b in boxes))
    return x1, y1, max(x1 + 1e-4, x2), max(y1 + 1e-4, y2)


def _rect_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-8, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-8, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / max(1e-8, area_a + area_b - inter))


def _norm_rect_to_grid(
    bbox: tuple[float, float, float, float],
    gh: int,
    gw: int,
    pad: int = 0,
) -> tuple[int, int, int, int]:
    gx1 = max(0, min(gw - 1, int(math.floor(bbox[0] * gw)) - pad))
    gy1 = max(0, min(gh - 1, int(math.floor(bbox[1] * gh)) - pad))
    gx2 = max(gx1 + 1, min(gw, int(math.ceil(bbox[2] * gw)) + pad))
    gy2 = max(gy1 + 1, min(gh, int(math.ceil(bbox[3] * gh)) + pad))
    return gx1, gy1, gx2, gy2


def _compute_prob_soft_iou(
    pm_a: np.ndarray,
    pm_b: np.ndarray,
    bbox: tuple[float, float, float, float],
) -> float:
    if pm_a.size == 0 or pm_b.size == 0 or pm_a.shape != pm_b.shape:
        return 0.0
    ph, pw = pm_a.shape[:2]
    cx1, cy1, cx2, cy2 = _norm_rect_to_grid(bbox, ph, pw, pad=1)
    # Use full horizontal span inside the band's vertical span when boxes are wide or narrow
    pa = pm_a[cy1:cy2, cx1:cx2].astype(np.float32) / 255.0
    pb = pm_b[cy1:cy2, cx1:cx2].astype(np.float32) / 255.0
    union = float(np.sum(np.maximum(pa, pb)))
    if union <= 1e-6:
        return 0.0
    inter = float(np.sum(np.minimum(pa, pb)))
    return float(max(0.0, min(1.0, inter / union)))


def _slice_gradients(
    prev_rec: VisualFrameRecord,
    cur_rec: VisualFrameRecord,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if (
        prev_rec.grad_x is None
        or prev_rec.grad_y is None
        or cur_rec.grad_x is None
        or cur_rec.grad_y is None
    ):
        return None
    if prev_rec.grad_x.shape != cur_rec.grad_x.shape or prev_rec.grad_x.size == 0:
        return None
    gh, gw = prev_rec.grad_x.shape[:2]
    gx1, gy1, gx2, gy2 = _norm_rect_to_grid(bbox, gh, gw, pad=0)
    px = prev_rec.grad_x[gy1:gy2, gx1:gx2].astype(np.float32)
    py = prev_rec.grad_y[gy1:gy2, gx1:gx2].astype(np.float32)
    cx = cur_rec.grad_x[gy1:gy2, gx1:gx2].astype(np.float32)
    cy = cur_rec.grad_y[gy1:gy2, gx1:gx2].astype(np.float32)
    return px, py, cx, cy


def _stroke_cos_on_slices(
    px: np.ndarray,
    py: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
) -> float:
    mag_p = np.hypot(px, py)
    mag_c = np.hypot(cx, cy)
    if mag_p.size == 0:
        return 0.0
    thr_p = max(_MIN_COMPACT_STROKE_MAG, float(np.percentile(mag_p, 85)))
    thr_c = max(_MIN_COMPACT_STROKE_MAG, float(np.percentile(mag_c, 85)))
    mask = (mag_p >= thr_p) | (mag_c >= thr_c)
    if not np.any(mask):
        return 0.0

    px_m = px[mask]
    py_m = py[mask]
    cx_m = cx[mask]
    cy_m = cy[mask]
    norm_p = float(np.sqrt(np.sum(px_m * px_m + py_m * py_m)))
    norm_c = float(np.sqrt(np.sum(cx_m * cx_m + cy_m * cy_m)))
    if norm_p <= 1e-6 or norm_c <= 1e-6:
        return 0.0
    dot = float(np.sum(px_m * cx_m + py_m * cy_m))
    return float(max(-1.0, min(1.0, dot / (norm_p * norm_c))))


def _check_missing_band_occlusion(
    present_rec: VisualFrameRecord,
    missing_rec: VisualFrameRecord,
    present_boxes: list[DetBox],
    present_is_prev: bool,
) -> tuple[bool, float]:
    """Return ``(occlusion_safe, band_cos)`` when a secondary band drops empty in one frame."""
    bbox = _union_bbox(present_boxes)
    slices = (
        _slice_gradients(present_rec, missing_rec, bbox)
        if present_is_prev
        else _slice_gradients(missing_rec, present_rec, bbox)
    )
    if slices is None:
        # Fallback when gradient maps are absent (e.g. blank missing frame without gradients)
        if (
            present_rec.det_prob_map.size > 0
            and present_rec.det_prob_map.shape == missing_rec.det_prob_map.shape
        ):
            ph, pw = missing_rec.det_prob_map.shape[:2]
            cx1, cy1, cx2, cy2 = _norm_rect_to_grid(bbox, ph, pw, pad=0)
            miss_prob = float(np.mean(missing_rec.det_prob_map[cy1:cy2, cx1:cx2])) / 255.0
            if miss_prob >= 0.25:
                return False, 0.0
        return True, 0.0

    px, py, cx, cy = slices
    pres_x, pres_y, miss_x, miss_y = (px, py, cx, cy) if present_is_prev else (cx, cy, px, py)

    mag_pres = np.hypot(pres_x, pres_y)
    mag_miss = np.hypot(miss_x, miss_y)
    thr_pres = max(_MIN_COMPACT_STROKE_MAG, float(np.percentile(mag_pres, 85)))
    pres_mask = mag_pres >= thr_pres
    pres_count = int(np.sum(pres_mask))
    if pres_count == 0:
        return True, 1.0

    pres_norm = float(np.sqrt(np.sum(pres_x[pres_mask] ** 2 + pres_y[pres_mask] ** 2)))
    thr_miss = max(_MIN_MISSING_STROKE_MAG, float(np.percentile(mag_miss, 85)))
    miss_mask = mag_miss >= thr_miss
    miss_count = int(np.sum(miss_mask))
    miss_norm = (
        float(np.sqrt(np.sum(miss_x[miss_mask] ** 2 + miss_y[miss_mask] ** 2)))
        if miss_count > 0
        else 0.0
    )

    # Smooth wash or solid occlusion bars lack multi-column vertical glyph strokes (|gx|)
    col_has_gx = np.any(np.abs(miss_x) >= 14.0, axis=0)
    gx_col_ratio = float(np.mean(col_has_gx)) if col_has_gx.size > 0 else 0.0
    has_distinct_energy = (
        miss_count >= max(6, int(0.20 * pres_count))
        and miss_norm >= 0.30 * max(1e-6, pres_norm)
        and gx_col_ratio >= 0.18
    )
    if not has_distinct_energy:
        return True, 0.0

    band_cos = _stroke_cos_on_slices(px, py, cx, cy)
    return (band_cos >= 0.45), band_cos


def compute_visual_continuity(
    prev_rec: VisualFrameRecord,
    cur_rec: VisualFrameRecord,
) -> ContinuityResult:
    """Evaluate visual stroke continuity per active band between two consecutive records."""
    prev_bands = {b: boxes for b, boxes in prev_rec.band_boxes.items() if boxes}
    cur_bands = {b: boxes for b, boxes in cur_rec.band_boxes.items() if boxes}
    all_bands = sorted(set(prev_bands.keys()) | set(cur_bands.keys()))

    if not all_bands:
        return ContinuityResult(
            same_cue=True,
            stroke_grad_cos=1.0,
            det_iou=1.0,
            span_iou=1.0,
        )

    shared_bands = [b for b in all_bands if b in prev_bands and b in cur_bands]
    if not shared_bands:
        return ContinuityResult(
            same_cue=False,
            stroke_grad_cos=0.0,
            det_iou=0.0,
            span_iou=0.0,
        )

    has_asymmetric = len(shared_bands) < len(all_bands)
    per_band: dict[int, dict[str, float | bool]] = {}
    shared_cos_list: list[float] = []
    shared_det_list: list[float] = []
    shared_span_list: list[float] = []
    all_shared_ok = True
    all_asymmetric_ok = True
    conflict_cos: list[float] = []

    for b in all_bands:
        p_boxes = prev_bands.get(b)
        c_boxes = cur_bands.get(b)
        if p_boxes and c_boxes:
            p_rect = _union_bbox(p_boxes)
            c_rect = _union_bbox(c_boxes)
            u_rect = (
                min(p_rect[0], c_rect[0]),
                min(p_rect[1], c_rect[1]),
                max(p_rect[2], c_rect[2]),
                max(p_rect[3], c_rect[3]),
            )
            span_iou = _rect_iou(p_rect, c_rect)
            det_iou = _compute_prob_soft_iou(
                prev_rec.det_prob_map, cur_rec.det_prob_map, u_rect
            )
            slices = _slice_gradients(prev_rec, cur_rec, u_rect)
            if slices is not None:
                stroke_cos = _stroke_cos_on_slices(*slices)
                if has_asymmetric:
                    band_ok = (stroke_cos >= 0.80 and span_iou >= 0.78) or (
                        stroke_cos >= 0.68 and det_iou >= 0.85 and span_iou >= 0.85
                    )
                else:
                    band_ok = (stroke_cos >= 0.72) or (
                        stroke_cos >= 0.60 and det_iou >= 0.72
                    )
            else:
                stroke_cos = det_iou
                band_ok = (
                    (det_iou >= 0.72 and span_iou >= 0.78)
                    if has_asymmetric
                    else (det_iou >= 0.72 and span_iou >= 0.65)
                )

            per_band[b] = {
                "stroke_grad_cos": stroke_cos,
                "det_iou": det_iou,
                "span_iou": span_iou,
                "same_cue": band_ok,
            }
            shared_cos_list.append(stroke_cos)
            shared_det_list.append(det_iou)
            shared_span_list.append(span_iou)
            if not band_ok:
                all_shared_ok = False
        else:
            present_is_prev = bool(p_boxes)
            present_boxes = p_boxes if p_boxes is not None else c_boxes
            assert present_boxes is not None
            occ_ok, occ_cos = _check_missing_band_occlusion(
                prev_rec if present_is_prev else cur_rec,
                cur_rec if present_is_prev else prev_rec,
                present_boxes,
                present_is_prev=present_is_prev,
            )
            per_band[b] = {
                "stroke_grad_cos": occ_cos,
                "det_iou": 0.0,
                "span_iou": 0.0,
                "same_cue": occ_ok,
            }
            if not occ_ok:
                all_asymmetric_ok = False
                conflict_cos.append(occ_cos)

    if len(shared_bands) >= 2 and not all_shared_ok:
        has_anchored_band = any(
            bool(per_band[b]["same_cue"])
            and float(per_band[b]["stroke_grad_cos"]) >= 0.75
            and float(per_band[b]["det_iou"]) >= 0.85
            and float(per_band[b]["span_iou"]) >= 0.88
            for b in shared_bands
        )
        if has_anchored_band:
            for b in shared_bands:
                info = per_band[b]
                if not info["same_cue"] and (
                    (
                        float(info["det_iou"]) >= 0.82
                        and float(info["span_iou"]) >= 0.88
                        and float(info["stroke_grad_cos"]) >= 0.05
                    )
                    or (
                        float(info["stroke_grad_cos"]) >= 0.48
                        and float(info["det_iou"]) >= 0.68
                        and float(info["span_iou"]) >= 0.75
                    )
                ):
                    info["same_cue"] = True
            all_shared_ok = all(bool(per_band[b]["same_cue"]) for b in shared_bands)

    same_cue = all_shared_ok and all_asymmetric_ok
    agg_cos = min(shared_cos_list)
    if conflict_cos:
        agg_cos = min(agg_cos, min(conflict_cos))
    agg_det = min(shared_det_list)
    agg_span = min(shared_span_list)

    return ContinuityResult(
        same_cue=same_cue,
        stroke_grad_cos=float(agg_cos),
        det_iou=float(agg_det),
        span_iou=float(agg_span),
        per_band=per_band,
    )


def _score_record_for_fusion(rec: VisualFrameRecord) -> tuple[int, float]:
    """Score one frame for fusion sampling by active band count and mean contrast/sharpness."""
    n_bands = 0
    scores: list[float] = []
    for boxes in rec.band_boxes.values():
        if not boxes:
            continue
        n_bands += 1
        for b in boxes:
            scores.append(float(b.visual.contrast) + 0.5 * float(b.visual.grad95))
    if not scores:
        return 0, 0.0
    return n_bands, float(np.mean(scores))


def _sample_interior_timestamps(
    timestamps: list[float],
    max_samples: int = 11,
    sample_fps: float = 5.0,
    frame_scores: list[tuple[int, float]] | None = None,
) -> list[float]:
    n = len(timestamps)
    if n == 0:
        return []
    if n <= 2:
        return list(timestamps)
    trim = 2 if (float(sample_fps) >= 7.5 and n >= 9) else 1
    inner = timestamps[trim:-trim]
    if len(inner) <= max_samples:
        return list(inner)
    if frame_scores is not None and len(frame_scores) == n:
        inner_scores = frame_scores[trim:-trim]
        edges = np.linspace(0, len(inner), max_samples + 1)
        chosen: list[float] = []
        for b in range(max_samples):
            lo = int(round(edges[b]))
            hi = min(len(inner), max(lo + 1, int(round(edges[b + 1]))))
            mid = 0.5 * (lo + hi - 1)
            best_i = max(
                range(lo, hi),
                key=lambda i: (inner_scores[i][0], inner_scores[i][1], -abs(i - mid)),
            )
            chosen.append(inner[best_i])
        return chosen
    indices = np.round(np.linspace(0, len(inner) - 1, max_samples)).astype(int)
    return [inner[int(i)] for i in indices]


@dataclass(slots=True)
class _RawVisualEvent:
    records: list[VisualFrameRecord]
    prev_diff_t: float | None
    next_diff_t: float | None
    abut_prev: bool
    abut_next: bool


def segment_visual_events(
    role: RoiRole,
    records: list[VisualFrameRecord],
    sample_fps: float,
    video_duration_sec: float = 0.0,
    band_polarities: dict[int, str] | None = None,
) -> list[VisualSubtitleEvent]:
    """Group consecutive active VisualFrameRecords into VisualSubtitleEvents."""
    if not records:
        return []

    ordered = sorted(records, key=lambda r: (r.frame_idx, r.timestamp_sec))
    fps_val = max(0.2, float(sample_fps))
    half_step = 0.5 / fps_val
    max_gap = min(1.0, max(0.40, 2.1 / fps_val))
    pol_map = dict(band_polarities) if band_polarities is not None else {}

    def _has_boxes(rec: VisualFrameRecord) -> bool:
        return any(bool(boxes) for boxes in rec.band_boxes.values())

    raw_events: list[_RawVisualEvent] = []
    cur_recs: list[VisualFrameRecord] = []
    cur_prev_diff_t: float | None = None
    cur_abut_prev = False
    last_inactive_t: float | None = None

    for rec in ordered:
        active = _has_boxes(rec)
        if not active:
            if cur_recs:
                raw_events.append(
                    _RawVisualEvent(
                        records=cur_recs,
                        prev_diff_t=cur_prev_diff_t,
                        next_diff_t=rec.timestamp_sec,
                        abut_prev=cur_abut_prev,
                        abut_next=False,
                    )
                )
                cur_recs = []
                cur_prev_diff_t = None
                cur_abut_prev = False
            last_inactive_t = rec.timestamp_sec
            continue

        if not cur_recs:
            cur_recs = [rec]
            cur_prev_diff_t = last_inactive_t
            cur_abut_prev = False
            continue

        prev_active = cur_recs[-1]
        cont = compute_visual_continuity(prev_active, rec)
        if cont.same_cue:
            cur_recs.append(rec)
        else:
            raw_events.append(
                _RawVisualEvent(
                    records=cur_recs,
                    prev_diff_t=cur_prev_diff_t,
                    next_diff_t=rec.timestamp_sec,
                    abut_prev=cur_abut_prev,
                    abut_next=True,
                )
            )
            cur_recs = [rec]
            cur_prev_diff_t = prev_active.timestamp_sec
            cur_abut_prev = True

    if cur_recs:
        raw_events.append(
            _RawVisualEvent(
                records=cur_recs,
                prev_diff_t=cur_prev_diff_t,
                next_diff_t=None,
                abut_prev=cur_abut_prev,
                abut_next=False,
            )
        )

    if not raw_events:
        return []

    # Bridge brief empty OCR/Det dropouts (<= 0.40s gap) when continuity passes
    max_bridge_idx_gap = max(2, int(round(0.40 * fps_val)))
    merged_raw: list[_RawVisualEvent] = [raw_events[0]]
    for nxt in raw_events[1:]:
        prev_ev = merged_raw[-1]
        last_prev_rec = prev_ev.records[-1]
        first_nxt_rec = nxt.records[0]
        can_bridge = (
            not (prev_ev.abut_next and nxt.abut_prev)
            and (first_nxt_rec.frame_idx - last_prev_rec.frame_idx) <= max_bridge_idx_gap
            and (first_nxt_rec.timestamp_sec - last_prev_rec.timestamp_sec) <= max_gap + 1e-6
            and compute_visual_continuity(last_prev_rec, first_nxt_rec).same_cue
        )
        if can_bridge:
            prev_ev.records.extend(nxt.records)
            prev_ev.next_diff_t = nxt.next_diff_t
            prev_ev.abut_next = nxt.abut_next
        else:
            merged_raw.append(nxt)

    events: list[VisualSubtitleEvent] = []
    for idx, raw in enumerate(merged_raw):
        recs = raw.records
        first_t = float(recs[0].timestamp_sec)
        last_t = float(recs[-1].timestamp_sec)
        start_sec = max(0.0, first_t - half_step)
        end_sec = last_t + half_step
        if video_duration_sec > 0.0:
            end_sec = min(float(video_duration_sec), end_sec)
        end_sec = max(start_sec, end_sec)
        timestamps = [float(r.timestamp_sec) for r in recs]

        events.append(
            VisualSubtitleEvent(
                role=role,
                event_idx=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                first_seen_t=first_t,
                last_seen_t=last_t,
                prev_diff_t=raw.prev_diff_t,
                next_diff_t=raw.next_diff_t,
                abut_prev=raw.abut_prev,
                abut_next=raw.abut_next,
                frame_indices=[int(r.frame_idx) for r in recs],
                timestamps=timestamps,
                band_boxes_per_frame=[r.band_boxes for r in recs],
                band_polarities=dict(pol_map),
                interior_timestamps=_sample_interior_timestamps(
                    timestamps,
                    max_samples=11,
                    sample_fps=fps_val,
                    frame_scores=[_score_record_for_fusion(r) for r in recs],
                ),
            )
        )

    return events


def build_stroke_template(
    interior_frames_bgr: list[np.ndarray],
    boxes: list[DetBox],
    grad_size: tuple[int, int] = _DEFAULT_TEMPLATE_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Compute reference temporal-median Sobel stroke template inside the union box of ``boxes``."""
    if not interior_frames_bgr or not boxes:
        return None

    gh = max(1, int(grad_size[0]))
    gw = max(1, int(grad_size[1]))

    gx_list: list[np.ndarray] = []
    gy_list: list[np.ndarray] = []
    for frame in interior_frames_bgr:
        if frame is None or frame.size == 0:
            continue
        gray_f = _to_gray_float32(frame)
        resized = _resize_gray(gray_f, gh, gw)
        gx_list.append(cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3))
        gy_list.append(cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3))

    if not gx_list:
        return None

    u_rect = _union_bbox(boxes)
    ix1, iy1, ix2, iy2 = _norm_rect_to_grid(u_rect, gh, gw, pad=1)
    gx_sub = [g[iy1:iy2, ix1:ix2] for g in gx_list]
    gy_sub = [g[iy1:iy2, ix1:ix2] for g in gy_list]

    if len(gx_sub) == 1:
        med_gx_sub = gx_sub[0].astype(np.float32)
        med_gy_sub = gy_sub[0].astype(np.float32)
    elif len(gx_sub) == 2:
        med_gx_sub = (0.5 * (gx_sub[0] + gx_sub[1])).astype(np.float32)
        med_gy_sub = (0.5 * (gy_sub[0] + gy_sub[1])).astype(np.float32)
    else:
        med_gx_sub = np.median(np.stack(gx_sub, axis=0), axis=0).astype(np.float32)
        med_gy_sub = np.median(np.stack(gy_sub, axis=0), axis=0).astype(np.float32)

    mag_sub = np.hypot(med_gx_sub, med_gy_sub)
    if mag_sub.size == 0:
        return None

    thr = max(_MIN_TEMPLATE_STROKE_MAG, float(np.percentile(mag_sub, 85)))
    sub_mask = mag_sub >= thr
    if not np.any(sub_mask):
        return None

    stroke_mask = np.zeros((gh, gw), dtype=bool)
    stroke_mask[iy1:iy2, ix1:ix2] = sub_mask
    ref_gx = np.zeros((gh, gw), dtype=np.float32)
    ref_gy = np.zeros((gh, gw), dtype=np.float32)
    ref_gx[iy1:iy2, ix1:ix2] = np.where(sub_mask, med_gx_sub, 0.0).astype(np.float32)
    ref_gy[iy1:iy2, ix1:ix2] = np.where(sub_mask, med_gy_sub, 0.0).astype(np.float32)
    ref_norm = float(
        np.sqrt(np.sum(ref_gx[stroke_mask] ** 2 + ref_gy[stroke_mask] ** 2))
    )
    if ref_norm <= 1e-6:
        return None

    return ref_gx, ref_gy, stroke_mask, ref_norm


def compute_window_gradients(
    window_frames: list[tuple[float, np.ndarray]],
    grad_size: tuple[int, int] = _DEFAULT_TEMPLATE_SIZE,
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Compute float32 Sobel (gx, gy) maps at ``grad_size`` once per frame in a window."""
    gh = max(1, int(grad_size[0]))
    gw = max(1, int(grad_size[1]))
    grads: list[tuple[np.ndarray, np.ndarray] | None] = []
    for _, frame_bgr in window_frames:
        if frame_bgr is None or frame_bgr.size == 0:
            grads.append(None)
            continue
        gray_f = _to_gray_float32(frame_bgr)
        resized = _resize_gray(gray_f, gh, gw)
        gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
        grads.append((gx, gy))
    return grads


def score_gradients_against_template(
    window_grads: list[tuple[np.ndarray, np.ndarray] | None],
    template: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None,
) -> np.ndarray:
    """Compute directional gradient cosine similarity curve s(i) from precomputed window gradients."""
    n = len(window_grads)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    if template is None:
        return np.zeros((n,), dtype=np.float32)

    ref_gx, ref_gy, stroke_mask, ref_norm = template
    if ref_norm <= 1e-6 or not np.any(stroke_mask):
        return np.zeros((n,), dtype=np.float32)

    gh, gw = ref_gx.shape[:2]
    rx = ref_gx[stroke_mask]
    ry = ref_gy[stroke_mask]
    norm_floor = _TEMPLATE_NORM_FLOOR_RATIO * float(ref_norm)

    scores = np.zeros((n,), dtype=np.float32)
    for idx, pair in enumerate(window_grads):
        if pair is None:
            continue
        gx, gy = pair
        if gx.shape[:2] != (gh, gw) or gy.shape[:2] != (gh, gw):
            continue
        fx = gx[stroke_mask]
        fy = gy[stroke_mask]
        cur_norm = float(np.sqrt(np.sum(fx * fx + fy * fy)))
        denom = float(ref_norm) * max(cur_norm, norm_floor)
        if denom > 1e-6:
            dot = float(np.sum(rx * fx + ry * fy))
            scores[idx] = max(-1.0, min(1.0, dot / denom))

    return scores


def score_window_against_template(
    window_frames: list[tuple[float, np.ndarray]],
    template: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None,
) -> np.ndarray:
    """Compute directional gradient cosine similarity curve s(i) for frames in a window."""
    if not window_frames:
        return np.zeros((0,), dtype=np.float32)
    if template is None:
        return np.zeros((len(window_frames),), dtype=np.float32)

    ref_gx, _ref_gy, stroke_mask, ref_norm = template
    if ref_norm <= 1e-6 or not np.any(stroke_mask):
        return np.zeros((len(window_frames),), dtype=np.float32)

    grads = compute_window_gradients(window_frames, grad_size=ref_gx.shape[:2])
    return score_gradients_against_template(grads, template)


def refine_boundary_changepoint(
    timestamps: list[float],
    scores_left: np.ndarray | None,
    scores_right: np.ndarray | None,
    mode: str,
    thresh: float = 0.52,
) -> tuple[float, float]:
    """Find 1D global optimal changepoint k* via vectorized prefix sums.

    Returns ``(boundary_ts, margin)`` where low ``margin`` (< 0.15) signals an
    ambiguous visual transition suitable for GPU Rec verification.
    """
    n = len(timestamps)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(timestamps[0]), 0.0

    tau = float(thresh)
    if mode == "appear":
        if scores_right is None or len(scores_right) != n:
            return float(timestamps[0]), 0.0
        s_r = np.asarray(scores_right, dtype=np.float64)
        right_pref = s_r - tau
    elif mode == "disappear":
        if scores_left is None or len(scores_left) != n:
            return float(timestamps[-1]), 0.0
        s_l = np.asarray(scores_left, dtype=np.float64)
        right_pref = tau - s_l
    elif mode == "switch":
        if (
            scores_left is None
            or scores_right is None
            or len(scores_left) != n
            or len(scores_right) != n
        ):
            return float(timestamps[n // 2]), 0.0
        s_l = np.asarray(scores_left, dtype=np.float64)
        s_r = np.asarray(scores_right, dtype=np.float64)
        right_pref = 0.5 * (s_r - s_l)
    else:
        raise ValueError(f"Unsupported changepoint mode: {mode!r}")

    # J(k) = sum_{i < k}(-right_pref[i]) + sum_{i >= k}(right_pref[i])
    #      = sum(right_pref) - 2 * prefix_sum[k]
    pref = np.empty(n + 1, dtype=np.float64)
    pref[0] = 0.0
    np.cumsum(right_pref, out=pref[1:])
    k_star = int(np.argmin(pref))

    if k_star == 0:
        boundary_ts = float(timestamps[0])
        if mode == "appear":
            margin = max(0.0, float(np.mean(s_r)) - tau)
        else:
            margin = 0.0
        return boundary_ts, margin

    if k_star >= n:
        boundary_ts = float(timestamps[-1])
        if mode == "disappear":
            margin = max(0.0, float(np.mean(s_l)) - tau)
        else:
            margin = 0.0
        return boundary_ts, margin

    boundary_ts = float(timestamps[k_star])
    if mode == "appear":
        margin = abs(float(np.mean(s_r[:k_star])) - float(np.mean(s_r[k_star:])))
    elif mode == "disappear":
        margin = abs(float(np.mean(s_l[:k_star])) - float(np.mean(s_l[k_star:])))
    else:
        raw_diff = s_l - s_r
        margin = 0.5 * abs(
            float(np.mean(raw_diff[:k_star])) - float(np.mean(raw_diff[k_star:]))
        )
    return boundary_ts, float(margin)


def _compute_scroll_edge_map(image_bgr: np.ndarray, max_h: int = 80) -> np.ndarray | None:
    """Compute resized Sobel edge magnitude map for Stage 2 vertical-scroll checks."""
    if image_bgr is None or image_bgr.size == 0:
        return None
    h, w = image_bgr.shape[:2]
    if h < 16 or w < 8:
        return None
    gray_f = _to_gray_float32(image_bgr)
    if h > max_h:
        nw = max(8, int(round(w * max_h / float(h))))
        gray_f = cv2.resize(gray_f, (nw, max_h), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _patch_ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Compute zero-mean normalized cross-correlation between two equally sized patches."""
    am = a - float(a.mean())
    bm = b - float(b.mean())
    denom = float(np.sqrt(np.sum(am * am) * np.sum(bm * bm)))
    if denom <= 1e-3:
        return 0.0
    return float(np.sum(am * bm) / denom)


def _best_vertical_shift_ncc(
    ea: np.ndarray,
    eb: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    max_dy: int,
    max_dx: int,
    min_ov: int,
) -> tuple[int, int, float, float]:
    """Find ``(best_dy, best_dx, best_ncc, zero_ncc)`` over vertical/near-vertical shifts."""
    h, w = ea.shape[:2]
    zero_ncc = _patch_ncc(ea[y1:y2, x1:x2], eb[y1:y2, x1:x2])
    best_ncc = zero_ncc
    best_dy = 0
    best_dx = 0

    for dy in range(-max_dy, max_dy + 1):
        ya1 = max(y1, -dy)
        ya2 = min(y2, h - dy)
        if ya2 - ya1 < min_ov:
            continue
        yb1 = ya1 + dy
        yb2 = ya2 + dy
        for dx in range(-max_dx, max_dx + 1):
            xa1 = max(x1, -dx)
            xa2 = min(x2, w - dx)
            if xa2 - xa1 < 4:
                continue
            val = _patch_ncc(ea[ya1:ya2, xa1:xa2], eb[yb1:yb2, xa1 + dx : xa2 + dx])
            if val > best_ncc:
                best_ncc = val
                best_dy = dy
                best_dx = dx

    return best_dy, best_dx, best_ncc, zero_ncc


def is_vertically_scrolling_event(
    probe_frames: list[tuple[float, np.ndarray]],
    anchor_t: float,
    box_norm: tuple[float, float, float, float],
) -> bool:
    """Return True when dense frames around ``anchor_t`` show purely vertical text scrolling."""
    if len(probe_frames) < 4:
        return False

    frames = sorted(
        (
            (float(ts), img)
            for ts, img in probe_frames
            if img is not None and img.size > 0
        ),
        key=lambda pair: pair[0],
    )
    if len(frames) < 4:
        return False

    idx0 = min(range(len(frames)), key=lambda i: abs(frames[i][0] - anchor_t))
    t0, img0 = frames[idx0]
    if abs(t0 - anchor_t) > 0.06:
        return False

    neighbors = [
        k
        for k in range(max(0, idx0 - 3), min(len(frames), idx0 + 4))
        if k != idx0 and 0.02 <= abs(frames[k][0] - t0) <= 0.18
    ]
    if len(neighbors) < 2:
        return False

    e0 = _compute_scroll_edge_map(img0, max_h=80)
    if e0 is None:
        return False
    h, w = e0.shape[:2]

    bx1 = max(0.0, float(box_norm[0]) - 0.008)
    by1 = max(0.0, float(box_norm[1]) - 0.06)
    bx2 = min(1.0, float(box_norm[2]) + 0.008)
    by2 = min(1.0, float(box_norm[3]) + 0.06)
    x1 = max(0, min(w - 1, int(math.floor(bx1 * w))))
    y1 = max(0, min(h - 1, int(math.floor(by1 * h))))
    x2 = max(x1 + 1, min(w, int(math.ceil(bx2 * w))))
    y2 = max(y1 + 1, min(h, int(math.ceil(by2 * h))))

    min_w = min(w, 16)
    if x2 - x1 < min_w:
        cx = 0.5 * (x1 + x2)
        x1 = max(0, int(math.floor(cx - 0.5 * min_w)))
        x2 = min(w, x1 + min_w)
        x1 = max(0, x2 - min_w)
    min_h = min(h, 10)
    if y2 - y1 < min_h:
        cy = 0.5 * (y1 + y2)
        y1 = max(0, int(math.floor(cy - 0.5 * min_h)))
        y2 = min(h, y1 + min_h)
        y1 = max(0, y2 - min_h)

    min_ov = max(6, int(round(0.40 * (y2 - y1))))
    edge_cache: dict[int, np.ndarray | None] = {}

    def _get_edge(k: int) -> np.ndarray | None:
        if k not in edge_cache:
            edge_cache[k] = _compute_scroll_edge_map(frames[k][1], max_h=80)
        return edge_cache[k]

    # Fast stationary early-exit: check slightly separated neighbors for strong unshifted alignment.
    for k in neighbors:
        if abs(frames[k][0] - t0) < 0.065:
            continue
        ek = _get_edge(k)
        if ek is None or ek.shape != e0.shape:
            continue
        z_ncc = _patch_ncc(e0[y1:y2, x1:x2], ek[y1:y2, x1:x2])
        if z_ncc >= 0.72:
            beaten = False
            for dy_probe in (-5, -3, 3, 5):
                ya1 = max(y1, -dy_probe)
                ya2 = min(y2, h - dy_probe)
                if ya2 - ya1 < min_ov:
                    continue
                val = _patch_ncc(
                    e0[ya1:ya2, x1:x2],
                    ek[ya1 + dy_probe : ya2 + dy_probe, x1:x2],
                )
                if val > z_ncc + 0.05:
                    beaten = True
                    break
            if not beaten:
                return False

    max_dy = max(4, int(round(0.50 * h)))
    max_dx = 2 if w >= 64 else 1
    votes: list[float] = []
    for k in neighbors:
        ek = _get_edge(k)
        if ek is None or ek.shape != e0.shape:
            continue
        best_dy, best_dx, best_ncc, zero_ncc = _best_vertical_shift_ncc(
            e0, ek, x1, y1, x2, y2, max_dy, max_dx, min_ov
        )
        dt = frames[k][0] - t0
        dy_norm = best_dy / float(h)
        vy = dy_norm / dt
        if abs(dy_norm) <= 0.018 and zero_ncc >= 0.55 and (best_ncc - zero_ncc) <= 0.10:
            return False
        if (
            abs(dy_norm) >= 0.035
            and abs(best_dy) >= max(3, 2 * abs(best_dx))
            and abs(vy) >= 0.55
            and best_ncc >= 0.50
            and (best_ncc - zero_ncc) >= 0.18
            and zero_ncc <= 0.55
        ):
            votes.append(vy)

    neg_v = [v for v in votes if v < 0.0]
    pos_v = [v for v in votes if v > 0.0]
    dom = neg_v if len(neg_v) >= len(pos_v) else pos_v
    if len(dom) < 2:
        return False

    med_vy = float(np.median(dom))
    inliers = [v for v in dom if abs(v - med_vy) <= max(0.35, 0.45 * abs(med_vy))]
    return len(inliers) >= 2
