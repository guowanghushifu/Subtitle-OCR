"""Multi-frame consensus cropping, temporal background suppression, and CTC fusion."""

from __future__ import annotations

import difflib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

from .coreml_static import REC_IMG_HEIGHT, _is_cjk_or_kana, decode_ctc_with_spaces
from .line_layout import group_items_into_lines
from .text_merger import normalize_for_compare


class DetBoxLike(Protocol):
    """Structural protocol matching ``DetBox`` / ``BoxFeature`` geometry fields."""

    box: np.ndarray
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    bh: float
    bw: float


class RecProbOutputLike(Protocol):
    """Structural protocol matching ``RecProbOutput`` fields."""

    probs: np.ndarray
    valid_steps: int
    resized_w: int
    bucket_w: int


_MAX_HORIZ_CLUSTER_GAP_NORM = 0.08
_MAX_TRACK_ASSOCIATE_GAP_NORM = 0.06
_PAD_X = 4
_PAD_Y = 2
_MIN_BOX_PX = 4
_STATIC_SPREAD_P90_THRESH = 12.0
_CLEAN_WEIGHTS: tuple[float, ...] = (0.30, 0.25, 0.18, 0.15, 0.12)
_STATIC_WEIGHTS: tuple[float, ...] = (0.40, 0.25, 0.20, 0.15)
_CLEAN_LENGTH_GUARD_RATIO = 0.75
_CLEAN_FALLBACK_MIN_CONF = 0.85
_NARROW_PUNCT_CHARS: frozenset[str] = frozenset({"'", "’", "‘", ",", ".", ":", ";", "!", "-"})


@dataclass(slots=True)
class ConsensusLineBox:
    """Stable event-wide pixel crop box for one visual subtitle line."""

    band_idx: int
    line_order: int
    x1: int
    y1: int
    x2: int
    y2: int
    polarity: str = "light"


@dataclass(slots=True)
class AlignedLineViews:
    """Pixel-aligned crop views and fusion weights for one subtitle line."""

    line_box: ConsensusLineBox
    views: list[np.ndarray]
    weights: list[float]
    has_cleaned_view: bool
    raw_view_offset: int = 0
    raw_view_frame_indices: tuple[int, ...] = ()


@dataclass(slots=True)
class _FrameCluster:
    frame_idx: int
    nx1: float
    ny1: float
    nx2: float
    ny2: float
    px1: float
    py1: float
    px2: float
    py2: float


@dataclass(slots=True)
class _ClusterTrack:
    members: list[_FrameCluster]
    med_nx1: float
    med_ny1: float
    med_nx2: float
    med_ny2: float

    def add(self, cluster: _FrameCluster) -> None:
        self.members.append(cluster)
        n = len(self.members)
        # Recompute association medians densely early, then at powers of two -> O(N) total
        if n <= 16 or (n & (n - 1)) == 0:
            self.med_nx1 = float(np.median([m.nx1 for m in self.members]))
            self.med_ny1 = float(np.median([m.ny1 for m in self.members]))
            self.med_nx2 = float(np.median([m.nx2 for m in self.members]))
            self.med_ny2 = float(np.median([m.ny2 for m in self.members]))


def _extract_pixel_bbox(
    det_box: Any, roi_width: int, roi_height: int
) -> tuple[float, float, float, float]:
    raw_box = getattr(det_box, "box", None)
    if raw_box is not None:
        pts = np.asarray(raw_box, dtype=np.float32)
        if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
            px1 = float(np.min(pts[:, 0]))
            py1 = float(np.min(pts[:, 1]))
            px2 = float(np.max(pts[:, 0]))
            py2 = float(np.max(pts[:, 1]))
            if px2 > px1 and py2 > py1:
                return px1, py1, px2, py2
    return (
        float(det_box.x1) * roi_width,
        float(det_box.y1) * roi_height,
        float(det_box.x2) * roi_width,
        float(det_box.y2) * roi_height,
    )


def _cluster_frame_band_boxes(
    frame_idx: int,
    boxes: list[Any],
    roi_width: int,
    roi_height: int,
) -> list[_FrameCluster]:
    items: list[tuple[float, float, float, float, Any]] = []
    for b in boxes:
        px1, py1, px2, py2 = _extract_pixel_bbox(b, roi_width, roi_height)
        items.append((px1, py1, px2, py2, b))

    lines = group_items_into_lines(items)
    clusters: list[_FrameCluster] = []
    for line in lines:
        line_sorted = sorted(line, key=lambda it: (float(it[4].x1), it[0]))
        first_px1, first_py1, first_px2, first_py2, first_b = line_sorted[0]
        cur_nx1 = float(first_b.x1)
        cur_ny1 = float(first_b.y1)
        cur_nx2 = float(first_b.x2)
        cur_ny2 = float(first_b.y2)
        cur_px1, cur_py1, cur_px2, cur_py2 = first_px1, first_py1, first_px2, first_py2

        for px1, py1, px2, py2, b in line_sorted[1:]:
            bx1 = float(b.x1)
            by1 = float(b.y1)
            bx2 = float(b.x2)
            by2 = float(b.y2)
            if (bx1 - cur_nx2) <= _MAX_HORIZ_CLUSTER_GAP_NORM:
                cur_nx1 = min(cur_nx1, bx1)
                cur_ny1 = min(cur_ny1, by1)
                cur_nx2 = max(cur_nx2, bx2)
                cur_ny2 = max(cur_ny2, by2)
                cur_px1 = min(cur_px1, px1)
                cur_py1 = min(cur_py1, py1)
                cur_px2 = max(cur_px2, px2)
                cur_py2 = max(cur_py2, py2)
            else:
                clusters.append(
                    _FrameCluster(
                        frame_idx=frame_idx,
                        nx1=cur_nx1,
                        ny1=cur_ny1,
                        nx2=cur_nx2,
                        ny2=cur_ny2,
                        px1=cur_px1,
                        py1=cur_py1,
                        px2=cur_px2,
                        py2=cur_py2,
                    )
                )
                cur_nx1, cur_ny1, cur_nx2, cur_ny2 = bx1, by1, bx2, by2
                cur_px1, cur_py1, cur_px2, cur_py2 = px1, py1, px2, py2

        clusters.append(
            _FrameCluster(
                frame_idx=frame_idx,
                nx1=cur_nx1,
                ny1=cur_ny1,
                nx2=cur_nx2,
                ny2=cur_ny2,
                px1=cur_px1,
                py1=cur_py1,
                px2=cur_px2,
                py2=cur_py2,
            )
        )
    return clusters


def _associate_band_tracks(frame_clusters_list: list[list[_FrameCluster]]) -> list[_ClusterTrack]:
    tracks: list[_ClusterTrack] = []
    for frame_clusters in frame_clusters_list:
        if not frame_clusters:
            continue
        if not tracks:
            for c in frame_clusters:
                tracks.append(
                    _ClusterTrack(
                        members=[c],
                        med_nx1=c.nx1,
                        med_ny1=c.ny1,
                        med_nx2=c.nx2,
                        med_ny2=c.ny2,
                    )
                )
            continue

        candidates: list[tuple[tuple[float, float, float], int, int]] = []
        for ci, c in enumerate(frame_clusters):
            c_cy = 0.5 * (c.ny1 + c.ny2)
            c_h = max(1e-4, c.ny2 - c.ny1)
            for ti, t in enumerate(tracks):
                t_cy = 0.5 * (t.med_ny1 + t.med_ny2)
                t_h = max(1e-4, t.med_ny2 - t.med_ny1)
                v_ov = min(c.ny2, t.med_ny2) - max(c.ny1, t.med_ny1)
                min_h = min(c_h, t_h)
                if v_ov < 0.3 * min_h and abs(c_cy - t_cy) > max(0.05, 0.5 * min_h):
                    continue

                h_ov = max(0.0, min(c.nx2, t.med_nx2) - max(c.nx1, t.med_nx1))
                h_gap = max(0.0, max(c.nx1, t.med_nx1) - min(c.nx2, t.med_nx2))
                if h_ov <= 0.0 and h_gap > _MAX_TRACK_ASSOCIATE_GAP_NORM:
                    continue

                h_union = max(1e-4, max(c.nx2, t.med_nx2) - min(c.nx1, t.med_nx1))
                min_w = max(1e-4, min(c.nx2 - c.nx1, t.med_nx2 - t.med_nx1))
                score = (h_ov / h_union, h_ov / min_w, -h_gap)
                candidates.append((score, ci, ti))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_c: set[int] = set()
        matched_t: set[int] = set()
        for _, ci, ti in candidates:
            if ci in matched_c or ti in matched_t:
                continue
            tracks[ti].add(frame_clusters[ci])
            matched_c.add(ci)
            matched_t.add(ti)

        for ci, c in enumerate(frame_clusters):
            if ci not in matched_c:
                tracks.append(
                    _ClusterTrack(
                        members=[c],
                        med_nx1=c.nx1,
                        med_ny1=c.ny1,
                        med_nx2=c.nx2,
                        med_ny2=c.ny2,
                    )
                )

    if len(tracks) <= 1:
        return tracks

    # Drop minority occlusion split fragments subsumed by a dominant overlapping track
    ordered = sorted(
        tracks,
        key=lambda t: (len(t.members), t.med_nx2 - t.med_nx1),
        reverse=True,
    )
    kept: list[_ClusterTrack] = []
    for t in ordered:
        t_w = max(1e-4, t.med_nx2 - t.med_nx1)
        t_h = max(1e-4, t.med_ny2 - t.med_ny1)
        subsumed = False
        for big in kept:
            if len(big.members) < 2 or len(big.members) < 2 * len(t.members):
                continue
            v_ov = min(big.med_ny2, t.med_ny2) - max(big.med_ny1, t.med_ny1)
            big_h = max(1e-4, big.med_ny2 - big.med_ny1)
            if v_ov < 0.3 * min(t_h, big_h):
                continue
            h_ov = max(0.0, min(big.med_nx2, t.med_nx2) - max(big.med_nx1, t.med_nx1))
            if (h_ov / t_w) >= 0.70:
                subsumed = True
                break
        if not subsumed:
            kept.append(t)
    return kept


def _pad_and_clamp_box(
    med_x1: float,
    med_y1: float,
    med_x2: float,
    med_y2: float,
    roi_width: int,
    roi_height: int,
) -> tuple[int, int, int, int]:
    x1 = max(0, min(roi_width, int(math.floor(med_x1)) - _PAD_X))
    y1 = max(0, min(roi_height, int(math.floor(med_y1)) - _PAD_Y))
    x2 = max(0, min(roi_width, int(math.ceil(med_x2)) + _PAD_X))
    y2 = max(0, min(roi_height, int(math.ceil(med_y2)) + _PAD_Y))

    min_w = min(_MIN_BOX_PX, roi_width)
    min_h = min(_MIN_BOX_PX, roi_height)
    if (x2 - x1) < min_w:
        if x1 + min_w <= roi_width:
            x2 = x1 + min_w
        else:
            x2 = roi_width
            x1 = max(0, roi_width - min_w)
    if (y2 - y1) < min_h:
        if y1 + min_h <= roi_height:
            y2 = y1 + min_h
        else:
            y2 = roi_height
            y1 = max(0, roi_height - min_h)
    return x1, y1, x2, y2


@dataclass(slots=True)
class _ConsensusTrackCandidate:
    band_idx: int
    polarity: str
    members: list[_FrameCluster]
    x1: float
    y1: float
    x2: float
    y2: float


def _merge_and_dedup_consensus_tracks(
    candidates: list[_ConsensusTrackCandidate],
) -> list[_ConsensusTrackCandidate]:
    """Deduplicate overlapping same-row tracks across/within bands, merging disjoint cross-band splits."""
    if len(candidates) <= 1:
        return list(candidates)

    ordered = sorted(
        candidates,
        key=lambda c: (-len(c.members), -(c.x2 - c.x1), c.band_idx),
    )
    kept: list[_ConsensusTrackCandidate] = []
    for cand in ordered:
        cw = max(1e-4, cand.x2 - cand.x1)
        ch = max(1e-4, cand.y2 - cand.y1)
        matched = False
        for k in kept:
            kw = max(1e-4, k.x2 - k.x1)
            kh = max(1e-4, k.y2 - k.y1)
            v_ov = min(cand.y2, k.y2) - max(cand.y1, k.y1)
            if v_ov < 0.5 * min(ch, kh):
                continue

            h_ov = max(0.0, min(cand.x2, k.x2) - max(cand.x1, k.x1))
            inter = h_ov * max(0.0, v_ov)
            iou = inter / max(1e-4, cw * ch + kw * kh - inter)
            if iou >= 0.45 or (h_ov / min(cw, kw)) >= 0.50:
                if cand.band_idx != k.band_idx and (h_ov / max(cw, kw)) >= 0.70:
                    cand_fids = {m.frame_idx for m in cand.members}
                    kept_fids = {m.frame_idx for m in k.members}
                    if len(cand_fids & kept_fids) * 2 < len(cand_fids):
                        k.members.extend(cand.members)
                        k.x1 = float(np.median([m.px1 for m in k.members]))
                        k.y1 = float(np.median([m.py1 for m in k.members]))
                        k.x2 = float(np.median([m.px2 for m in k.members]))
                        k.y2 = float(np.median([m.py2 for m in k.members]))
                matched = True
                break
        if not matched:
            kept.append(cand)
    return kept


def compute_consensus_line_boxes(
    band_boxes_per_frame: list[dict[int, list[Any]]],
    roi_width: int,
    roi_height: int,
    band_polarities: dict[int, str] | None = None,
) -> list[ConsensusLineBox]:
    """Compute stable median pixel crop rectangles per line across event frames."""
    if not band_boxes_per_frame or roi_width <= 0 or roi_height <= 0:
        return []

    band_indices = sorted(
        {
            band_idx
            for frame_map in band_boxes_per_frame
            for band_idx, boxes in frame_map.items()
            if boxes
        }
    )
    if not band_indices:
        return []

    candidates: list[_ConsensusTrackCandidate] = []
    for band_idx in band_indices:
        frame_clusters_list: list[list[_FrameCluster]] = []
        for frame_idx, frame_map in enumerate(band_boxes_per_frame):
            boxes = frame_map.get(band_idx)
            if not boxes:
                continue
            clusters = _cluster_frame_band_boxes(frame_idx, boxes, roi_width, roi_height)
            if clusters:
                frame_clusters_list.append(clusters)
        if not frame_clusters_list:
            continue

        tracks = _associate_band_tracks(frame_clusters_list)
        polarity = (
            band_polarities.get(band_idx, "light")
            if band_polarities is not None
            else "light"
        )
        for track in tracks:
            candidates.append(
                _ConsensusTrackCandidate(
                    band_idx=band_idx,
                    polarity=polarity,
                    members=list(track.members),
                    x1=float(np.median([m.px1 for m in track.members])),
                    y1=float(np.median([m.py1 for m in track.members])),
                    x2=float(np.median([m.px2 for m in track.members])),
                    y2=float(np.median([m.py2 for m in track.members])),
                )
            )

    if not candidates:
        return []

    deduped_tracks = _merge_and_dedup_consensus_tracks(candidates)
    raw_boxes: list[ConsensusLineBox] = []
    for cand in deduped_tracks:
        x1, y1, x2, y2 = _pad_and_clamp_box(
            cand.x1, cand.y1, cand.x2, cand.y2, roi_width, roi_height
        )
        raw_boxes.append(
            ConsensusLineBox(
                band_idx=cand.band_idx,
                line_order=0,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                polarity=cand.polarity,
            )
        )

    if not raw_boxes:
        return []

    # Sort top-to-bottom across lines and left-to-right within the same visual row
    grouped = group_items_into_lines(
        [(float(b.x1), float(b.y1), float(b.x2), float(b.y2), b) for b in raw_boxes]
    )
    ordered: list[ConsensusLineBox] = []
    order_idx = 0
    for line in grouped:
        line.sort(key=lambda it: (it[0], 0.5 * (it[1] + it[3])))
        for _, _, _, _, box in line:
            ordered.append(
                ConsensusLineBox(
                    band_idx=box.band_idx,
                    line_order=order_idx,
                    x1=box.x1,
                    y1=box.y1,
                    x2=box.x2,
                    y2=box.y2,
                    polarity=box.polarity,
                )
            )
            order_idx += 1
    return ordered


def _score_crop_quality(crop_bgr: np.ndarray) -> float:
    """Rank crop by canonical h=32 Sobel sharpness plus tonal contrast."""
    if crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    p05, p95 = (float(val) for val in np.percentile(gray, [5, 95]))
    contrast = max(0.0, p95 - p05)

    ch, cw = gray.shape[:2]
    rw = max(4, min(1024, int(round(32.0 * cw / max(1, ch)))))
    g_std = cv2.resize(gray, (rw, 32), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g_std, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_std, cv2.CV_32F, 0, 1, ksize=3)
    grad95 = float(np.percentile(np.hypot(gx, gy), 95))
    return grad95 + contrast


def _normalize_weights(raw_weights: list[float]) -> list[float]:
    if not raw_weights:
        return []
    clipped = [max(0.0, float(w)) for w in raw_weights]
    total = sum(clipped)
    if total <= 0.0:
        uniform = 1.0 / float(len(raw_weights))
        return [uniform for _ in raw_weights]
    return [w / total for w in clipped]


def _subsample_frames(
    frames_bgr: list[np.ndarray], max_frames: int = 11
) -> list[np.ndarray]:
    """Uniformly subsample up to ``max_frames`` valid BGR frames."""
    valid = [f for f in frames_bgr if f is not None and f.size > 0]
    if not valid:
        return []
    cap = max(1, int(max_frames))
    n_avail = len(valid)
    if n_avail <= cap:
        return valid
    if cap == 1:
        return [valid[n_avail // 2]]
    indices = np.round(np.linspace(0, n_avail - 1, cap)).astype(int)
    return [valid[int(i)] for i in indices]


def _extract_aligned_crops(
    sampled_frames: list[np.ndarray],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> list[np.ndarray]:
    """Extract shape-aligned BGR crops across ``sampled_frames``."""
    crops: list[np.ndarray] = []
    target_hw: tuple[int, int] | None = None
    for frame in sampled_frames:
        fh, fw = frame.shape[:2]
        cy1 = max(0, min(fh - 1, int(y1)))
        cy2 = max(cy1 + 1, min(fh, int(y2)))
        cx1 = max(0, min(fw - 1, int(x1)))
        cx2 = max(cx1 + 1, min(fw, int(x2)))
        # Must copy=True: full-width slice is C-contiguous and would pin the whole ROI frame.
        crop = np.array(frame[cy1:cy2, cx1:cx2], dtype=np.uint8, copy=True)
        if target_hw is None:
            target_hw = (crop.shape[0], crop.shape[1])
        elif (crop.shape[0], crop.shape[1]) != target_hw:
            crop = cv2.resize(crop, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        crops.append(crop)
    return crops


def _compute_temporal_median_and_spread(
    crops: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute per-pixel temporal median BGR image and max-channel (p80 - p20) spread."""
    k = len(crops)
    if k == 1:
        return crops[0], None
    if k == 2:
        med = ((crops[0].astype(np.uint16) + crops[1].astype(np.uint16)) >> 1).astype(np.uint8)
        spread = np.max(
            np.abs(crops[0].astype(np.float32) - crops[1].astype(np.float32)), axis=-1
        ).astype(np.float32, copy=False)
        return med, spread

    stack = np.stack(crops, axis=0)
    sorted_stack = np.sort(stack, axis=0)
    if (k % 2) == 1:
        med_crop = sorted_stack[k // 2].copy()
    else:
        med_crop = (
            (sorted_stack[k // 2 - 1].astype(np.uint16) + sorted_stack[k // 2].astype(np.uint16))
            >> 1
        ).astype(np.uint8)

    def _sorted_linear_pct(q: float) -> np.ndarray:
        pos = (q / 100.0) * float(k - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return sorted_stack[lo].astype(np.float32)
        frac = np.float32(pos - lo)
        return (
            sorted_stack[lo].astype(np.float32) * (np.float32(1.0) - frac)
            + sorted_stack[hi].astype(np.float32) * frac
        )

    p80 = _sorted_linear_pct(80.0)
    p20 = _sorted_linear_pct(20.0)
    spread = np.max(p80 - p20, axis=-1).astype(np.float32, copy=False)
    return med_crop, spread


def _compute_row_horizontal_limits(
    line_boxes: list[ConsensusLineBox],
    idx: int,
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    frame_width: int,
) -> tuple[int, int]:
    """Compute hard left/right x limits halfway to any same-row sibling boxes."""
    row_min_x = 0
    row_max_x = frame_width
    lb_w = max(1, bx2 - bx1)
    lb_h = max(1, by2 - by1)
    for j, other in enumerate(line_boxes):
        if j == idx:
            continue
        ox1, oy1, ox2, oy2 = int(other.x1), int(other.y1), int(other.x2), int(other.y2)
        oh = max(1, oy2 - oy1)
        ow = max(1, ox2 - ox1)
        v_ov = min(by2, oy2) - max(by1, oy1)
        if v_ov < 0.5 * min(lb_h, oh):
            continue
        if ox2 <= bx1 + 0.2 * min(lb_w, ow):
            row_min_x = max(row_min_x, (ox2 + bx1) // 2)
        elif ox1 >= bx2 - 0.2 * min(lb_w, ow):
            row_max_x = min(row_max_x, (bx2 + ox1) // 2)
    return min(bx1, row_min_x), max(bx2, row_max_x)


def _scan_bounded_wing(
    wing_active: np.ndarray,
    wing_border_ratio: np.ndarray,
    max_expand_w: int,
    ext_expand_w: int,
    max_gap: int,
    strip_h: int,
    clipped_by_boundary: bool,
) -> int | None:
    """Scan outward for a bounded missing-glyph island followed by a quiet exterior sentinel."""
    if wing_active.size == 0:
        return None

    found: int | None = None
    gap = 0
    terminated = False
    for i in range(int(wing_active.shape[0])):
        if bool(wing_active[i]):
            found = i
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                terminated = True
                break

    if found is None:
        return None
    span_len = found + 1
    if span_len > ext_expand_w:
        return None

    outer = wing_active[found + 1 :]
    if span_len > max_expand_w:
        span_density = float(wing_active[:span_len].mean())
        border_bleed = (
            float(wing_border_ratio[:span_len].mean())
            if wing_border_ratio.size >= span_len
            else 1.0
        )
        if span_density < 0.65 or border_bleed > 0.05:
            return None
        if not clipped_by_boundary:
            if not terminated or outer.size == 0 or float(outer.mean()) > 0.04:
                return None
        else:
            min_ext_sentinel = max(6, int(round(0.25 * strip_h)))
            if int(outer.size) < min_ext_sentinel or float(outer.mean()) > 0.04:
                return None
        return found

    if not clipped_by_boundary:
        if not terminated or outer.size == 0 or float(outer.mean()) > 0.12:
            return None
        return found

    min_sentinel = max(6, int(round(0.25 * strip_h)))
    if int(outer.size) >= min_sentinel:
        if float(outer.mean()) > 0.12:
            return None
    elif (
        int(wing_active.shape[0]) >= max(8, int(round(0.60 * strip_h)))
        and float(wing_active.mean()) >= 0.55
    ):
        return None

    return found


def _expand_box_horizontal_edges(
    sampled_frames: list[np.ndarray],
    lb: ConsensusLineBox,
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    row_min_x: int,
    row_max_x: int,
) -> tuple[int, int]:
    """Probe outward on full-res frames to recover DBNet-clipped edge glyphs."""
    lb_h = max(1, by2 - by1)
    max_expand_w = max(4, int(round(1.15 * lb_h)))
    ext_expand_w = max(max_expand_w, int(round(1.85 * lb_h)))
    probe_w = max(ext_expand_w + 8, int(round(2.70 * lb_h)))
    sx1 = max(row_min_x, bx1 - probe_w)
    sx2 = min(row_max_x, bx2 + probe_w)
    if (sx2 - sx1) <= (bx2 - bx1):
        return bx1, bx2

    strip_crops = _extract_aligned_crops(sampled_frames, sx1, by1, sx2, by2)
    if not strip_crops:
        return bx1, bx2
    ref_strip, spread = _compute_temporal_median_and_spread(strip_crops)
    strip_h, strip_w = ref_strip.shape[:2]
    core_x1 = max(0, min(strip_w - 1, bx1 - sx1))
    core_x2 = max(core_x1 + 1, min(strip_w, bx2 - sx1))

    gray_f = cv2.cvtColor(ref_strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    core_gray = gray_f[:, core_x1:core_x2]
    p05, p50, p95 = (
        float(v) for v in np.percentile(core_gray, [5, 50, 95])
    )
    if (p95 - p05) < 30.0:
        return bx1, bx2

    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    core_mag95 = float(np.percentile(mag[:, core_x1:core_x2], 95))
    if core_mag95 < 40.0:
        return bx1, bx2

    if lb.polarity == "dark":
        fg_thresh = min(p50 - 0.55 * (p50 - p05), p05 + 45.0)
        fg_mask_core = core_gray <= fg_thresh
        if not np.any(fg_mask_core):
            fg_mask_core = core_gray <= p05
        luma_ok = gray_f <= min(p50 - 0.35 * (p50 - p05), p05 + 55.0)
    else:
        fg_thresh = max(p50 + 0.55 * (p95 - p50), p95 - 45.0)
        fg_mask_core = core_gray >= fg_thresh
        if not np.any(fg_mask_core):
            fg_mask_core = core_gray >= p95
        luma_ok = gray_f >= max(p50 + 0.35 * (p95 - p50), p95 - 55.0)
    if not np.any(fg_mask_core):
        return bx1, bx2
    fg_bgr = np.median(ref_strip[:, core_x1:core_x2][fg_mask_core].astype(np.float32), axis=0)

    color_dist = np.linalg.norm(
        ref_strip.astype(np.float32) - fg_bgr[None, None, :], axis=-1
    )
    fg_like = (color_dist <= 42.0) & luma_ok
    strong_edge = mag >= max(45.0, 0.32 * core_mag95)
    k_edge = min(11, max(3, int(round(0.08 * strip_h)) | 1))
    near_edge = (
        cv2.dilate(strong_edge.astype(np.uint8), np.ones((k_edge, k_edge), np.uint8)) > 0
    )
    glyph_mask = fg_like & near_edge

    if spread is not None and float(np.percentile(spread, 90)) >= _STATIC_SPREAD_P90_THRESH:
        stable = (spread <= 36.0).astype(np.uint8)
        stable = cv2.dilate(stable, np.ones((3, 3), np.uint8)) > 0
        glyph_mask &= stable

    y_lo = int(0.10 * strip_h)
    y_hi = max(y_lo + 1, int(0.90 * strip_h))
    col_ratio = glyph_mask[y_lo:y_hi, :].mean(axis=0)
    col_border_ratio = 0.5 * (
        glyph_mask[: max(1, y_lo), :].mean(axis=0) + glyph_mask[y_hi:, :].mean(axis=0)
    )
    full_col_fg = fg_like.mean(axis=0)
    is_pillar_col = (
        (full_col_fg >= 0.92)
        & (fg_like[: max(1, y_lo), :].mean(axis=0) >= 0.80)
        & (fg_like[y_hi:, :].mean(axis=0) >= 0.80)
    )
    col_active = (col_ratio >= 0.06) & (~is_pillar_col)

    max_gap = max(3, int(round(0.45 * strip_h)))
    left_off = _scan_bounded_wing(
        col_active[:core_x1][::-1],
        col_border_ratio[:core_x1][::-1],
        max_expand_w=max_expand_w,
        ext_expand_w=ext_expand_w,
        max_gap=max_gap,
        strip_h=strip_h,
        clipped_by_boundary=(sx1 == row_min_x and core_x1 < probe_w),
    )
    right_off = _scan_bounded_wing(
        col_active[core_x2:],
        col_border_ratio[core_x2:],
        max_expand_w=max_expand_w,
        ext_expand_w=ext_expand_w,
        max_gap=max_gap,
        strip_h=strip_h,
        clipped_by_boundary=(sx2 == row_max_x and (strip_w - core_x2) < probe_w),
    )

    margin_x = max(_PAD_X, int(round(0.14 * strip_h)))
    new_x1 = bx1
    new_x2 = bx2
    if left_off is not None:
        found_left = core_x1 - 1 - left_off
        new_x1 = min(bx1, max(row_min_x, sx1 + found_left - margin_x))
    if right_off is not None:
        found_right = core_x2 + right_off
        new_x2 = max(bx2, min(row_max_x, sx1 + found_right + 1 + margin_x))

    return new_x1, new_x2


def _refine_stacked_vertical_seams(
    sampled_frames: list[np.ndarray],
    boxes: list[ConsensusLineBox],
    fh: int,
    fw: int,
) -> list[ConsensusLineBox]:
    """Snap abutting/overlapping vertical seams between stacked lines to the lowest-gradient valley."""
    if len(boxes) < 2 or not sampled_frames:
        return boxes

    out = [
        ConsensusLineBox(
            band_idx=b.band_idx,
            line_order=b.line_order,
            x1=b.x1,
            y1=b.y1,
            x2=b.x2,
            y2=b.y2,
            polarity=b.polarity,
        )
        for b in boxes
    ]
    order = sorted(range(len(out)), key=lambda idx: (0.5 * (out[idx].y1 + out[idx].y2), out[idx].x1))
    for k in range(len(order) - 1):
        upper = out[order[k]]
        lower = out[order[k + 1]]
        upper_w = max(1, upper.x2 - upper.x1)
        lower_w = max(1, lower.x2 - lower.x1)
        upper_h = max(1, upper.y2 - upper.y1)
        lower_h = max(1, lower.y2 - lower.y1)
        h_ov = min(upper.x2, lower.x2) - max(upper.x1, lower.x1)
        if h_ov < 0.50 * min(upper_w, lower_w):
            continue

        min_h = min(upper_h, lower_h)
        avg_h = 0.5 * (upper_h + lower_h)
        v_gap = lower.y1 - upper.y2
        if not (-0.25 * min_h <= v_gap <= max(4, int(round(0.10 * min_h)))):
            continue

        seam_y = int(round(0.5 * (upper.y2 + lower.y1)))
        seam_half = int(round(0.36 * avg_h))
        wy1 = max(0, upper.y1 + int(round(0.65 * upper_h)), seam_y - seam_half)
        wy2 = min(fh - 1, lower.y2 - int(round(0.65 * lower_h)), seam_y + seam_half)
        if (wy2 - wy1) < 3:
            continue

        ox1 = max(0, max(upper.x1, lower.x1))
        ox2 = min(fw, min(upper.x2, lower.x2))
        if (ox2 - ox1) < 2:
            continue

        pad_wy1 = max(0, wy1 - 2)
        pad_wy2 = min(fh, wy2 + 3)
        patch_crops = _extract_aligned_crops(sampled_frames, ox1, pad_wy1, ox2, pad_wy2)
        if not patch_crops:
            continue
        med_patch, _ = _compute_temporal_median_and_spread(patch_crops)
        gray_f = cv2.cvtColor(med_patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        loc_y0 = wy1 - pad_wy1
        loc_y1 = wy2 - pad_wy1 + 1
        row_energy = mag[loc_y0:loc_y1, :].mean(axis=1)
        if row_energy.size == 0:
            continue

        min_e = float(np.min(row_energy))
        max_e = float(np.max(row_energy))
        if max_e <= 1e-3 or min_e > 0.50 * max_e:
            continue

        tol = min_e + 0.03 * (max_e - min_e)
        cand_ks = [idx for idx, val in enumerate(row_energy) if float(val) <= tol]
        if not cand_ks:
            continue
        best_k = min(cand_ks, key=lambda idx: abs((wy1 + idx) - seam_y))
        cand_set = set(cand_ks)
        lo_k = best_k
        while lo_k > 0 and (lo_k - 1) in cand_set:
            lo_k -= 1
        hi_k = best_k
        while hi_k + 1 < len(row_energy) and (hi_k + 1) in cand_set:
            hi_k += 1
        if (lo_k > 0 and hi_k + 1 < len(row_energy)) or (
            hi_k > lo_k and min_e <= 0.10 * max_e
        ):
            best_y = wy1 + (lo_k + hi_k) // 2
        else:
            best_y = wy1 + best_k

        if (upper.y1 + 2) < best_y < (lower.y2 - 2):
            # Only adjust boundary edges that actually clip or bleed across high-gradient strokes;
            # keep edges already sitting inside the flat inter-line valley untouched so Rec
            # aspect ratio / stride phase is not perturbed needlessly.
            valley_hi = min_e + 0.15 * (max_e - min_e)
            best_idx = best_y - wy1

            u_edge = upper.y2 - 1
            if u_edge > wy2:
                upper_needs_fix = True
            elif u_edge >= wy1:
                u_idx = u_edge - wy1
                lo_i, hi_i = (best_idx, u_idx) if best_idx <= u_idx else (u_idx, best_idx)
                upper_needs_fix = float(np.max(row_energy[lo_i : hi_i + 1])) > valley_hi
            else:
                upper_needs_fix = False

            l_edge = lower.y1
            if l_edge < wy1:
                lower_needs_fix = True
            elif l_edge <= wy2:
                l_idx = l_edge - wy1
                lo_i, hi_i = (l_idx, best_idx) if l_idx <= best_idx else (best_idx, l_idx)
                lower_needs_fix = float(np.max(row_energy[lo_i : hi_i + 1])) > valley_hi
            else:
                lower_needs_fix = False

            if upper_needs_fix:
                upper.y2 = min(fh, best_y + 2)
            if lower_needs_fix:
                lower.y1 = max(0, best_y - 2)

    return out


def refine_line_boxes_with_frames(
    frames_bgr: list[np.ndarray],
    line_boxes: list[ConsensusLineBox],
    max_frames: int = 11,
) -> list[ConsensusLineBox]:
    """Refine horizontal clip boundaries and stacked vertical seams on full-resolution frames."""
    if not frames_bgr or not line_boxes:
        return list(line_boxes)

    sampled = _subsample_frames(frames_bgr, max_frames=max_frames)
    if not sampled:
        return list(line_boxes)

    fh, fw = sampled[0].shape[:2]
    if fh <= 0 or fw <= 0:
        return list(line_boxes)

    refined: list[ConsensusLineBox] = []
    for idx, lb in enumerate(line_boxes):
        bx1 = max(0, min(fw - 1, int(lb.x1)))
        by1 = max(0, min(fh - 1, int(lb.y1)))
        bx2 = max(bx1 + 1, min(fw, int(lb.x2)))
        by2 = max(by1 + 1, min(fh, int(lb.y2)))
        row_min_x, row_max_x = _compute_row_horizontal_limits(
            line_boxes, idx, bx1, by1, bx2, by2, fw
        )
        new_x1, new_x2 = _expand_box_horizontal_edges(
            sampled, lb, bx1, by1, bx2, by2, row_min_x, row_max_x
        )
        refined.append(
            ConsensusLineBox(
                band_idx=lb.band_idx,
                line_order=lb.line_order,
                x1=new_x1,
                y1=by1,
                x2=new_x2,
                y2=by2,
                polarity=lb.polarity,
            )
        )

    return _refine_stacked_vertical_seams(sampled, refined, fh, fw)


def synthesize_aligned_line_views(
    interior_frames_bgr: list[np.ndarray],
    line_box: ConsensusLineBox,
    max_frames: int = 11,
) -> AlignedLineViews:
    """Synthesize pixel-aligned temporal views (clean + median + top frames) for one line."""
    sampled = _subsample_frames(interior_frames_bgr, max_frames=max_frames)
    if not sampled:
        return AlignedLineViews(
            line_box=line_box,
            views=[],
            weights=[],
            has_cleaned_view=False,
        )

    crops = _extract_aligned_crops(
        sampled, line_box.x1, line_box.y1, line_box.x2, line_box.y2
    )
    if not crops:
        return AlignedLineViews(
            line_box=line_box,
            views=[],
            weights=[],
            has_cleaned_view=False,
        )

    k = len(crops)
    if k == 1:
        return AlignedLineViews(
            line_box=line_box,
            views=[crops[0]],
            weights=[1.0],
            has_cleaned_view=False,
            raw_view_offset=0,
            raw_view_frame_indices=(0,),
        )
    if k == 2:
        return AlignedLineViews(
            line_box=line_box,
            views=[crops[0], crops[1]],
            weights=[0.5, 0.5],
            has_cleaned_view=False,
            raw_view_offset=0,
            raw_view_frame_indices=(0, 1),
        )

    med_crop, spread = _compute_temporal_median_and_spread(crops)
    assert spread is not None

    qualities = [_score_crop_quality(c) for c in crops]
    mid_idx = max(range(1, k - 1), key=lambda idx: qualities[idx])
    selected_indices = sorted(
        (0, mid_idx, k - 1),
        key=lambda idx: qualities[idx],
        reverse=True,
    )
    top_frames = [crops[idx] for idx in selected_indices]

    if float(np.percentile(spread, 90)) >= _STATIC_SPREAD_P90_THRESH:
        alpha = np.clip((36.0 - spread) / 22.0, 0.0, 1.0).astype(np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        alpha = cv2.dilate(alpha, kernel)
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

        bg_val = 228.0 if line_box.polarity == "dark" else 28.0
        bg_color = np.full((1, 1, 3), bg_val, dtype=np.float32)
        alpha_3 = alpha[..., None]
        clean_f = alpha_3 * med_crop.astype(np.float32) + (1.0 - alpha_3) * bg_color
        clean_crop = np.clip(np.rint(clean_f), 0, 255).astype(np.uint8)

        views = [clean_crop, med_crop, *top_frames]
        weights = _normalize_weights(list(_CLEAN_WEIGHTS[: len(views)]))
        return AlignedLineViews(
            line_box=line_box,
            views=views,
            weights=weights,
            has_cleaned_view=True,
            raw_view_offset=2,
            raw_view_frame_indices=tuple(selected_indices),
        )

    views = [med_crop, *top_frames]
    weights = _normalize_weights(list(_STATIC_WEIGHTS[: len(views)]))
    return AlignedLineViews(
        line_box=line_box,
        views=views,
        weights=weights,
        has_cleaned_view=False,
        raw_view_offset=1,
        raw_view_frame_indices=tuple(selected_indices),
    )


def _extract_probs_2d(prob_output: Any) -> np.ndarray:
    probs = np.asarray(prob_output.probs, dtype=np.float32)
    if probs.ndim == 3 and probs.shape[0] == 1:
        probs = probs[0]
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D (T, V) or (1, T, V) probs array, got shape {probs.shape}")
    return probs


def _extract_ctc_runs(arg: np.ndarray) -> list[tuple[int, int, int]]:
    """Extract maximal contiguous non-blank CTC runs ``(start, end, token_idx)`` (inclusive)."""
    n = int(len(arg))
    runs: list[tuple[int, int, int]] = []
    t = 0
    while t < n:
        tok = int(arg[t])
        if tok == 0:
            t += 1
            continue
        end = t
        while end + 1 < n and int(arg[end + 1]) == tok:
            end += 1
        runs.append((t, end, tok))
        t = end + 1
    return runs


def _collapse_ctc_tokens(arg: np.ndarray) -> list[int]:
    """Return CTC-collapsed non-blank token sequence for ``arg``."""
    return [tok for _, _, tok in _extract_ctc_runs(arg)]


def _align_ctc_probs_to_anchor(
    probs_list: list[np.ndarray],
    min_t: int,
    weights: list[float],
    space_idx: int = -1,
) -> list[np.ndarray]:
    """Align +/-1 timestep CTC run jitter in each view to a median-length anchor without altering CTC topology."""
    if len(probs_list) <= 1 or min_t < 3:
        return [p[:min_t] for p in probs_list]

    args_per_view = [p[:min_t].argmax(axis=-1) for p in probs_list]
    runs_per_view = [_extract_ctc_runs(arg) for arg in args_per_view]
    med_cnt = float(np.median([len(r) for r in runs_per_view]))
    ref_idx = min(
        range(len(probs_list)),
        key=lambda i: (
            abs(len(runs_per_view[i]) - med_cnt),
            0 if len(runs_per_view[i]) >= med_cnt else 1,
            -(float(weights[i]) if i < len(weights) else 0.0),
        ),
    )
    ref_runs = runs_per_view[ref_idx]
    ref_p = probs_list[ref_idx]

    aligned: list[np.ndarray] = []
    for i, p in enumerate(probs_list):
        if i == ref_idx:
            aligned.append(p[:min_t])
            continue

        cur_arg = args_per_view[i]
        cur_runs = runs_per_view[i]
        if not cur_runs or not ref_runs:
            aligned.append(p[:min_t])
            continue

        cur_p = p
        # Monotonic 1D DP: find max-score non-crossing +-1 shifts into ref_runs
        # State: (last_used_ref_idx, total_score, tuple_of_(ci, delta))
        states: list[tuple[int, float, tuple[tuple[int, int], ...]]] = [(-1, 0.0, ())]
        for ci, (cs, ce, ctok) in enumerate(cur_runs):
            overlapping_ris = [
                ri
                for ri, (rs, re, _) in enumerate(ref_runs)
                if max(cs, rs) <= min(ce, re)
            ]
            if overlapping_ris:
                r_lo = overlapping_ris[0]
                r_hi = overlapping_ris[-1]
                next_states = [
                    (max(last_ri, r_hi), sc, sh)
                    for last_ri, sc, sh in states
                    if last_ri < r_lo
                ]
                if not next_states:
                    best_fallback = max(states, key=lambda st: st[1])
                    next_states = [(max(best_fallback[0], r_hi), best_fallback[1], best_fallback[2])]
            else:
                adj_cands: list[tuple[int, int, int, int, int]] = []
                if ce + 1 < min_t and int(cur_arg[ce + 1]) == 0:
                    for ri, (rs, re, rtok) in enumerate(ref_runs):
                        if rs == ce + 1:
                            adj_cands.append((1, ri, rs, re, rtok))
                            break
                if cs - 1 >= 0 and int(cur_arg[cs - 1]) == 0:
                    for ri, (rs, re, rtok) in enumerate(ref_runs):
                        if re == cs - 1:
                            adj_cands.append((-1, ri, rs, re, rtok))
                            break

                valid_opts: list[tuple[int, int, float]] = []
                for delta, ri, rs, re, rtok in adj_cands:
                    if space_idx >= 0 and (ctok == space_idx) != (rtok == space_idx):
                        continue
                    if ctok == rtok:
                        tier = 1
                        prob_score = float(np.max(cur_p[cs : ce + 1, rtok]))
                    else:
                        cross_prob = max(
                            float(np.max(cur_p[cs : ce + 1, rtok])),
                            float(np.max(ref_p[rs : re + 1, ctok])),
                        )
                        if cross_prob < 0.02:
                            continue
                        tier = 0
                        prob_score = cross_prob
                    opt_score = 10.0 + float(tier) + prob_score
                    valid_opts.append((delta, ri, opt_score))

                next_states = list(states)  # option: leave cur run unshifted
                if valid_opts:
                    for last_ri, sc, sh in states:
                        for delta, ri, opt_score in valid_opts:
                            if ri > last_ri:
                                next_states.append((ri, sc + opt_score, (*sh, (ci, delta))))

            # Prune Pareto-dominated states (smaller last_ri with >= score dominates larger last_ri)
            next_states.sort(key=lambda st: (st[0], -st[1]))
            pruned: list[tuple[int, float, tuple[tuple[int, int], ...]]] = []
            best_sc = -1.0
            for last_ri, sc, sh in next_states:
                if sc > best_sc + 1e-9:
                    pruned.append((last_ri, sc, sh))
                    best_sc = sc
            states = pruned

        _, _, best_shifts = max(states, key=lambda st: st[1])
        if not best_shifts:
            aligned.append(p[:min_t])
            continue

        left_shifts: list[tuple[int, int, int]] = []
        right_shifts: list[tuple[int, int, int]] = []
        for ci, delta in best_shifts:
            cs, ce, ctok = cur_runs[ci]
            if delta == -1:
                left_shifts.append((cs, ce, ctok))
            else:
                right_shifts.append((cs, ce, ctok))

        left_shifts.sort(key=lambda item: item[0])
        right_shifts.sort(key=lambda item: item[0], reverse=True)

        perm = list(range(min_t))
        work_arg = cur_arg.copy()
        locked_slots: set[int] = set()
        moved = False

        for cs, ce, ctok in left_shifts:
            target_blank = cs - 1
            if int(work_arg[target_blank]) != 0 or target_blank in locked_slots:
                continue
            if any(t in locked_slots for t in range(cs, ce + 1)):
                continue
            if cs - 2 >= 0 and int(work_arg[cs - 2]) == ctok:
                continue
            perm[target_blank : ce + 1] = [*perm[cs : ce + 1], perm[target_blank]]
            work_arg[target_blank:ce] = work_arg[cs : ce + 1]
            work_arg[ce] = 0
            locked_slots.update(range(target_blank, ce))
            moved = True

        for cs, ce, ctok in right_shifts:
            target_blank = ce + 1
            if int(work_arg[target_blank]) != 0 or target_blank in locked_slots:
                continue
            if any(t in locked_slots for t in range(cs, ce + 1)):
                continue
            if ce + 2 < min_t and int(work_arg[ce + 2]) == ctok:
                continue
            perm[cs : target_blank + 1] = [perm[target_blank], *perm[cs : ce + 1]]
            work_arg[cs + 1 : target_blank + 1] = work_arg[cs : ce + 1]
            work_arg[cs] = 0
            locked_slots.update(range(cs + 1, target_blank + 1))
            moved = True

        if not moved or _collapse_ctc_tokens(work_arg) != _collapse_ctc_tokens(cur_arg):
            aligned.append(p[:min_t])
        else:
            aligned.append(p[perm])
    return aligned


def _weighted_decode_with_probs(
    probs_list: list[np.ndarray],
    valid_steps_list: list[int],
    weights: list[float],
    character: list[str],
) -> tuple[str, float, np.ndarray]:
    min_t = min(max(1, min(int(vt), p.shape[0])) for vt, p in zip(valid_steps_list, probs_list))
    norm_weights = _normalize_weights(weights)
    space_idx = len(character) - 1 if character and character[-1] == " " else -1
    aligned_probs = _align_ctc_probs_to_anchor(
        probs_list, min_t, norm_weights, space_idx=space_idx
    )
    vocab_size = aligned_probs[0].shape[1]
    fused_2d = np.zeros((min_t, vocab_size), dtype=np.float32)
    for w, p in zip(norm_weights, aligned_probs):
        fused_2d += float(w) * p[:min_t]
    fused = fused_2d[np.newaxis, ...]
    txt, conf = decode_ctc_with_spaces(fused, [min_t], character)[0]
    return txt, float(conf), fused_2d


def _weighted_decode(
    probs_list: list[np.ndarray],
    valid_steps_list: list[int],
    weights: list[float],
    character: list[str],
) -> tuple[str, float]:
    txt, conf, _ = _weighted_decode_with_probs(probs_list, valid_steps_list, weights, character)
    return txt, conf


def fuse_aligned_ctc_probs_with_diagnostics(
    prob_outputs: list[Any],
    weights: list[float],
    character: list[str],
    has_cleaned_view: bool = False,
) -> tuple[str, float, np.ndarray | None]:
    """Fuse pixel-aligned CTC probability matrices, returning ``(text, conf, winning_fused_2d)``."""
    if not prob_outputs:
        return "", 0.0, None

    probs_2d = [_extract_probs_2d(o) for o in prob_outputs]
    valid_steps = [int(o.valid_steps) for o in prob_outputs]

    eff_weights = (
        list(weights)
        if len(weights) == len(prob_outputs)
        else [1.0 / float(len(prob_outputs))] * len(prob_outputs)
    )
    fused_txt, fused_conf, fused_2d = _weighted_decode_with_probs(
        probs_2d, valid_steps, eff_weights, character
    )

    if has_cleaned_view and len(prob_outputs) >= 2:
        clean_t = max(1, min(valid_steps[0], probs_2d[0].shape[0]))
        clean_arr = probs_2d[0][:clean_t][np.newaxis, ...]
        clean_txt, _ = decode_ctc_with_spaces(clean_arr, [clean_t], character)[0]

        non_clean_txt, non_clean_conf, non_clean_fused = _weighted_decode_with_probs(
            probs_2d[1:],
            valid_steps[1:],
            eff_weights[1:],
            character,
        )
        if (
            non_clean_txt
            and len(clean_txt) < _CLEAN_LENGTH_GUARD_RATIO * len(non_clean_txt)
            and non_clean_conf >= _CLEAN_FALLBACK_MIN_CONF
        ):
            return non_clean_txt, float(non_clean_conf), non_clean_fused

    if fused_txt and len(prob_outputs) >= 3:
        agree_confs: list[float] = []
        for p2d, vt in zip(probs_2d, valid_steps):
            t_len = max(1, min(vt, p2d.shape[0]))
            v_txt, v_conf = decode_ctc_with_spaces(
                p2d[:t_len][np.newaxis, ...], [t_len], character
            )[0]
            if v_txt == fused_txt:
                agree_confs.append(float(v_conf))
        if len(agree_confs) >= 2 and len(agree_confs) * 2 >= len(prob_outputs):
            agree_confs.sort(reverse=True)
            fused_conf = max(float(fused_conf), agree_confs[1])

    return fused_txt, float(fused_conf), fused_2d


def fuse_aligned_ctc_probs(
    prob_outputs: list[Any],
    weights: list[float],
    character: list[str],
    has_cleaned_view: bool = False,
) -> tuple[str, float]:
    """Fuse pixel-aligned CTC probability matrices and decode with clean-view safety guard."""
    txt, conf, _ = fuse_aligned_ctc_probs_with_diagnostics(
        prob_outputs, weights, character, has_cleaned_view=has_cleaned_view
    )
    return txt, conf


def shift_rec_crop_half_stride(
    crop_bgr: np.ndarray,
    img_h: int = REC_IMG_HEIGHT,
) -> np.ndarray:
    """Shift Rec input right by half a CNN stride (4px at H=48) via edge replication."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim < 2:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return crop_bgr
    pad_left = max(1, int(round(4.0 * float(h) / float(max(1, img_h)))))
    return cv2.copyMakeBorder(crop_bgr, 0, 0, pad_left, 0, cv2.BORDER_REPLICATE)


def detect_ctc_narrow_punct_squeeze(
    fused_2d: np.ndarray | None,
    character: Sequence[str],
    single_step_thresh: float = 0.08,
    pair_sum_thresh: float = 0.12,
) -> set[str]:
    """Detect narrow punctuation tokens suppressed between non-CJK CTC argmax neighbors."""
    if fused_2d is None or fused_2d.ndim != 2 or fused_2d.shape[0] == 0:
        return set()

    T, V = fused_2d.shape
    char_len = len(character)
    punct_indices = [
        (idx, ch)
        for idx, ch in enumerate(character)
        if 0 < idx < V and ch in _NARROW_PUNCT_CHARS
    ]
    if not punct_indices:
        return set()

    arg = fused_2d.argmax(axis=-1)
    is_non_cjk_non_blank = [
        (0 < int(arg[t]) < char_len) and (not _is_cjk_or_kana(character[int(arg[t])]))
        for t in range(T)
    ]
    if not any(is_non_cjk_non_blank):
        return set()

    suspected: set[str] = set()
    for p_idx, ch in punct_indices:
        probs_p = fused_2d[:, p_idx]
        if float(np.max(probs_p)) < 0.04:
            continue

        hit = False
        for t in range(T):
            if not is_non_cjk_non_blank[t]:
                continue
            if float(probs_p[t]) >= single_step_thresh:
                w_lo = max(0, t - 1)
                w_hi = min(T, t + 2)
                if not np.any(arg[w_lo:w_hi] == p_idx):
                    hit = True
                    break
            if t + 1 < T and is_non_cjk_non_blank[t + 1]:
                p0 = float(probs_p[t])
                p1 = float(probs_p[t + 1])
                if p0 >= 0.04 and p1 >= 0.04 and (p0 + p1) >= pair_sum_thresh:
                    w_lo = max(0, t - 1)
                    w_hi = min(T, t + 3)
                    if not np.any(arg[w_lo:w_hi] == p_idx):
                        hit = True
                        break
        if hit:
            suspected.add(ch)

    return suspected


def should_accept_phase_shifted_result(
    orig_txt: str,
    orig_conf: float,
    shift_txt: str,
    shift_conf: float,
    shift_fused_2d: np.ndarray | None,
    character: Sequence[str],
    suspected_puncts: set[str],
    min_inserted_prob: float = 0.85,
) -> bool:
    """Accept a half-stride shifted decode only when it cleanly inserts suspected punctuation."""
    if (
        not orig_txt
        or not shift_txt
        or shift_txt == orig_txt
        or len(shift_txt) <= len(orig_txt)
        or not suspected_puncts
        or shift_fused_2d is None
        or shift_fused_2d.ndim != 2
        or shift_fused_2d.shape[0] == 0
    ):
        return False

    if float(shift_conf) < max(0.85, float(orig_conf) - 0.03):
        return False

    sm = difflib.SequenceMatcher(a=orig_txt, b=shift_txt, autojunk=False)
    inserted_j_indices: list[int] = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag != "insert":
            return False
        for j in range(j1, j2):
            if shift_txt[j] not in suspected_puncts:
                return False
            inserted_j_indices.append(j)

    if not inserted_j_indices:
        return False

    char_len = len(character)
    ns_runs = [
        (s, e, tok)
        for s, e, tok in _extract_ctc_runs(shift_fused_2d.argmax(axis=-1))
        if 0 < tok < char_len and character[tok] != " "
    ]
    shift_non_space_j = [j for j, ch in enumerate(shift_txt) if ch != " "]
    j_to_ns_idx = {j: idx for idx, j in enumerate(shift_non_space_j)}

    if len(ns_runs) == len(shift_non_space_j):
        for j in inserted_j_indices:
            ns_idx = j_to_ns_idx.get(j)
            if ns_idx is None:
                return False
            s, e, tok = ns_runs[ns_idx]
            if character[tok] != shift_txt[j]:
                return False
            peak = float(np.max(shift_fused_2d[s : e + 1, tok]))
            if peak < min_inserted_prob:
                return False
        return True

    # Fallback check when tokenization spacing differs slightly
    inserted_chars = {shift_txt[j] for j in inserted_j_indices}
    for ch in inserted_chars:
        matching_peaks = [
            float(np.max(shift_fused_2d[s : e + 1, tok]))
            for s, e, tok in ns_runs
            if character[tok] == ch
        ]
        if not matching_peaks or max(matching_peaks) < min_inserted_prob:
            return False
    return True


def detect_raw_view_text_conflict(
    prob_outputs: list[Any],
    raw_view_offset: int,
    raw_view_frame_indices: tuple[int, ...],
    character: list[str],
    min_conf: float = 0.90,
) -> bool:
    """Return True when chronologically ordered stratified raw views hold >=2 high-conf distinct texts."""
    raw_outputs = prob_outputs[max(0, int(raw_view_offset)) :]
    if len(raw_outputs) < 2:
        return False

    kept: list[tuple[int, str]] = []
    for pos, out in enumerate(raw_outputs):
        p2d = _extract_probs_2d(out)
        vt = max(1, min(int(out.valid_steps), p2d.shape[0]))
        txt, conf = decode_ctc_with_spaces(p2d[:vt][np.newaxis, ...], [vt], character)[0]
        if float(conf) < float(min_conf):
            continue
        norm = normalize_for_compare(txt, fold_cjk_variants=True)
        if not norm:
            continue
        chrono_idx = (
            int(raw_view_frame_indices[pos])
            if pos < len(raw_view_frame_indices)
            else pos
        )
        kept.append((chrono_idx, norm))

    if len(kept) < 2:
        return False

    kept.sort(key=lambda item: item[0])
    if len({norm for _, norm in kept}) <= 1:
        return False

    # Ignore transient mid-event corruption/occlusion when early and late endpoints agree
    if len(kept) == 3 and kept[0][1] == kept[2][1]:
        return False

    return True
