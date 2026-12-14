"""Multi-frame consensus cropping, temporal background suppression, and CTC fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

from .box_filter import group_items_into_lines
from .coreml_static import decode_ctc_with_spaces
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


def synthesize_aligned_line_views(
    interior_frames_bgr: list[np.ndarray],
    line_box: ConsensusLineBox,
    max_frames: int = 11,
) -> AlignedLineViews:
    """Synthesize pixel-aligned temporal views (clean + median + top frames) for one line."""
    if not interior_frames_bgr:
        return AlignedLineViews(
            line_box=line_box,
            views=[],
            weights=[],
            has_cleaned_view=False,
        )

    cap = max(1, int(max_frames))
    n_avail = len(interior_frames_bgr)
    if n_avail <= cap:
        sampled = interior_frames_bgr
    elif cap == 1:
        sampled = [interior_frames_bgr[n_avail // 2]]
    else:
        indices = np.round(np.linspace(0, n_avail - 1, cap)).astype(int)
        sampled = [interior_frames_bgr[int(i)] for i in indices]

    crops: list[np.ndarray] = []
    target_hw: tuple[int, int] | None = None
    for frame in sampled:
        if frame is None or frame.size == 0:
            continue
        fh, fw = frame.shape[:2]
        y1 = max(0, min(fh - 1, int(line_box.y1)))
        y2 = max(y1 + 1, min(fh, int(line_box.y2)))
        x1 = max(0, min(fw - 1, int(line_box.x1)))
        x2 = max(x1 + 1, min(fw, int(line_box.x2)))
        # Must copy=True: full-width slice is C-contiguous and would pin the whole ROI frame.
        crop = np.array(frame[y1:y2, x1:x2], dtype=np.uint8, copy=True)
        if target_hw is None:
            target_hw = (crop.shape[0], crop.shape[1])
        elif (crop.shape[0], crop.shape[1]) != target_hw:
            crop = cv2.resize(crop, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        crops.append(crop)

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


def _align_ctc_probs_to_anchor(
    probs_list: list[np.ndarray],
    min_t: int,
    weights: list[float],
) -> list[np.ndarray]:
    """Align +/-1 timestep CTC peak jitter in each view to a median-length anchor view."""
    if len(probs_list) <= 1 or min_t < 3:
        return [p[:min_t] for p in probs_list]

    args_per_view = [p[:min_t].argmax(axis=-1) for p in probs_list]
    peaks_per_view = [
        [t for t in range(min_t) if int(arg[t]) != 0]
        for arg in args_per_view
    ]
    med_cnt = float(np.median([len(pk) for pk in peaks_per_view]))
    ref_idx = min(
        range(len(probs_list)),
        key=lambda i: (
            abs(len(peaks_per_view[i]) - med_cnt),
            0 if len(peaks_per_view[i]) >= med_cnt else 1,
            -(float(weights[i]) if i < len(weights) else 0.0),
        ),
    )
    ref_arg = args_per_view[ref_idx]
    ref_peaks = peaks_per_view[ref_idx]

    aligned: list[np.ndarray] = []
    for i, p in enumerate(probs_list):
        if i == ref_idx:
            aligned.append(p[:min_t])
            continue

        cur_arg = args_per_view[i].copy()
        perm = list(range(min_t))
        moved: set[int] = set()
        for t in ref_peaks:
            if int(cur_arg[t]) != 0:
                continue
            ref_tok = int(ref_arg[t])
            cands = [
                tv
                for tv in (t - 1, t + 1)
                if 0 <= tv < min_t
                and tv not in moved
                and int(ref_arg[tv]) == 0
                and int(cur_arg[tv]) != 0
            ]
            if not cands:
                continue
            best_tv = max(
                cands,
                key=lambda tv: (
                    1 if int(cur_arg[tv]) == ref_tok else 0,
                    float(p[perm[tv], ref_tok]),
                ),
            )
            perm[t], perm[best_tv] = perm[best_tv], perm[t]
            cur_arg[t], cur_arg[best_tv] = cur_arg[best_tv], cur_arg[t]
            moved.add(t)
            moved.add(best_tv)
        aligned.append(p[perm] if moved else p[:min_t])
    return aligned


def _weighted_decode(
    probs_list: list[np.ndarray],
    valid_steps_list: list[int],
    weights: list[float],
    character: list[str],
) -> tuple[str, float]:
    min_t = min(max(1, min(int(vt), p.shape[0])) for vt, p in zip(valid_steps_list, probs_list))
    norm_weights = _normalize_weights(weights)
    aligned_probs = _align_ctc_probs_to_anchor(probs_list, min_t, norm_weights)
    vocab_size = aligned_probs[0].shape[1]
    fused_2d = np.zeros((min_t, vocab_size), dtype=np.float32)
    for w, p in zip(norm_weights, aligned_probs):
        fused_2d += float(w) * p[:min_t]
    fused = fused_2d[np.newaxis, ...]
    return decode_ctc_with_spaces(fused, [min_t], character)[0]


def fuse_aligned_ctc_probs(
    prob_outputs: list[Any],
    weights: list[float],
    character: list[str],
    has_cleaned_view: bool = False,
) -> tuple[str, float]:
    """Fuse pixel-aligned CTC probability matrices and decode with clean-view safety guard."""
    if not prob_outputs:
        return "", 0.0

    probs_2d = [_extract_probs_2d(o) for o in prob_outputs]
    valid_steps = [int(o.valid_steps) for o in prob_outputs]

    eff_weights = (
        list(weights)
        if len(weights) == len(prob_outputs)
        else [1.0 / float(len(prob_outputs))] * len(prob_outputs)
    )
    fused_txt, fused_conf = _weighted_decode(probs_2d, valid_steps, eff_weights, character)

    if has_cleaned_view and len(prob_outputs) >= 2:
        clean_t = max(1, min(valid_steps[0], probs_2d[0].shape[0]))
        clean_arr = probs_2d[0][:clean_t][np.newaxis, ...]
        clean_txt, _ = decode_ctc_with_spaces(clean_arr, [clean_t], character)[0]

        non_clean_txt, non_clean_conf = _weighted_decode(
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
            return non_clean_txt, float(non_clean_conf)

    return fused_txt, float(fused_conf)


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
