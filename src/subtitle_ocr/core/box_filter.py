"""Adaptive subtitle visual/geometric profiling to filter non-dialogue scene text."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, TypeVar

import cv2
import numpy as np

from .text_merger import normalize_for_compare
from ..models import RoiRole

_T = TypeVar("_T")

_MIN_PROFILE_BOXES = 8
_MIN_PRIMARY_BOXES = 5
_MIN_PRIMARY_DISTINCT = 4
_MIN_TOP_NOTE_PRIMARY_BOXES = 6
_MIN_TOP_NOTE_DISTINCT = 6
_MAX_TOTAL_BANDS = 4
_MAX_PER_TEXT_SAMPLES = 2
_MAX_PIXEL_SAMPLES = 192
_EDGE_HASH_STATIC_DIST = 8
_EDGE_HASH_DISTINCT_DIST = 10
_MORPH_K3 = np.ones((3, 3), dtype=np.uint8)
_POPCOUNT8 = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _sample_bucket_items(items: list[_T], max_per_bucket: int) -> list[_T]:
    """Uniformly subsample at most ``max_per_bucket`` items from one cluster bucket."""
    if max_per_bucket <= 0 or not items:
        return []
    if len(items) <= max_per_bucket:
        return list(items)
    if max_per_bucket == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / float(max_per_bucket - 1)
    out: list[_T] = []
    seen_idx: set[int] = set()
    for k in range(max_per_bucket):
        idx = min(len(items) - 1, int(round(k * step)))
        if idx not in seen_idx:
            seen_idx.add(idx)
            out.append(items[idx])
    return out


def _norm_box_text(text: str) -> str:
    """Normalize box text for diversity counting and sample deduplication."""
    norm = normalize_for_compare(text)
    return norm if norm else text.strip().lower()


def _dedup_boxes_by_text(
    boxes: list[BoxFeature], max_per_text: int = _MAX_PER_TEXT_SAMPLES
) -> list[BoxFeature]:
    """Cap samples per normalized text so long-held cues or watermarks cannot dominate."""
    if max_per_text <= 0 or not boxes:
        return []
    buckets: dict[str, list[BoxFeature]] = {}
    for b in boxes:
        buckets.setdefault(_norm_box_text(b.text), []).append(b)
    out: list[BoxFeature] = []
    for items in buckets.values():
        out.extend(_sample_bucket_items(items, max_per_text))
    return out


def edge_hash_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two 64-bit unsigned perceptual edge hashes."""
    return ((int(h1) ^ int(h2)) & 0xFFFFFFFFFFFFFFFF).bit_count()


_MAX_CLUSTER_UNIQUE_INPUTS = 256


def _collect_distinct_hash_samples(
    boxes: list[DetBox],
    max_per_hash: int = 2,
    max_unique: int = _MAX_CLUSTER_UNIQUE_INPUTS,
    min_repeat_hits: int = 2,
) -> list[DetBox]:
    """Prioritize multi-frame repeated visual hashes so brief flashes cannot swamp cues."""
    req_hits = max(2, int(min_repeat_hits))
    buckets: dict[int, list[DetBox]] = {}
    hit_counts: dict[int, int] = {}

    for b in boxes:
        h = int(b.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF
        hit_counts[h] = hit_counts.get(h, 0) + 1
        bucket = buckets.get(h)
        if bucket is None:
            buckets[h] = [b]
        elif len(bucket) < max_per_hash:
            bucket.append(b)

    repeated_hashes = [h for h, cnt in hit_counts.items() if cnt >= req_hits]
    repeated: list[DetBox] = []
    for h in repeated_hashes:
        repeated.extend(buckets[h])

    if len(repeated_hashes) >= 64:
        return _sample_bucket_items(repeated, max_unique * max_per_hash)

    rem = max(0, max_unique - len(repeated_hashes))
    non_repeated: list[DetBox] = []
    for h, cnt in hit_counts.items():
        if cnt < req_hits:
            non_repeated.extend(buckets[h])
    if len(non_repeated) > rem:
        non_repeated = _sample_bucket_items(non_repeated, rem)
    return repeated + non_repeated


def _cluster_by_edge_hash(
    boxes: list[DetBox],
    max_hamming: int = _EDGE_HASH_DISTINCT_DIST,
    max_clusters: int | None = None,
    max_unique_inputs: int | None = _MAX_CLUSTER_UNIQUE_INPUTS,
    min_repeat_hits: int = 2,
) -> list[list[DetBox]]:
    """Group DetBoxes into visual clusters using a capacity-doubling uint64 rep buffer."""
    if not boxes:
        return []

    sampled = (
        _collect_distinct_hash_samples(
            boxes,
            max_per_hash=_MAX_PER_TEXT_SAMPLES,
            max_unique=max_unique_inputs,
            min_repeat_hits=min_repeat_hits,
        )
        if max_unique_inputs is not None and len(boxes) > max_unique_inputs
        else boxes
    )

    exact_buckets: dict[int, list[DetBox]] = {}
    for b in sampled:
        exact_buckets.setdefault(int(b.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF, []).append(b)

    clusters: list[list[DetBox]] = []
    cap = 64
    rep_buf = np.empty(cap, dtype=np.uint64)
    n_reps = 0

    for h, bucket in exact_buckets.items():
        matched = -1
        if n_reps <= 16:
            for idx in range(n_reps):
                if (h ^ int(rep_buf[idx])).bit_count() <= max_hamming:
                    matched = idx
                    break
        else:
            active = rep_buf[:n_reps]
            xored = np.bitwise_xor(active, np.uint64(h)).view(np.uint8).reshape(n_reps, 8)
            dists = _POPCOUNT8[xored].sum(axis=1)
            hits = np.flatnonzero(dists <= max_hamming)
            if hits.size > 0:
                matched = int(hits[0])

        if matched >= 0:
            clusters[matched].extend(bucket)
        else:
            if n_reps == cap:
                cap *= 2
                new_buf = np.empty(cap, dtype=np.uint64)
                new_buf[:n_reps] = rep_buf
                rep_buf = new_buf
            rep_buf[n_reps] = np.uint64(h)
            n_reps += 1
            clusters.append(list(bucket))
            if max_clusters is not None and n_reps >= max_clusters:
                break
    return clusters


def _count_distinct_visual_clusters(
    boxes: list[DetBox],
    cap: int = 17,
    max_hamming: int = _EDGE_HASH_DISTINCT_DIST,
) -> int:
    """Count distinct visual edge_hash clusters with O(cap) early exit."""
    if not boxes:
        return 0
    seen_exact: set[int] = set()
    rep_hashes: list[int] = []
    for b in boxes:
        h = int(b.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF
        if h in seen_exact:
            continue
        seen_exact.add(h)
        if any((h ^ rep_h).bit_count() <= max_hamming for rep_h in rep_hashes):
            continue
        rep_hashes.append(h)
        if len(rep_hashes) >= cap:
            return cap
    return len(rep_hashes)


def _dedup_boxes_by_visual(
    boxes: list[DetBox],
    max_per_cluster: int = _MAX_PER_TEXT_SAMPLES,
    max_hamming: int = _EDGE_HASH_DISTINCT_DIST,
    min_repeat_hits: int = 2,
) -> list[DetBox]:
    """Cap samples per visual edge_hash cluster so static watermarks cannot dominate."""
    if max_per_cluster <= 0 or not boxes:
        return []
    out: list[DetBox] = []
    for cluster in _cluster_by_edge_hash(
        boxes, max_hamming=max_hamming, min_repeat_hits=min_repeat_hits
    ):
        out.extend(_sample_bucket_items(cluster, max_per_cluster))
    return out


def is_cjk_char(ch: str) -> bool:
    """Return True when ``ch`` falls in common CJK / Kana / fullwidth Unicode blocks."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def join_same_line_segments(
    segments: list[tuple[float, float, float, str]] | list[tuple[float, float, str]],
) -> str:
    """Join horizontally sorted text boxes within one visual line."""
    if not segments:
        return ""

    norm_segments: list[tuple[float, float, float, str]] = []
    for seg in segments:
        if len(seg) == 3:
            x1, x2, text = seg
            norm_segments.append((float(x1), float(x2), 32.0, text))
        else:
            x1, x2, h, text = seg
            norm_segments.append((float(x1), float(x2), max(1.0, float(h)), text))

    out = norm_segments[0][3].strip()
    prev_x2 = norm_segments[0][1]
    prev_h = norm_segments[0][2]

    for x1, x2, h, text in norm_segments[1:]:
        part = text.strip()
        if not part:
            continue
        if not out:
            out = part
            prev_x2 = x2
            prev_h = h
            continue

        last_ch = out[-1]
        first_ch = part[0]
        gap = x1 - prev_x2
        avg_h = max(8.0, 0.5 * (prev_h + h))

        # Keep tightly abutting CJK/Hiragana/Katakana boxes compact; preserve wide speaker spaces
        if is_cjk_char(last_ch) and is_cjk_char(first_ch):
            if gap < 0.22 * avg_h:
                out = f"{out}{part}"
            else:
                out = f"{out} {part}"
        elif last_ch.isascii() and first_ch.isascii():
            if not out.endswith(" ") and not part.startswith(
                (" ", ",", ".", "!", "?", ":", ";", "'", ")", "]")
            ):
                out = f"{out} {part}"
            else:
                out = f"{out}{part}"
        else:
            if out.endswith(("(", "[", "「", "『", "（", "【", "《")) or part.startswith(
                (" ", ",", ".", "!", "?", ":", ";", ")", "]", "」", "』", "）", "】", "》", "、", "。")
            ):
                out = f"{out}{part}"
            elif (gap >= 0.12 * avg_h or (avg_h <= 36.0 and gap > 4.0)) and not out.endswith(" "):
                out = f"{out} {part}"
            else:
                out = f"{out}{part}"
        prev_x2 = x2
        prev_h = h

    return out


def group_items_into_lines(
    items: list[tuple[float, float, float, float, _T]],
) -> list[list[tuple[float, float, float, float, _T]]]:
    """Group ``(x1, y1, x2, y2, payload)`` boxes into top-to-bottom visual lines."""
    if not items:
        return []

    ordered = sorted(items, key=lambda it: ((it[1] + it[3]) * 0.5, it[0]))
    lines: list[list[tuple[float, float, float, float, _T]]] = []
    for item in ordered:
        _, iy1, _, iy2, _ = item
        ih = max(1e-6, iy2 - iy1)
        placed = False
        for line in lines:
            ly1 = sum(x[1] for x in line) / len(line)
            ly2 = sum(x[3] for x in line) / len(line)
            lh = max(1e-6, ly2 - ly1)
            overlap = min(iy2, ly2) - max(iy1, ly1)
            if overlap >= 0.5 * min(ih, lh):
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    lines.sort(key=lambda line: sum((x[1] + x[3]) * 0.5 for x in line) / len(line))
    for line in lines:
        line.sort(key=lambda x: x[0])
    return lines


def box_angle_deg(pts: np.ndarray) -> float:
    """Compute acute horizontal tilt angle in degrees from top edge of a 4-point quad."""
    if pts.shape[0] < 2:
        return 0.0
    dx = float(pts[1, 0] - pts[0, 0])
    dy = float(pts[1, 1] - pts[0, 1])
    if math.hypot(dx, dy) < 1e-3:
        return 0.0
    ang = abs(math.degrees(math.atan2(dy, dx)))
    if ang > 90.0:
        ang = abs(180.0 - ang)
    return min(90.0, ang)


@dataclass(slots=True)
class BoxVisualStats:
    """Compact visual descriptors for a cropped detected text box (zero frame retention)."""

    p95: float
    p05: float
    p50: float
    contrast: float
    grad95: float
    light_fg_bgr: np.ndarray
    dark_fg_bgr: np.ndarray
    pixel_samples: np.ndarray
    v_p95: float = 0.0
    outline_score: float = 0.0
    edge_hash: int = 0


def _effective_v_p95(visual: BoxVisualStats) -> float:
    """Return 95th-percentile HSV Value (channel max), falling back to light_fg/p95."""
    if visual.v_p95 > 0.0:
        return visual.v_p95
    peak_fg = float(np.max(visual.light_fg_bgr)) if visual.light_fg_bgr.size > 0 else 0.0
    return max(visual.p95, peak_fg)


def _effective_sharpness(visual: BoxVisualStats) -> float:
    """Return dimensionless normalized stroke sharpness (grad95 / contrast)."""
    if visual.contrast <= 1.0:
        return 0.0
    return float(visual.grad95 / visual.contrast)


def _color_direction_cos(a: np.ndarray, b: np.ndarray) -> float:
    """Return RGB chromaticity cosine similarity in [0, 1], or 0 for near-zero vectors."""
    if a.size < 3 or b.size < 3:
        return 0.0
    va = a.astype(np.float32)
    vb = b.astype(np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-3 or nb <= 1e-3:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


@dataclass(slots=True)
class DetBox:
    """Normalized geometry, orientation, and visual descriptors for one pre-recognition box."""

    box: np.ndarray
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    bh: float
    bw: float
    angle_deg: float
    visual: BoxVisualStats


@dataclass(slots=True)
class BoxFeature:
    """Normalized geometry, orientation, OCR output, and visual descriptors for one box."""

    box: np.ndarray
    text: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    bh: float
    bw: float
    angle_deg: float
    visual: BoxVisualStats


@dataclass(slots=True)
class VerticalBand:
    """Clustered vertical subtitle line band in normalized ROI coordinates."""

    cy: float
    bh: float
    count: int
    polarity: str | None = None
    med_p95: float | None = None
    med_p05: float | None = None
    med_v_p95: float | None = None
    med_con: float | None = None
    med_grad95: float | None = None
    med_sharpness: float | None = None
    med_fg_bgr: np.ndarray | None = None


def _detect_polarity(med_p05: float, med_p50: float, med_p95: float) -> str:
    """Classify dark-text-on-bright-backdrop vs light-text cues."""
    if (
        med_p05 < 90.0
        and med_p50 > 155.0
        and (med_p50 - med_p05) > 1.8 * max(0.0, med_p95 - med_p50)
    ):
        return "dark"
    return "light"


def _build_vertical_band_from_samples(
    stats_boxes: list[BoxFeature] | list[DetBox],
    total_count: int,
) -> VerticalBand:
    """Compute per-band geometric and visual medians from already-deduplicated boxes."""
    med_cy = float(np.median([b.cy for b in stats_boxes]))
    med_bh = max(0.02, float(np.median([b.bh for b in stats_boxes])))
    med_p95 = float(np.median([b.visual.p95 for b in stats_boxes]))
    med_p05 = float(np.median([b.visual.p05 for b in stats_boxes]))
    med_p50 = float(np.median([b.visual.p50 for b in stats_boxes]))
    med_v_p95 = float(np.median([_effective_v_p95(b.visual) for b in stats_boxes]))
    med_con = float(np.median([b.visual.contrast for b in stats_boxes]))
    med_grad95 = float(np.median([b.visual.grad95 for b in stats_boxes]))
    med_sharpness = float(np.median([_effective_sharpness(b.visual) for b in stats_boxes]))
    polarity = _detect_polarity(med_p05, med_p50, med_p95)
    if polarity == "dark":
        med_fg_bgr = np.median(
            np.stack([b.visual.dark_fg_bgr for b in stats_boxes]), axis=0
        ).astype(np.float32)
    else:
        med_fg_bgr = np.median(
            np.stack([b.visual.light_fg_bgr for b in stats_boxes]), axis=0
        ).astype(np.float32)

    return VerticalBand(
        cy=med_cy,
        bh=med_bh,
        count=total_count,
        polarity=polarity,
        med_p95=med_p95,
        med_p05=med_p05,
        med_v_p95=med_v_p95,
        med_con=med_con,
        med_grad95=med_grad95,
        med_sharpness=med_sharpness,
        med_fg_bgr=med_fg_bgr,
    )


def _build_vertical_band(boxes: list[BoxFeature]) -> VerticalBand:
    """Compute per-band geometric and visual medians from text-deduplicated samples."""
    stats_boxes = _dedup_boxes_by_text(boxes, _MAX_PER_TEXT_SAMPLES) or boxes
    return _build_vertical_band_from_samples(stats_boxes, len(boxes))


def _build_visual_vertical_band(
    boxes: list[DetBox], min_repeat_hits: int = 2
) -> VerticalBand:
    """Compute per-band geometric and visual medians from visually deduplicated DetBoxes."""
    stats_boxes = (
        _dedup_boxes_by_visual(
            boxes, _MAX_PER_TEXT_SAMPLES, min_repeat_hits=min_repeat_hits
        )
        or boxes
    )
    return _build_vertical_band_from_samples(stats_boxes, len(boxes))


def _box_angle_limit(feat: BoxFeature | DetBox, base_limit: float = 7.0) -> float:
    """Relax rotation angle check for 1-2 char near-square boxes prone to DBNet box jitter."""
    if feat.angle_deg <= base_limit:
        return base_limit
    pts = feat.box
    pw = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    ph = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    px_aspect = pw / max(1.0, ph)
    if px_aspect < 1.8:
        text = getattr(feat, "text", None)
        if text is None or len(str(text).strip()) <= 2:
            return 20.0
    return base_limit


def extract_box_visual_stats(
    image_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float
) -> BoxVisualStats:
    """Compute lightweight contrast, canonical sharpness, foreground colors, outline, and edge hash."""
    h, w = image_bgr.shape[:2]
    if h <= 0 or w <= 0:
        zeros_f = np.zeros(3, dtype=np.float32)
        return BoxVisualStats(
            p95=0.0,
            p05=0.0,
            p50=0.0,
            contrast=0.0,
            grad95=0.0,
            light_fg_bgr=zeros_f,
            dark_fg_bgr=zeros_f,
            pixel_samples=np.zeros((0, 3), dtype=np.uint8),
            v_p95=0.0,
            outline_score=0.0,
            edge_hash=0,
        )

    ix1 = max(0, min(w - 1, int(math.floor(x1))))
    iy1 = max(0, min(h - 1, int(math.floor(y1))))
    ix2 = max(ix1 + 1, min(w, int(math.ceil(x2))))
    iy2 = max(iy1 + 1, min(h, int(math.ceil(y2))))
    crop = image_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        zeros_f = np.zeros(3, dtype=np.float32)
        return BoxVisualStats(
            p95=0.0,
            p05=0.0,
            p50=0.0,
            contrast=0.0,
            grad95=0.0,
            light_fg_bgr=zeros_f,
            dark_fg_bgr=zeros_f,
            pixel_samples=np.zeros((0, 3), dtype=np.uint8),
            v_p95=0.0,
            outline_score=0.0,
            edge_hash=0,
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    p05, p15_thresh, p50, p85_thresh, p95 = (
        float(val) for val in np.percentile(gray, [5, 15, 50, 85, 95])
    )
    contrast = max(0.0, p95 - p05)

    # Canonical height=32 gradient makes sharpness comparable across 720p / 1080p / 4K
    ch, cw = gray.shape[:2]
    rw = max(4, min(1024, int(round(32.0 * cw / max(1, ch)))))
    g_std = cv2.resize(gray, (rw, 32), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g_std, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_std, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    grad95 = float(np.percentile(mag, 95))

    # Crisp stroke/outline border contrast in [0.0, 1.0]
    dil3 = cv2.dilate(g_std, _MORPH_K3)
    ero3 = cv2.erode(g_std, _MORPH_K3)
    local_border = dil3.astype(np.float32) - ero3.astype(np.float32)
    border_p90 = float(np.percentile(local_border, 90))
    outline_score = float(
        0.65 * min(1.0, border_p90 / 255.0) + 0.35 * min(1.0, grad95 / 600.0)
    )

    # 64-bit horizontal gradient-magnitude dHash over vertical stroke core (4x16 diffs)
    mag_h = mag.shape[0]
    y0 = int(0.12 * mag_h)
    y1 = max(y0 + 1, int(0.88 * mag_h))
    core_mag = mag[y0:y1, :]
    if core_mag.size == 0 or float(np.max(core_mag)) <= 1e-6:
        edge_hash = 0
    else:
        interp = (
            cv2.INTER_AREA
            if (core_mag.shape[0] >= 4 and core_mag.shape[1] >= 17)
            else cv2.INTER_LINEAR
        )
        mag_grid = cv2.resize(core_mag, (17, 4), interpolation=interp)
        diff_bits = (mag_grid[:, 1:] > mag_grid[:, :-1]).reshape(-1)
        h_val = 0
        for k, flag in enumerate(diff_bits):
            if flag:
                h_val |= 1 << k
        edge_hash = int(h_val)

    bright_mask = gray >= p85_thresh
    dark_mask = gray <= p15_thresh
    light_fg_bgr = (
        crop[bright_mask].mean(axis=0).astype(np.float32)
        if np.any(bright_mask)
        else np.zeros(3, dtype=np.float32)
    )
    dark_fg_bgr = (
        crop[dark_mask].mean(axis=0).astype(np.float32)
        if np.any(dark_mask)
        else np.zeros(3, dtype=np.float32)
    )

    if ch * cw <= _MAX_PIXEL_SAMPLES:
        samples = crop.reshape(-1, 3).copy()
    else:
        target = float(_MAX_PIXEL_SAMPLES)
        ny = min(ch, max(6, int(round(math.sqrt(target * ch / max(1, cw))))))
        nx = min(cw, max(1, int(round(target / max(1, ny)))))
        if ny * nx > _MAX_PIXEL_SAMPLES:
            nx = max(1, _MAX_PIXEL_SAMPLES // max(1, ny))
        ys = np.clip(((np.arange(ny) + 0.5) * (ch / float(ny))).astype(np.intp), 0, ch - 1)
        xs = np.clip(((np.arange(nx) + 0.5) * (cw / float(nx))).astype(np.intp), 0, cw - 1)
        samples = crop[np.ix_(ys, xs)].reshape(-1, 3).copy()

    sample_v_p95 = (
        float(np.percentile(samples.max(axis=1), 95)) if samples.size > 0 else p95
    )
    peak_fg = float(np.max(light_fg_bgr)) if light_fg_bgr.size > 0 else 0.0
    v_p95 = max(p95, sample_v_p95, peak_fg)

    return BoxVisualStats(
        p95=p95,
        p05=p05,
        p50=p50,
        contrast=contrast,
        grad95=grad95,
        light_fg_bgr=light_fg_bgr,
        dark_fg_bgr=dark_fg_bgr,
        pixel_samples=samples,
        v_p95=v_p95,
        outline_score=outline_score,
        edge_hash=edge_hash,
    )


def _normalize_box_geom(
    box: np.ndarray, roi_width: int, roi_height: int
) -> tuple[np.ndarray, float, float, float, float, float, float, float, float, float] | None:
    """Normalize 4-point quad into clamped [0, 1] geometry + tilt angle."""
    pts = np.asarray(box, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4 or not np.all(np.isfinite(pts)):
        return None

    fw = float(max(1, roi_width))
    fh = float(max(1, roi_height))
    px1 = float(np.min(pts[:, 0]))
    px2 = float(np.max(pts[:, 0]))
    py1 = float(np.min(pts[:, 1]))
    py2 = float(np.max(pts[:, 1]))

    nx1 = max(0.0, min(1.0, px1 / fw))
    nx2 = max(nx1, min(1.0, px2 / fw))
    ny1 = max(0.0, min(1.0, py1 / fh))
    ny2 = max(ny1, min(1.0, py2 / fh))

    return (
        pts.copy(),
        nx1,
        ny1,
        nx2,
        ny2,
        0.5 * (nx1 + nx2),
        0.5 * (ny1 + ny2),
        max(1e-4, ny2 - ny1),
        max(1e-4, nx2 - nx1),
        box_angle_deg(pts),
    )


def build_det_box(
    box: np.ndarray,
    roi_width: int,
    roi_height: int,
    visual: BoxVisualStats,
) -> DetBox | None:
    """Create a normalized ``DetBox`` from quad coordinates and precomputed ``visual``."""
    geom = _normalize_box_geom(box, roi_width, roi_height)
    if geom is None:
        return None
    pts, nx1, ny1, nx2, ny2, cx, cy, bh, bw, angle = geom
    return DetBox(
        box=pts,
        x1=nx1,
        y1=ny1,
        x2=nx2,
        y2=ny2,
        cx=cx,
        cy=cy,
        bh=bh,
        bw=bw,
        angle_deg=angle,
        visual=visual,
    )


def build_box_feature(
    box: np.ndarray,
    text: str,
    confidence: float,
    roi_width: int,
    roi_height: int,
    visual: BoxVisualStats,
) -> BoxFeature | None:
    """Create a normalized ``BoxFeature`` from coordinates and precomputed ``visual``."""
    cleaned = str(text).strip()
    if not cleaned:
        return None
    geom = _normalize_box_geom(box, roi_width, roi_height)
    if geom is None:
        return None
    pts, nx1, ny1, nx2, ny2, cx, cy, bh, bw, angle = geom
    return BoxFeature(
        box=pts,
        text=cleaned,
        confidence=float(confidence),
        x1=nx1,
        y1=ny1,
        x2=nx2,
        y2=ny2,
        cx=cx,
        cy=cy,
        bh=bh,
        bw=bw,
        angle_deg=angle,
        visual=visual,
    )


def extract_box_features(
    image_bgr: np.ndarray,
    boxes: np.ndarray | list[np.ndarray],
    texts: tuple[str, ...] | list[str],
    scores: tuple[float, ...] | list[float],
    min_confidence: float,
) -> list[BoxFeature]:
    """Compute ``BoxFeature`` entries from a cropped ROI frame and raw OCR boxes."""
    if image_bgr is None or image_bgr.size == 0 or boxes is None:
        return []

    roi_h, roi_w = image_bgr.shape[:2]
    features: list[BoxFeature] = []
    for box, txt, score in zip(boxes, texts, scores):
        cleaned = str(txt).strip()
        conf = float(score)
        if not cleaned or conf < min_confidence:
            continue
        pts = np.asarray(box, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 4:
            continue
        px1 = float(np.min(pts[:, 0]))
        px2 = float(np.max(pts[:, 0]))
        py1 = float(np.min(pts[:, 1]))
        py2 = float(np.max(pts[:, 1]))
        visual = extract_box_visual_stats(image_bgr, px1, py1, px2, py2)
        feat = build_box_feature(
            box=pts,
            text=cleaned,
            confidence=conf,
            roi_width=roi_w,
            roi_height=roi_h,
            visual=visual,
        )
        if feat is not None:
            features.append(feat)
    return features


def profile_matched_min_confidence(min_confidence: float) -> float:
    """Return bounded confidence floor for boxes strictly matching a fitted SubtitleProfile."""
    mc = max(0.0, min(1.0, float(min_confidence)))
    if mc <= 0.80 or mc >= 0.999:
        return mc
    margin = min(0.08, (mc - 0.80) * (0.08 / 0.12))
    return round(max(0.80, mc - margin), 4)


@dataclass(slots=True)
class SubtitleProfile:
    """Fitted video-level visual and geometric signature for one ROI track."""

    role: RoiRole
    bands: list[VerticalBand]
    align_mode: str  # "center" | "left" | "right" | "free"
    align_anchor: float
    align_tol: float
    polarity: str  # "light" | "dark"
    med_p95: float
    med_p05: float
    med_con: float
    med_grad95: float
    med_fg_bgr: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    med_v_p95: float = 0.0
    med_sharpness: float = 0.0

    def _band_visual_params(
        self, band: VerticalBand
    ) -> tuple[str, float, float, float, float, float, float, np.ndarray]:
        polarity = band.polarity if band.polarity is not None else self.polarity
        med_p95 = band.med_p95 if band.med_p95 is not None else self.med_p95
        med_p05 = band.med_p05 if band.med_p05 is not None else self.med_p05
        med_con = band.med_con if band.med_con is not None else self.med_con
        med_grad95 = band.med_grad95 if band.med_grad95 is not None else self.med_grad95
        med_fg_bgr = band.med_fg_bgr if band.med_fg_bgr is not None else self.med_fg_bgr
        if band.med_v_p95 is not None and band.med_v_p95 > 0.0:
            med_v_p95 = band.med_v_p95
        elif self.med_v_p95 > 0.0 and band.med_fg_bgr is None and band.med_p95 is None:
            med_v_p95 = self.med_v_p95
        else:
            peak_fg = float(np.max(med_fg_bgr)) if med_fg_bgr.size > 0 else 0.0
            med_v_p95 = max(med_p95, peak_fg)
        if band.med_sharpness is not None and band.med_sharpness > 0.0:
            med_sharpness = band.med_sharpness
        elif self.med_sharpness > 0.0 and band.med_grad95 is None and band.med_con is None:
            med_sharpness = self.med_sharpness
        else:
            med_sharpness = (med_grad95 / max(1.0, med_con)) if med_con > 1.0 else 0.0
        return (
            polarity,
            med_p95,
            med_p05,
            med_v_p95,
            med_con,
            med_grad95,
            med_sharpness,
            med_fg_bgr,
        )

    def _matches_band_geometry(self, feat: BoxFeature | DetBox, band: VerticalBand) -> bool:
        """Return True if ``feat`` matches the vertical position and height of ``band``."""
        cy_tol = max(0.06, min(0.11, 0.15 * band.bh))
        bh_lo = 0.60 * band.bh
        bh_hi = max(1.0, 1.42 * band.bh) if band.bh >= 0.65 else 1.45 * band.bh
        return abs(feat.cy - band.cy) <= cy_tol and (bh_lo <= feat.bh <= bh_hi)

    def _matches_band_visual(
        self,
        feat: BoxFeature | DetBox,
        band: VerticalBand,
        grad_relax: float = 1.0,
    ) -> bool:
        """Return True if ``feat`` matches the contrast, sharpness, polarity, and color of ``band``."""
        (
            polarity,
            med_p95,
            med_p05,
            med_v_p95,
            med_con,
            med_grad95,
            med_sharpness,
            med_fg_bgr,
        ) = self._band_visual_params(band)
        v = feat.visual
        if v.contrast < max(32.0, 0.42 * med_con):
            return False
        box_sharpness = _effective_sharpness(v)
        box_v_p95 = _effective_v_p95(v)
        if (
            box_sharpness < 0.40 * grad_relax * med_sharpness
            and v.grad95 < 0.34 * grad_relax * med_grad95
        ):
            return False

        box_fg = v.light_fg_bgr if polarity == "light" else v.dark_fg_bgr
        fg_cos = _color_direction_cos(box_fg, med_fg_bgr)
        crisp_scaled_match = (
            polarity == "light"
            and fg_cos >= 0.990
            and box_v_p95 >= max(120.0, 0.58 * med_v_p95)
            and v.contrast >= max(85.0, 0.58 * med_con)
            and box_sharpness >= 0.58 * grad_relax * med_sharpness
        )

        if polarity == "light":
            if v.p95 < med_p95 - max(35.0, 0.28 * med_p95) and not crisp_scaled_match:
                return False
        else:
            if v.p05 > med_p05 + max(35.0, 0.28 * (255.0 - med_p05)):
                return False

        # Foreground color match against band's median foreground color
        if v.pixel_samples.size > 0:
            diff = v.pixel_samples.astype(np.float32) - med_fg_bgr[None, :]
            m45 = float(np.mean(np.linalg.norm(diff, axis=-1) <= 45.0))
        else:
            m45 = 0.0

        fg_dist = float(np.linalg.norm(box_fg.astype(np.float32) - med_fg_bgr))
        color_match = (m45 >= 0.035 and fg_dist <= 65.0) or (m45 >= 0.08)

        if not color_match:
            if polarity == "light":
                luma_dev = abs(v.p95 - med_p95)
                v_dev = abs(box_v_p95 - med_v_p95)
                max_luma_dev = max(32.0, 0.22 * med_p95)
                max_v_dev = max(36.0, 0.24 * med_v_p95)
                luma_ok = (luma_dev <= max_luma_dev) or (
                    v.p95 >= max(90.0, 0.62 * med_p95) and v_dev <= max_v_dev
                )
            else:
                luma_ok = abs(v.p05 - med_p05) <= max(32.0, 0.22 * (255.0 - med_p05))

            min_grad_ratio = (0.55 if fg_dist <= 65.0 else 0.65) * grad_relax
            crisp_highlight = (
                v.grad95 >= min_grad_ratio * med_grad95
                and v.contrast >= 0.72 * med_con
                and luma_ok
            )
            if not (crisp_highlight or crisp_scaled_match):
                return False

        return True

    def _matches_band(self, feat: BoxFeature | DetBox, band: VerticalBand) -> bool:
        """Return True if ``feat`` matches both geometry and visual profile of ``band``."""
        return self._matches_band_geometry(feat, band) and self._matches_band_visual(feat, band)

    def _select_covered_non_overlapping_bands(
        self, raw_covered: list[tuple[int, VerticalBand]]
    ) -> list[tuple[int, VerticalBand]]:
        """Select mutually non-overlapping covered bands maximizing span & support count."""
        n = len(raw_covered)
        if n < 2:
            return []

        compat = [[True] * n for _ in range(n)]
        for i in range(n):
            bi = raw_covered[i][1]
            iy1 = max(0.0, bi.cy - 0.5 * bi.bh)
            iy2 = min(1.0, bi.cy + 0.5 * bi.bh)
            for j in range(i + 1, n):
                bj = raw_covered[j][1]
                jy1 = max(0.0, bj.cy - 0.5 * bj.bh)
                jy2 = min(1.0, bj.cy + 0.5 * bj.bh)
                v_ov = min(iy2, jy2) - max(iy1, jy1)
                if v_ov >= 0.20 * min(bi.bh, bj.bh):
                    compat[i][j] = False
                    compat[j][i] = False

        best_score: tuple[float, int, int] = (-1.0, -1, -1)
        best_subset: list[tuple[int, VerticalBand]] = []
        # raw_covered has at most _MAX_TOTAL_BANDS (4) elements
        for mask in range(1, 1 << n):
            chosen = [idx for idx in range(n) if mask & (1 << idx)]
            if len(chosen) < 2:
                continue
            if any(
                not compat[chosen[a]][chosen[b]]
                for a in range(len(chosen))
                for b in range(a + 1, len(chosen))
            ):
                continue
            span = sum(raw_covered[idx][1].bh for idx in chosen)
            counts = sum(raw_covered[idx][1].count for idx in chosen)
            score = (round(span, 4), len(chosen), counts)
            if score > best_score:
                best_score = score
                best_subset = [raw_covered[idx] for idx in chosen]

        best_subset.sort(key=lambda item: item[1].cy)
        return best_subset

    def _split_multiband_merged_box(
        self,
        b: DetBox,
        already_matched: list[tuple[int, DetBox]],
        roi_height: int | None = None,
    ) -> list[tuple[int, DetBox]]:
        """Split an unmatched vertical box spanning >=2 fitted bands into per-band sub-boxes."""
        if len(self.bands) < 2 or b.angle_deg > _box_angle_limit(b, 7.0):
            return []

        max_band_bh = max(band.bh for band in self.bands)
        raw_covered: list[tuple[int, VerticalBand]] = []
        for idx, band in enumerate(self.bands):
            if band.bh < 0.35 * max_band_bh:
                continue
            if not (b.y1 <= band.cy <= b.y2):
                continue
            band_y1 = max(0.0, band.cy - 0.5 * band.bh)
            band_y2 = min(1.0, band.cy + 0.5 * band.bh)
            v_ov = min(b.y2, band_y2) - max(b.y1, band_y1)
            if v_ov >= 0.55 * band.bh:
                raw_covered.append((idx, band))

        covered = self._select_covered_non_overlapping_bands(raw_covered)
        if len(covered) < 2:
            return []

        union_y1 = min(max(0.0, band.cy - 0.5 * band.bh) for _, band in covered)
        union_y2 = max(min(1.0, band.cy + 0.5 * band.bh) for _, band in covered)
        if b.bh > 1.35 * max(1e-4, union_y2 - union_y1):
            return []

        covered_indices = {idx for idx, _ in covered}
        for m_band, other in already_matched:
            if m_band in covered_indices:
                h_ov = min(b.x2, other.x2) - max(b.x1, other.x1)
                if h_ov >= 0.30 * min(b.bw, other.bw):
                    return []

        if not any(
            self._matches_band_visual(b, band, grad_relax=0.80)
            for _, band in covered
        ):
            return []

        splits: list[float] = []
        for k in range(len(covered) - 1):
            b_u = covered[k][1]
            b_l = covered[k + 1][1]
            split_y = (b_u.cy * b_l.bh + b_l.cy * b_u.bh) / max(1e-6, b_u.bh + b_l.bh)
            lo_lim = b_u.cy + 0.05 * b_u.bh
            hi_lim = b_l.cy - 0.05 * b_l.bh
            if lo_lim < hi_lim:
                split_y = max(lo_lim, min(hi_lim, split_y))
            splits.append(split_y)

        px1 = float(np.min(b.box[:, 0]))
        px2 = float(np.max(b.box[:, 0]))
        if roi_height is not None and roi_height > 0:
            rh = float(roi_height)
        else:
            px_h = float(np.max(b.box[:, 1]) - np.min(b.box[:, 1]))
            rh = (px_h / max(1e-4, b.bh)) if px_h > 0.0 else 100.0

        sub_boxes: list[tuple[int, DetBox]] = []
        for k, (band_idx, band) in enumerate(covered):
            sub_y1 = max(b.y1, band.cy - 0.65 * band.bh) if k == 0 else splits[k - 1]
            sub_y2 = (
                min(b.y2, band.cy + 0.65 * band.bh)
                if k == len(covered) - 1
                else splits[k]
            )
            sub_y1 = max(0.0, min(1.0, sub_y1))
            sub_y2 = max(0.0, min(1.0, sub_y2))
            if (sub_y2 - sub_y1) <= 1e-3:
                return []
            sub_quad = np.array(
                [
                    [px1, sub_y1 * rh],
                    [px2, sub_y1 * rh],
                    [px2, sub_y2 * rh],
                    [px1, sub_y2 * rh],
                ],
                dtype=np.float32,
            )
            sub_boxes.append(
                (
                    band_idx,
                    DetBox(
                        box=sub_quad,
                        x1=b.x1,
                        y1=sub_y1,
                        x2=b.x2,
                        y2=sub_y2,
                        cx=b.cx,
                        cy=0.5 * (sub_y1 + sub_y2),
                        bh=max(1e-4, sub_y2 - sub_y1),
                        bw=b.bw,
                        angle_deg=0.0,
                        visual=b.visual,
                    ),
                )
            )
        return sub_boxes

    def match_band_index(self, feat: BoxFeature | DetBox) -> int | None:
        """Return best-matching VerticalBand index, or None when geometry/visuals fail."""
        if feat.angle_deg > _box_angle_limit(feat, 7.0):
            return None

        best_idx: int | None = None
        best_dist = float("inf")
        for idx, band in enumerate(self.bands):
            if self._matches_band(feat, band):
                dist = abs(feat.cy - band.cy)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
        return best_idx

    def matches_box(self, feat: BoxFeature | DetBox) -> bool:
        """Return True if box geometry, crispness, and color signature match burnt-in subtitles."""
        return self.match_band_index(feat) is not None

    def _align_filter_lines(
        self, candidates: list[tuple[int, BoxFeature | DetBox]]
    ) -> list[list[tuple[float, float, float, float, tuple[int, BoxFeature | DetBox]]]]:
        """Group band-matched boxes into visual lines and apply line-level alignment & rescue."""
        if not candidates:
            return []

        items: list[tuple[float, float, float, float, tuple[int, BoxFeature | DetBox]]] = []
        for band_idx, b in candidates:
            px1 = float(np.min(b.box[:, 0]))
            px2 = float(np.max(b.box[:, 0]))
            py1 = float(np.min(b.box[:, 1]))
            py2 = float(np.max(b.box[:, 1]))
            items.append((px1, py1, px2, py2, (band_idx, b)))

        kept_lines: list[
            list[tuple[float, float, float, float, tuple[int, BoxFeature | DetBox]]]
        ] = []
        for line in group_items_into_lines(items):
            # Split into contiguous horizontal clusters whenever empty gap > 8% of ROI width
            # so a distant corner watermark on the same row is checked independently
            clusters: list[
                list[tuple[float, float, float, float, tuple[int, BoxFeature | DetBox]]]
            ] = []
            for it in line:
                if not clusters:
                    clusters.append([it])
                    continue
                prev_x2 = max(x[4][1].x2 for x in clusters[-1])
                if (it[4][1].x1 - prev_x2) > 0.08:
                    clusters.append([it])
                else:
                    clusters[-1].append(it)

            kept_items: list[
                tuple[float, float, float, float, tuple[int, BoxFeature | DetBox]]
            ] = []
            for cluster in clusters:
                seg_nx1 = min(it[4][1].x1 for it in cluster)
                seg_nx2 = max(it[4][1].x2 for it in cluster)
                seg_cx = 0.5 * (seg_nx1 + seg_nx2)

                if self.align_mode == "center":
                    if abs(seg_cx - self.align_anchor) > self.align_tol:
                        continue
                elif self.align_mode == "left":
                    if abs(seg_nx1 - self.align_anchor) > self.align_tol:
                        continue
                elif self.align_mode == "right":
                    if abs(seg_nx2 - self.align_anchor) > self.align_tol:
                        continue
                kept_items.extend(cluster)

            # Rescue wide-spaced centered lines (e.g. dual-speaker or wide spaces)
            if self.align_mode == "center" and not kept_items and len(clusters) >= 2:
                line_nx1 = min(it[4][1].x1 for it in line)
                line_nx2 = max(it[4][1].x2 for it in line)
                line_cx = 0.5 * (line_nx1 + line_nx2)
                max_gap = max(
                    min(x[4][1].x1 for x in clusters[k])
                    - max(x[4][1].x2 for x in clusters[k - 1])
                    for k in range(1, len(clusters))
                )
                if (
                    abs(line_cx - self.align_anchor) <= self.align_tol
                    and max_gap <= 0.35
                ):
                    kept_items = list(line)

            if kept_items:
                kept_lines.append(kept_items)
        return kept_lines

    def filter_det_boxes(
        self, boxes: list[DetBox], roi_height: int | None = None
    ) -> dict[int, list[DetBox]]:
        """Filter pre-Rec DetBoxes against bands + alignment and return boxes grouped by band_idx."""
        candidates: list[tuple[int, BoxFeature | DetBox]] = []
        matched_single: list[tuple[int, DetBox]] = []
        unmatched: list[DetBox] = []
        for b in boxes:
            band_idx = self.match_band_index(b)
            if band_idx is not None:
                candidates.append((band_idx, b))
                matched_single.append((band_idx, b))
            else:
                unmatched.append(b)
        for b in unmatched:
            split_subs = self._split_multiband_merged_box(
                b, matched_single, roi_height=roi_height
            )
            if split_subs:
                candidates.extend(split_subs)
                matched_single.extend(split_subs)
        kept_pairs: list[tuple[int, DetBox]] = []
        for line in self._align_filter_lines(candidates):
            for _, _, _, _, (band_idx, b) in line:
                assert isinstance(b, DetBox)
                kept_pairs.append((band_idx, b))

        # Suppress small furigana ruby sitting directly above a taller matched kanji box
        grouped: dict[int, list[DetBox]] = {}
        for band_idx, b in kept_pairs:
            is_ruby = any(
                b is not other
                and b.bh < 0.60 * other.bh
                and -0.04 <= (other.y1 - b.y2) < 0.50 * other.bh
                and min(b.x2, other.x2) > max(b.x1, other.x1)
                for _, other in kept_pairs
            )
            if not is_ruby:
                grouped.setdefault(band_idx, []).append(b)
        return grouped

    def filter_frame_boxes(
        self, feats: list[BoxFeature], min_confidence: float
    ) -> tuple[str, float]:
        """Filter frame boxes against profile, check line alignment, and join reading text."""
        effective_min_conf = profile_matched_min_confidence(min_confidence)
        candidates: list[tuple[int, BoxFeature | DetBox]] = []
        for f in feats:
            if f.confidence < effective_min_conf:
                continue
            band_idx = self.match_band_index(f)
            if band_idx is not None:
                candidates.append((band_idx, f))
        if not candidates:
            return "", 0.0

        rendered_lines: list[str] = []
        confs: list[float] = []
        for line in self._align_filter_lines(candidates):
            segs: list[tuple[float, float, float, str]] = []
            line_confs: list[float] = []
            for px1, py1, px2, py2, (_, f) in line:
                assert isinstance(f, BoxFeature)
                segs.append((px1, px2, max(1.0, py2 - py1), f.text))
                line_confs.append(f.confidence)
            line_text = join_same_line_segments(segs)
            if line_text:
                rendered_lines.append(line_text)
                confs.extend(line_confs)

        if not rendered_lines:
            return "", 0.0

        mean_conf = float(sum(confs) / len(confs))
        if mean_conf < effective_min_conf:
            return "", 0.0
        return "\n".join(rendered_lines), mean_conf


def _dedup_unique_frames(frame_box_lists: list[list[_T]]) -> list[list[_T]]:
    """Drop empty frames and consecutive identical frame-list references."""
    unique_frames: list[list[_T]] = []
    prev_fb: list[_T] | None = None
    for fb in frame_box_lists:
        if not fb:
            continue
        if prev_fb is not None and fb is prev_fb:
            continue
        unique_frames.append(fb)
        prev_fb = fb
    return unique_frames


def _select_alignment_from_extents(
    line_extents: list[tuple[float, float, float]],
) -> tuple[str, float, float]:
    """Infer align_mode, align_anchor, and align_tol from deduplicated line extents."""
    if len(line_extents) < 4:
        return "free", 0.5, 1.0

    line_cxs = [e[0] for e in line_extents]
    line_x1s = [e[1] for e in line_extents]
    line_x2s = [e[2] for e in line_extents]

    iqr_cx = float(np.percentile(line_cxs, 75) - np.percentile(line_cxs, 25))
    iqr_x1 = float(np.percentile(line_x1s, 75) - np.percentile(line_x1s, 25))
    iqr_x2 = float(np.percentile(line_x2s, 75) - np.percentile(line_x2s, 25))
    med_cx = float(np.median(line_cxs))
    med_x1 = float(np.median(line_x1s))
    med_x2 = float(np.median(line_x2s))

    align_candidates: list[tuple[str, float, float]] = []
    if iqr_cx <= 0.06:
        align_candidates.append(("center", iqr_cx, med_cx))
    if iqr_x1 <= 0.05:
        align_candidates.append(("left", iqr_x1, med_x1))
    if iqr_x2 <= 0.05:
        align_candidates.append(("right", iqr_x2, med_x2))

    if not align_candidates:
        return "free", 0.5, 1.0

    best_mode, best_iqr, best_anchor = min(align_candidates, key=lambda item: item[1])
    if (
        best_mode != "center"
        and iqr_cx <= 0.06
        and abs(med_cx - 0.5) <= 0.12
        and iqr_cx <= best_iqr + 0.005
    ):
        best_mode, best_iqr, best_anchor = "center", iqr_cx, med_cx
    return best_mode, best_anchor, max(0.09, 4.0 * best_iqr)


def _passes_band_visual_gate(
    b: BoxFeature | DetBox,
    polarity: str,
    med_p95: float,
    med_p05: float,
    med_v_p95: float,
    med_con: float,
    med_grad95: float,
    *,
    med_sharpness: float | None = None,
    strict_wrap: bool = False,
) -> bool:
    """Check whether a candidate secondary/wrapped box satisfies primary visual quality."""
    min_con = max(35.0, 0.55 * med_con) if strict_wrap else max(32.0, 0.38 * med_con)
    min_grad = 0.55 * med_grad95 if strict_wrap else 0.38 * med_grad95
    eff_med_sharpness = (
        med_sharpness
        if (med_sharpness is not None and med_sharpness > 0.0)
        else (med_grad95 / max(1.0, med_con) if med_con > 1.0 else 0.0)
    )
    min_sharp = (0.60 if strict_wrap else 0.48) * eff_med_sharpness
    if b.visual.contrast < min_con:
        return False
    if b.visual.grad95 < min_grad and _effective_sharpness(b.visual) < min_sharp:
        return False

    if polarity == "light":
        if strict_wrap:
            gray_ok = b.visual.p95 >= med_p95 - max(35.0, 0.28 * med_p95)
            v_ok = (
                _effective_v_p95(b.visual) >= med_v_p95 - max(35.0, 0.25 * med_v_p95)
                and b.visual.p95 >= max(85.0, 0.55 * med_p95)
            )
        else:
            gray_ok = b.visual.p95 >= med_p95 - max(40.0, 0.35 * med_p95)
            v_ok = (
                _effective_v_p95(b.visual) >= med_v_p95 - max(40.0, 0.30 * med_v_p95)
                and b.visual.p95 >= max(75.0, 0.45 * med_p95)
            )
        return gray_ok or v_ok

    return b.visual.p05 <= med_p05 + max(35.0, 0.28 * (255.0 - med_p05))


def _split_line_horizontal_clusters(line_boxes: list[_T]) -> list[list[_T]]:
    """Split one line's left-to-right boxes whenever horizontal gap > 8% of ROI width."""
    clusters: list[list[_T]] = []
    for box in line_boxes:
        if not clusters:
            clusters.append([box])
            continue
        prev_x2 = max(x.x2 for x in clusters[-1])  # type: ignore[attr-defined]
        if (box.x1 - prev_x2) > 0.08:  # type: ignore[attr-defined]
            clusters.append([box])
        else:
            clusters[-1].append(box)
    return clusters


def _box_line_extent_matches_alignment(
    boxes: list[BoxFeature] | list[DetBox],
    align_mode: str,
    align_anchor: float,
    align_tol: float,
) -> bool:
    nx1 = min(b.x1 for b in boxes)
    nx2 = max(b.x2 for b in boxes)
    ncx = 0.5 * (nx1 + nx2)
    if align_mode == "center":
        return abs(ncx - align_anchor) <= align_tol
    if align_mode == "left":
        return abs(nx1 - align_anchor) <= align_tol
    if align_mode == "right":
        return abs(nx2 - align_anchor) <= align_tol
    return True


def _aligned_wrap_boxes_in_frame(
    matched_boxes: list[_T],
    align_mode: str,
    align_anchor: float,
    align_tol: float,
) -> list[_T]:
    """Return matched boxes when a frame has >= 2 aligned multi-line wrapped lines."""
    items = [
        (
            float(np.min(b.box[:, 0])),  # type: ignore[attr-defined]
            float(np.min(b.box[:, 1])),  # type: ignore[attr-defined]
            float(np.max(b.box[:, 0])),  # type: ignore[attr-defined]
            float(np.max(b.box[:, 1])),  # type: ignore[attr-defined]
            b,
        )
        for b in matched_boxes
    ]
    aligned_lines: list[list[_T]] = []
    for line in group_items_into_lines(items):
        ln_boxes = [it[4] for it in line]
        if _box_line_extent_matches_alignment(
            ln_boxes, align_mode, align_anchor, align_tol  # type: ignore[arg-type]
        ):
            aligned_lines.append(ln_boxes)
    if len(aligned_lines) < 2:
        return []
    return [b for ln in aligned_lines for b in ln]


def _learn_alignment_from_frames(
    unique_frames: list[list[_T]],
    best_cy: float,
    cluster_key_fn: Callable[[list[_T]], object],
    line_key_fn: Callable[[list[_T]], object],
    min_repeat_hits: int = 1,
) -> tuple[str, float, float]:
    """Learn horizontal alignment mode from primary-band lines while filtering static row logos."""
    prim_frame_lines: list[list[list[tuple[object, list[_T]]]]] = []
    split_cluster_frame_counts: dict[object, int] = {}

    for fb in unique_frames:
        prim_in_frame = [
            b
            for b in fb
            if abs(b.cy - best_cy) <= 0.08 and b.angle_deg <= _box_angle_limit(b, 8.0)  # type: ignore[attr-defined, arg-type]
        ]
        if not prim_in_frame:
            continue
        items = [
            (
                float(np.min(b.box[:, 0])),  # type: ignore[attr-defined]
                float(np.min(b.box[:, 1])),  # type: ignore[attr-defined]
                float(np.max(b.box[:, 0])),  # type: ignore[attr-defined]
                float(np.max(b.box[:, 1])),  # type: ignore[attr-defined]
                b,
            )
            for b in prim_in_frame
        ]
        frame_line_clusters: list[list[tuple[object, list[_T]]]] = []
        seen_split_keys_in_frame: set[object] = set()
        for line in group_items_into_lines(items):
            clusters = _split_line_horizontal_clusters([it[4] for it in line])
            tagged = [(cluster_key_fn(cl), cl) for cl in clusters]
            frame_line_clusters.append(tagged)
            if len(tagged) >= 2:
                for cl_key, _ in tagged:
                    if cl_key is not None and cl_key != "":
                        seen_split_keys_in_frame.add(cl_key)

        for cl_key in seen_split_keys_in_frame:
            split_cluster_frame_counts[cl_key] = (
                split_cluster_frame_counts.get(cl_key, 0) + 1
            )
        prim_frame_lines.append(frame_line_clusters)

    n_prim_frames = len(prim_frame_lines)
    static_thresh = max(3, int(0.35 * n_prim_frames))
    static_keys: set[object] = set()
    for frame_lines in prim_frame_lines:
        for tagged_clusters in frame_lines:
            if len(tagged_clusters) < 2:
                continue
            has_non_static = any(
                split_cluster_frame_counts.get(cl_key, 0) < static_thresh
                for cl_key, _ in tagged_clusters
            )
            if not has_non_static:
                continue
            for cl_key, _ in tagged_clusters:
                if (
                    cl_key is not None
                    and cl_key != ""
                    and split_cluster_frame_counts.get(cl_key, 0) >= static_thresh
                ):
                    static_keys.add(cl_key)

    line_extents_by_key: dict[object, list[tuple[float, float, float]]] = {}
    key_hits: dict[object, int] = {}
    for frame_lines in prim_frame_lines:
        for tagged_clusters in frame_lines:
            if len(tagged_clusters) >= 2:
                kept_clusters = [
                    cl for cl_key, cl in tagged_clusters if cl_key not in static_keys
                ]
            else:
                kept_clusters = [cl for _, cl in tagged_clusters]
            kept_boxes = [b for cl in kept_clusters for b in cl]
            if not kept_boxes:
                continue
            nx1 = min(b.x1 for b in kept_boxes)  # type: ignore[attr-defined]
            nx2 = max(b.x2 for b in kept_boxes)  # type: ignore[attr-defined]
            ncx = 0.5 * (nx1 + nx2)
            lkey = line_key_fn(kept_boxes)
            key_hits[lkey] = key_hits.get(lkey, 0) + 1
            bucket = line_extents_by_key.setdefault(lkey, [])
            if len(bucket) < _MAX_PER_TEXT_SAMPLES:
                bucket.append((ncx, nx1, nx2))

    req_hits = max(1, int(min_repeat_hits))
    if req_hits >= 2:
        stable_keys = [k for k, cnt in key_hits.items() if cnt >= req_hits]
        if len(stable_keys) >= 6:
            flat_extents = [
                ext for k in stable_keys for ext in line_extents_by_key[k]
            ]
            return _select_alignment_from_extents(flat_extents)

    flat_extents = [ext for ext_list in line_extents_by_key.values() for ext in ext_list]
    return _select_alignment_from_extents(flat_extents)


def _greedily_append_bands(
    candidates: list[_T],
    bands: list[VerticalBand],
    *,
    distinct_count_fn: Callable[[list[_T], int], int],
    dedup_fn: Callable[[list[_T]], list[_T]],
    build_band_fn: Callable[[list[_T]], VerticalBand],
    weight_by_height: bool = False,
    min_tallest_ratio: float | None = None,
    rate_scale: int = 1,
) -> None:
    """Cluster candidate secondary/wrapped boxes by cy and append valid VerticalBands."""
    scale = max(1, int(rate_scale))
    min_base = 2 * scale
    if len(candidates) < min_base:
        return
    primary_count = bands[0].count if bands else 0
    min_cluster_count = (
        max(min_base, int(0.03 * primary_count))
        if primary_count >= 100 * scale
        else min_base
    )

    cy_bins: dict[int, list[_T]] = {}
    for b in candidates:
        cy_bins.setdefault(int(round(b.cy * 100.0)), []).append(b)  # type: ignore[attr-defined]

    # Score candidate cy bins once, then pop highest non-overlapping bins greedily
    scored_bins: list[tuple[float, int, float]] = []
    for c_bin in sorted(cy_bins):
        cand = c_bin / 100.0
        cand_cluster: list[_T] = []
        for k_bin in range(c_bin - 8, c_bin + 9):
            for b in cy_bins.get(k_bin, ()):
                if abs(b.cy - cand) <= 0.08:  # type: ignore[attr-defined]
                    cand_cluster.append(b)
        if len(cand_cluster) < min_cluster_count or distinct_count_fn(cand_cluster, 2) < 2:
            continue
        deduped = dedup_fn(cand_cluster)
        score = float(len(deduped))
        if weight_by_height and deduped:
            cand_bh = max(0.02, float(np.median([b.bh for b in deduped])))  # type: ignore[attr-defined]
            score *= math.sqrt(max(0.05, cand_bh))
        med_cy = float(np.median([b.cy for b in deduped])) if deduped else cand  # type: ignore[attr-defined]
        center_factor = max(0.25, 1.0 - 0.75 * min(1.0, abs(med_cy - cand) / 0.08))
        score *= center_factor
        scored_bins.append((score, len(cand_cluster), cand))

    scored_bins.sort(key=lambda item: (item[0], item[1]), reverse=True)
    remaining = list(candidates)
    for _, _, best_cy in scored_bins:
        if len(bands) >= _MAX_TOTAL_BANDS or not remaining:
            break
        if any(abs(best_cy - existing.cy) <= 0.08 for existing in bands):
            continue
        init_cluster = [b for b in remaining if abs(b.cy - best_cy) <= 0.08]  # type: ignore[attr-defined]
        if len(init_cluster) < min_cluster_count:
            continue
        center_cy = float(np.median([b.cy for b in init_cluster]))  # type: ignore[attr-defined]
        cluster = [b for b in remaining if abs(b.cy - center_cy) <= 0.08]  # type: ignore[attr-defined]
        if len(cluster) < min_cluster_count or distinct_count_fn(cluster, 2) < 2:
            continue
        cand_band = build_band_fn(cluster)
        if any(
            abs(cand_band.cy - existing.cy)
            <= max(0.08, 0.45 * min(cand_band.bh, existing.bh))
            for existing in bands
        ):
            continue
        if min_tallest_ratio is not None:
            tallest_bh = max(band.bh for band in bands)
            if cand_band.bh < min_tallest_ratio * tallest_bh:
                remaining = [b for b in remaining if abs(b.cy - cand_band.cy) > 0.08]  # type: ignore[attr-defined]
                continue
        bands.append(cand_band)
        prune_rad = max(0.08, 0.45 * cand_band.bh)
        remaining = [b for b in remaining if abs(b.cy - cand_band.cy) > prune_rad]  # type: ignore[attr-defined]


def _fit_profile_core(
    role: RoiRole,
    unique_frames: list[list[_T]],
    *,
    min_boxes: int,
    distinct_count_fn: Callable[[list[_T], int], int],
    dedup_fn: Callable[[list[_T]], list[_T]],
    build_band_fn: Callable[[list[_T]], VerticalBand],
    learn_align_fn: Callable[[list[list[_T]], float], tuple[str, float, float]],
    weight_by_height: bool,
    pass_a_min_bh_ratio: float,
    pass_a_max_bh_fn: Callable[[float], float],
    pass_a_tallest_ratio: float | None,
    rate_scale: int = 1,
) -> SubtitleProfile | None:
    """Shared profile fitting engine for both OCR BoxFeatures and pre-Rec DetBoxes."""
    indexed_boxes = [(f_idx, b) for f_idx, fb in enumerate(unique_frames) for b in fb]
    if len(indexed_boxes) < min_boxes:
        return None

    scale = max(1, int(rate_scale))
    min_primary = (
        _MIN_TOP_NOTE_PRIMARY_BOXES if role == RoiRole.TOP_NOTE else _MIN_PRIMARY_BOXES
    ) * scale
    min_distinct = (
        _MIN_TOP_NOTE_DISTINCT if role == RoiRole.TOP_NOTE else _MIN_PRIMARY_DISTINCT
    )

    # Pre-bin by quantized cy (0.01) so candidate search inspects only nearby bins
    cy_bins: dict[int, list[tuple[int, _T]]] = {}
    for f_idx, b in indexed_boxes:
        if b.angle_deg <= _box_angle_limit(b, 8.0):  # type: ignore[attr-defined, arg-type]
            cy_bins.setdefault(int(round(b.cy * 100.0)), []).append((f_idx, b))  # type: ignore[attr-defined]

    best_cy = float(np.median([b.cy for _, b in indexed_boxes]))  # type: ignore[attr-defined]
    best_score = -1.0
    for c_bin in sorted(cy_bins):
        cand = c_bin / 100.0
        c_pairs: list[tuple[int, _T]] = []
        for k_bin in range(c_bin - 6, c_bin + 7):
            bucket_pairs = cy_bins.get(k_bin)
            if not bucket_pairs:
                continue
            for pair in bucket_pairs:
                if abs(pair[1].cy - cand) <= 0.06:  # type: ignore[attr-defined]
                    c_pairs.append(pair)
        if len(c_pairs) < min_primary:
            continue
        cboxes = [b for _, b in c_pairs]
        distinct_cnt = distinct_count_fn(cboxes, 17)
        if distinct_cnt < min_distinct:
            continue
        cboxes_dedup = dedup_fn(cboxes)
        cand_cxs = [b.cx for b in cboxes_dedup]  # type: ignore[attr-defined]
        cand_x1s = [b.x1 for b in cboxes_dedup]  # type: ignore[attr-defined]
        cand_x2s = [b.x2 for b in cboxes_dedup]  # type: ignore[attr-defined]
        iqr_cx = float(np.percentile(cand_cxs, 75) - np.percentile(cand_cxs, 25))
        iqr_x1 = float(np.percentile(cand_x1s, 75) - np.percentile(cand_x1s, 25))
        iqr_x2 = float(np.percentile(cand_x2s, 75) - np.percentile(cand_x2s, 25))
        coh_bonus = (
            2.0 if (iqr_cx <= 0.06 or iqr_x1 <= 0.05 or iqr_x2 <= 0.05) else 1.0
        )
        med_c = max(1.0, float(np.median([b.visual.contrast for b in cboxes_dedup])))  # type: ignore[attr-defined]
        med_g = max(1.0, float(np.median([b.visual.grad95 for b in cboxes_dedup])))  # type: ignore[attr-defined]
        vis_score = math.sqrt(med_c * med_g)
        if weight_by_height:
            frame_hits = len({f_idx for f_idx, _ in c_pairs})
            cand_bh = max(0.02, float(np.median([b.bh for b in cboxes_dedup])))  # type: ignore[attr-defined]
            eff_count = float(min(len(cboxes_dedup), 2 * frame_hits)) * math.sqrt(
                max(0.05, cand_bh)
            )
        else:
            eff_count = float(len(cboxes_dedup))
        med_cy_cand = float(np.median([b.cy for b in cboxes_dedup]))  # type: ignore[attr-defined]
        center_factor = max(0.25, 1.0 - 0.75 * min(1.0, abs(med_cy_cand - cand) / 0.06))
        score = (
            eff_count
            * (1.0 + 0.4 * min(distinct_cnt, 16))
            * coh_bonus
            * vis_score
            * center_factor
        )
        if score > best_score:
            best_score = score
            best_cy = float(cand)

    if best_score < 0.0:
        return None

    prim = [
        b
        for _, b in indexed_boxes
        if abs(b.cy - best_cy) <= 0.08  # type: ignore[attr-defined]
        and b.angle_deg <= _box_angle_limit(b, 8.0)  # type: ignore[attr-defined, arg-type]
    ]
    if len(prim) < min_primary or distinct_count_fn(prim, min_distinct) < min_distinct:
        return None

    primary_band = build_band_fn(prim)
    med_cy = primary_band.cy
    med_bh = primary_band.bh
    assert primary_band.polarity is not None
    assert primary_band.med_p95 is not None
    assert primary_band.med_p05 is not None
    assert primary_band.med_v_p95 is not None
    assert primary_band.med_con is not None
    assert primary_band.med_grad95 is not None
    assert primary_band.med_sharpness is not None
    assert primary_band.med_fg_bgr is not None
    polarity = primary_band.polarity
    med_p95 = primary_band.med_p95
    med_p05 = primary_band.med_p05
    med_v_p95 = primary_band.med_v_p95
    med_con = primary_band.med_con
    med_grad95 = primary_band.med_grad95
    med_sharpness = primary_band.med_sharpness
    med_fg_bgr = primary_band.med_fg_bgr

    align_mode, align_anchor, align_tol = learn_align_fn(unique_frames, best_cy)
    bands: list[VerticalBand] = [primary_band]

    # Pass A: Co-occurring secondary baselines (bilingual / multi-line cues)
    cooccurring: list[_T] = []
    min_band_sep = max(0.14, 0.45 * med_bh)
    bh_hi = pass_a_max_bh_fn(med_bh)
    for fb in unique_frames:
        prim_in_fb = [
            b
            for b in fb
            if abs(b.cy - best_cy) <= 0.08 and b.angle_deg <= _box_angle_limit(b, 8.0)  # type: ignore[attr-defined, arg-type]
        ]
        if not prim_in_fb:
            continue
        sec_in_fb: list[_T] = []
        for b in fb:
            if abs(b.cy - med_cy) <= min_band_sep:  # type: ignore[attr-defined]
                continue
            if b.angle_deg > _box_angle_limit(b, 6.0):  # type: ignore[attr-defined, arg-type]
                continue
            if not _passes_band_visual_gate(
                b,
                polarity,
                med_p95,
                med_p05,
                med_v_p95,
                med_con,
                med_grad95,
                med_sharpness=med_sharpness,  # type: ignore[arg-type]
            ):
                continue
            if not (pass_a_min_bh_ratio * med_bh <= b.bh <= bh_hi):  # type: ignore[attr-defined]
                continue
            if weight_by_height and any(
                b.bh < 0.60 * p.bh  # type: ignore[attr-defined]
                and -0.04 <= (p.y1 - b.y2) < 0.50 * p.bh  # type: ignore[attr-defined]
                and min(b.x2, p.x2) > max(b.x1, p.x1)  # type: ignore[attr-defined]
                for p in prim_in_fb
            ):
                continue
            sec_in_fb.append(b)
        if sec_in_fb:
            if align_mode == "free":
                cooccurring.extend(sec_in_fb)
            else:
                sec_tol = max(align_tol, 0.12)
                items = [
                    (float(b.x1), float(b.y1), float(b.x2), float(b.y2), b)  # type: ignore[attr-defined]
                    for b in sec_in_fb
                ]
                for line in group_items_into_lines(items):
                    ln_boxes = [it[4] for it in line]
                    if _box_line_extent_matches_alignment(
                        ln_boxes, align_mode, align_anchor, sec_tol  # type: ignore[arg-type]
                    ):
                        cooccurring.extend(ln_boxes)

    _greedily_append_bands(
        cooccurring,
        bands,
        distinct_count_fn=distinct_count_fn,
        dedup_fn=dedup_fn,
        build_band_fn=build_band_fn,
        weight_by_height=weight_by_height,
        min_tallest_ratio=pass_a_tallest_ratio,
        rate_scale=scale,
    )

    # Pass B: Symmetric wrapped multi-line bands when 1-line & 2-line cues alternate vertically
    if len(bands) < _MAX_TOTAL_BANDS:
        wrap_candidates: list[_T] = []
        bh_wrap_hi = max(1.0, 1.35 * med_bh) if med_bh >= 0.65 else 1.35 * med_bh
        for fb in unique_frames:
            has_primary = any(
                abs(b.cy - best_cy) <= 0.08 and b.angle_deg <= _box_angle_limit(b, 8.0)  # type: ignore[attr-defined, arg-type]
                for b in fb
            )
            if has_primary:
                continue
            matched_boxes: list[_T] = []
            for b in fb:
                if b.angle_deg > _box_angle_limit(b, 6.0):  # type: ignore[attr-defined, arg-type]
                    continue
                if not (0.65 * med_bh <= b.bh <= bh_wrap_hi):  # type: ignore[attr-defined]
                    continue
                if not _passes_band_visual_gate(
                    b,  # type: ignore[arg-type]
                    polarity,
                    med_p95,
                    med_p05,
                    med_v_p95,
                    med_con,
                    med_grad95,
                    med_sharpness=med_sharpness,
                    strict_wrap=True,
                ):
                    continue
                if any(abs(b.cy - existing.cy) <= min_band_sep for existing in bands):  # type: ignore[attr-defined]
                    continue
                matched_boxes.append(b)
            if matched_boxes:
                wrap_candidates.extend(
                    _aligned_wrap_boxes_in_frame(
                        matched_boxes, align_mode, align_anchor, align_tol
                    )
                )

        _greedily_append_bands(
            wrap_candidates,
            bands,
            distinct_count_fn=distinct_count_fn,
            dedup_fn=dedup_fn,
            build_band_fn=build_band_fn,
            weight_by_height=False,
            min_tallest_ratio=None,
            rate_scale=scale,
        )

    return SubtitleProfile(
        role=role,
        bands=bands,
        align_mode=align_mode,
        align_anchor=align_anchor,
        align_tol=align_tol,
        polarity=polarity,
        med_p95=med_p95,
        med_p05=med_p05,
        med_con=med_con,
        med_grad95=med_grad95,
        med_fg_bgr=med_fg_bgr,
        med_v_p95=med_v_p95,
        med_sharpness=med_sharpness,
    )


def fit_subtitle_profile(
    role: RoiRole,
    frame_box_lists: list[list[BoxFeature]],
    min_boxes: int = _MIN_PROFILE_BOXES,
) -> SubtitleProfile | None:
    """Fit an adaptive ``SubtitleProfile`` from Stage 1 boxes; return None when data is sparse."""
    unique_frames = _dedup_unique_frames(frame_box_lists)

    def _text_cluster_key(cl: list[BoxFeature]) -> str:
        return _norm_box_text(
            join_same_line_segments(
                [
                    (
                        float(np.min(b.box[:, 0])),
                        float(np.max(b.box[:, 0])),
                        max(1.0, float(np.max(b.box[:, 1]) - np.min(b.box[:, 1]))),
                        b.text,
                    )
                    for b in cl
                ]
            )
        )

    return _fit_profile_core(
        role,
        unique_frames,
        min_boxes=min_boxes,
        distinct_count_fn=lambda boxes, _cap=17: len(
            {_norm_box_text(b.text) for b in boxes}
        ),
        dedup_fn=lambda boxes: _dedup_boxes_by_text(boxes, _MAX_PER_TEXT_SAMPLES),
        build_band_fn=_build_vertical_band,
        learn_align_fn=lambda uframes, cy: _learn_alignment_from_frames(
            uframes,
            cy,
            cluster_key_fn=_text_cluster_key,
            line_key_fn=lambda kboxes: "|".join(_norm_box_text(b.text) for b in kboxes),
        ),
        weight_by_height=False,
        pass_a_min_bh_ratio=0.30,
        pass_a_max_bh_fn=lambda bh: max(1.0, 1.40 * bh) if bh >= 0.65 else 1.45 * bh,
        pass_a_tallest_ratio=None,
    )


# ---------------------------------------------------------------------------
# 4-Dimension Spatio-Temporal Background Filter (Pre-Rec & Post-Rec)
# ---------------------------------------------------------------------------


def _box_spatial_match(
    b: DetBox, rx1: float, ry1: float, rx2: float, ry2: float
) -> bool:
    """Return True when ``b`` sits in the same fixed spatial zone as ``(rx1, ry1, rx2, ry2)``."""
    ix1 = max(b.x1, rx1)
    iy1 = max(b.y1, ry1)
    ix2 = min(b.x2, rx2)
    iy2 = min(b.y2, ry2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    box_area = max(1e-8, b.bw * b.bh)
    reg_area = max(1e-8, (rx2 - rx1) * (ry2 - ry1))
    iou = inter / max(1e-8, box_area + reg_area - inter)
    if iou >= 0.45:
        return True
    rcx = 0.5 * (rx1 + rx2)
    rcy = 0.5 * (ry1 + ry2)
    rbw = max(1e-4, rx2 - rx1)
    rbh = max(1e-4, ry2 - ry1)
    return (
        abs(b.cx - rcx) <= 0.03
        and abs(b.cy - rcy) <= 0.025
        and 0.65 <= (b.bw / rbw) <= 1.54
        and 0.65 <= (b.bh / rbh) <= 1.54
    )


def _estimate_sample_rate_scale(timestamps: list[float] | None) -> int:
    """Return integer frame-rate scale factor vs 5 fps baseline (1 at <=5 fps, 2 at 10 fps)."""
    if not timestamps or len(timestamps) < 2:
        return 1
    pos_dts = [
        float(timestamps[i + 1]) - float(timestamps[i])
        for i in range(len(timestamps) - 1)
        if float(timestamps[i + 1]) > float(timestamps[i])
    ]
    if not pos_dts:
        return 1
    step_est = float(np.median(pos_dts))
    return max(1, int(round(0.20 / step_est))) if 0.0 < step_est < 0.15 else 1


def filter_moving_scene_boxes(
    frame_boxes: list[list[DetBox]],
    timestamps: list[float],
) -> list[list[DetBox]]:
    """Dim 1: Drop tracks drifting monotonically across >= 2 transitions while keeping stationary cues."""
    if not frame_boxes:
        return []

    n_frames = len(frame_boxes)
    ts = [
        float(timestamps[i]) if i < len(timestamps) else float(i) * 0.2
        for i in range(n_frames)
    ]
    rate_scale = _estimate_sample_rate_scale(ts)
    vel_thresh = 0.005 / float(rate_scale)

    # Each active track stores (last_frame_idx, [(frame_idx, box_idx, DetBox), ...])
    active_tracks: list[tuple[int, list[tuple[int, int, DetBox]]]] = []
    finished_tracks: list[list[tuple[int, int, DetBox]]] = []

    for f_idx, boxes in enumerate(frame_boxes):
        still_active: list[tuple[int, list[tuple[int, int, DetBox]]]] = []
        for last_f, nodes in active_tracks:
            gap = f_idx - last_f
            if gap <= rate_scale or (gap <= 2 * rate_scale and abs(ts[f_idx] - ts[last_f]) <= 0.6):
                still_active.append((last_f, nodes))
            else:
                finished_tracks.append(nodes)
        active_tracks = still_active

        if not boxes:
            continue

        edges: list[tuple[float, int, int]] = []
        for t_pos, (last_f, nodes) in enumerate(active_tracks):
            prev_box = nodes[-1][2]
            cur_gap = max(1, f_idx - last_f)
            has_vel = len(nodes) >= 2
            pdx = prev_box.cx - nodes[-2][2].cx if has_vel else 0.0
            pdy = prev_box.cy - nodes[-2][2].cy if has_vel else 0.0
            prev_gap = max(1, last_f - nodes[-2][0]) if has_vel else 1
            for b_idx, cur in enumerate(boxes):
                bh_ratio = cur.bh / max(1e-4, prev_box.bh)
                bw_ratio = cur.bw / max(1e-4, prev_box.bw)
                if not (0.55 <= bw_ratio <= 1.82):
                    continue
                dx = cur.cx - prev_box.cx
                dy = cur.cy - prev_box.cy
                vert_col_aligned = (
                    abs(dx) <= 0.025
                    and abs(cur.x1 - prev_box.x1) <= 0.025
                    and abs(cur.x2 - prev_box.x2) <= 0.025
                    and 0.75 <= bw_ratio <= 1.33
                )
                edge_clipped = (
                    prev_box.y1 <= 0.04
                    or prev_box.y2 >= 0.96
                    or cur.y1 <= 0.04
                    or cur.y2 >= 0.96
                )
                bh_ok = (0.65 <= bh_ratio <= 1.54) or (
                    edge_clipped and vert_col_aligned and 0.18 <= bh_ratio <= 5.5
                )
                if not bh_ok:
                    continue
                if abs(dy) > max(0.10, 1.5 * max(prev_box.bh, cur.bh)) or abs(dx) > 0.25:
                    continue
                dist = math.hypot(dx, dy)
                max_dist = 0.60 if (vert_col_aligned and cur_gap == 1) else 0.25
                if dist > max_dist:
                    continue
                if has_vel and math.hypot(pdx, pdy) >= vel_thresh:
                    scale_g = float(cur_gap) / float(prev_gap)
                    pred_dist = math.hypot(
                        cur.cx - (prev_box.cx + pdx * scale_g),
                        cur.cy - (prev_box.cy + pdy * scale_g),
                    )
                    cost = min(dist, 0.7 * dist + 0.5 * pred_dist)
                else:
                    cost = dist
                if cur_gap > 1:
                    cost += 0.05 * float(cur_gap - 1)
                if prev_box.visual.edge_hash != 0 and cur.visual.edge_hash != 0:
                    cost += 0.002 * edge_hash_distance(
                        prev_box.visual.edge_hash, cur.visual.edge_hash
                    )
                edges.append((cost, t_pos, b_idx))

        edges.sort(key=lambda e: e[0])
        used_tracks: set[int] = set()
        used_boxes: set[int] = set()
        for _, t_pos, b_idx in edges:
            if t_pos in used_tracks or b_idx in used_boxes:
                continue
            used_tracks.add(t_pos)
            used_boxes.add(b_idx)
            _, nodes = active_tracks[t_pos]
            nodes.append((f_idx, b_idx, boxes[b_idx]))
            active_tracks[t_pos] = (f_idx, nodes)

        for b_idx, cur in enumerate(boxes):
            if b_idx not in used_boxes:
                active_tracks.append((f_idx, [(f_idx, b_idx, cur)]))

    all_tracks = finished_tracks + [nodes for _, nodes in active_tracks]
    drop_keys: set[tuple[int, int]] = set()
    vert_drop_by_frame: dict[int, list[tuple[DetBox, int]]] = {}
    seen_vert_keys: set[tuple[int, int]] = set()
    stationary_keys: set[tuple[int, int]] = set()

    def _scan_track_run(
        nodes: list[tuple[int, int, DetBox]],
        indices: list[int],
        stride_scale: float,
    ) -> None:
        if len(indices) < 3:
            return
        m = len(indices) - 1
        vxs: list[float] = []
        vys: list[float] = []
        steps: list[float] = []
        per_frame_steps: list[float] = []
        for k in range(m):
            orig_a = indices[k]
            orig_b = indices[k + 1]
            f_a, _, ba = nodes[orig_a]
            f_b, _, bb = nodes[orig_b]
            vx = bb.cx - ba.cx
            vy = bb.cy - ba.cy
            st = math.hypot(vx, vy)
            if stride_scale == 1.0:
                fgap = max(1, f_b - f_a)
                per_frame_steps.append(st / float(fgap))
            else:
                dt = ts[f_b] - ts[f_a]
                eff_units = (
                    max(0.5, dt / 0.20)
                    if dt > 1e-6
                    else max(1.0, float(f_b - f_a) / stride_scale)
                )
                per_frame_steps.append(st / eff_units)
            vxs.append(vx)
            vys.append(vy)
            steps.append(st)

        # Scan maximal contiguous monotonic drifting runs
        k = 0
        while k < m:
            if per_frame_steps[k] < 0.005 - 1e-6:
                k += 1
                continue
            end_k = k + 1
            while end_k < m and per_frame_steps[end_k] >= 0.005 - 1e-6:
                denom = steps[end_k] * steps[end_k - 1]
                if denom <= 1e-12:
                    break
                cos_adj = (vxs[end_k] * vxs[end_k - 1] + vys[end_k] * vys[end_k - 1]) / denom
                if cos_adj < 0.5:
                    break
                end_k += 1

            # Run covers transitions [k .. end_k - 1], i.e., sampled nodes [k .. end_k]
            if end_k - k >= 2:
                b_start = nodes[indices[k]][2]
                b_end = nodes[indices[end_k]][2]
                dx_c = abs(b_end.cx - b_start.cx)
                dy_c = abs(b_end.cy - b_start.cy)
                disp = math.hypot(dx_c, dy_c)
                dx1 = abs(b_end.x1 - b_start.x1)
                dx2 = abs(b_end.x2 - b_start.x2)
                avg_bh = 0.5 * (b_start.bh + b_end.bh)
                is_pinned_expansion = (
                    dy_c < 0.005 and (dx1 < 0.004 or dx2 < 0.004) and max(dx1, dx2) > 0.02
                )
                # Subtitle ROIs are wide strips (~10:1 aspect), so normalized vertical
                # displacement of 0.025 on a tall subtitle box (bh ~ 0.42) is only ~6%
                # of box height (a few pixels of DBNet edge jitter). Scale strictly with
                # box height (no fixed floor) so smaller vertically scrolling credits
                # (bh ~ 0.24, dy_c ~ 0.03-0.06) are still rejected.
                is_vertical_box_jitter = dx_c < 0.015 and dy_c < 0.10 * avg_bh
                if (
                    disp >= 0.025 - 1e-6
                    and not is_pinned_expansion
                    and not is_vertical_box_jitter
                ):
                    # Preserve preceding stationary subtitle frames if a moving sign crossed over
                    drop_start = (
                        k + 1
                        if (k >= 2 and all(per_frame_steps[j] < 0.005 - 1e-6 for j in range(k)))
                        else k
                    )
                    sign_vy = 1 if (b_end.cy - b_start.cy) > 0.0 else -1
                    is_vert_dom = dy_c >= max(0.025 - 1e-6, 2.0 * dx_c)
                    orig_lo = indices[drop_start]
                    orig_hi = indices[end_k]
                    for idx in range(orig_lo, orig_hi + 1):
                        key = (nodes[idx][0], nodes[idx][1])
                        drop_keys.add(key)
                        if is_vert_dom and key not in seen_vert_keys:
                            seen_vert_keys.add(key)
                            vert_drop_by_frame.setdefault(key[0], []).append(
                                (nodes[idx][2], sign_vy)
                            )
            k = end_k

    min_stationary_nodes = 2 * rate_scale + 1
    for nodes in all_tracks:
        if len(nodes) < 3:
            continue
        _scan_track_run(nodes, list(range(len(nodes))), 1.0)
        if rate_scale > 1:
            for phase in range(rate_scale):
                _scan_track_run(
                    nodes, list(range(phase, len(nodes), rate_scale)), float(rate_scale)
                )
        if len(nodes) >= min_stationary_nodes:
            for f_i, b_i, _ in nodes:
                if (f_i, b_i) not in drop_keys:
                    stationary_keys.add((f_i, b_i))

    # Same-row co-motion propagation: drop non-stationary 1-2 frame fragments sharing a row
    # with >= 2 same-direction vertically drifting boxes (e.g., merged credit-roll columns).
    for f_idx, v_drops in vert_drop_by_frame.items():
        if len(v_drops) < 2:
            continue
        boxes = frame_boxes[f_idx]
        for b_idx, b in enumerate(boxes):
            key = (f_idx, b_idx)
            if key in drop_keys or key in stationary_keys:
                continue
            pos_matches = 0
            neg_matches = 0
            b_h = max(1e-4, b.bh)
            for db, sgn in v_drops:
                y_inter = min(b.y2, db.y2) - max(b.y1, db.y1)
                if y_inter <= 0.0:
                    continue
                y_union = max(b.y2, db.y2) - min(b.y1, db.y1)
                if (y_inter / max(1e-6, y_union)) < 0.50:
                    continue
                bh_ratio = b_h / max(1e-4, db.bh)
                if not (0.60 <= bh_ratio <= 1.67):
                    continue
                if sgn > 0:
                    pos_matches += 1
                else:
                    neg_matches += 1
                if pos_matches >= 2 or neg_matches >= 2:
                    drop_keys.add(key)
                    break

    return [
        [b for b_idx, b in enumerate(boxes) if (f_idx, b_idx) not in drop_keys]
        for f_idx, boxes in enumerate(frame_boxes)
    ]


def detect_static_watermark_zones(
    frame_boxes: list[list[DetBox]],
    timestamps: list[float],
    min_duration_sec: float = 20.0,
    min_coverage: float = 0.35,
    min_frames: int = 40,
) -> list[tuple[float, float, float, float]]:
    """Dim 2: Find fixed regions whose edge_hash stays near-identical over long runs/coverage."""
    if not frame_boxes:
        return []

    n_frames = len(frame_boxes)
    ts = [
        float(timestamps[i]) if i < len(timestamps) else float(i) * 0.2
        for i in range(n_frames)
    ]
    rate_scale = _estimate_sample_rate_scale(ts)
    vel_thresh = 0.005 / float(rate_scale)
    min_frames_eff = max(1, int(min_frames) * rate_scale)
    pos_dts = [ts[i + 1] - ts[i] for i in range(n_frames - 1) if ts[i + 1] > ts[i]]
    step_est = float(np.median(pos_dts)) if pos_dts else 0.0
    active_frames = sum(1 for fb in frame_boxes if fb)
    if active_frames == 0:
        return []

    # Group boxes across frames into fixed spatial regions indexed by 25x25 grid
    regions: list[tuple[float, float, float, float, list[tuple[int, DetBox]]]] = []
    region_grid: dict[tuple[int, int], list[int]] = {}
    for f_idx, boxes in enumerate(frame_boxes):
        for b in boxes:
            gx = int(b.cx * 25.0)
            gy = int(b.cy * 25.0)
            matched_idx = -1
            for nx in (gx - 1, gx, gx + 1):
                for ny in (gy - 1, gy, gy + 1):
                    cell = region_grid.get((nx, ny))
                    if not cell:
                        continue
                    for r_idx in cell:
                        rx1, ry1, rx2, ry2, _ = regions[r_idx]
                        if _box_spatial_match(b, rx1, ry1, rx2, ry2):
                            matched_idx = r_idx
                            break
                    if matched_idx >= 0:
                        break
                if matched_idx >= 0:
                    break
            if matched_idx >= 0:
                regions[matched_idx][4].append((f_idx, b))
            else:
                new_idx = len(regions)
                regions.append((b.x1, b.y1, b.x2, b.y2, [(f_idx, b)]))
                cell = region_grid.setdefault((gx, gy), [])
                cell.append(new_idx)
                if len(cell) > 12:
                    region_grid[(gx, gy)] = [
                        ri
                        for ri in cell
                        if len(regions[ri][4]) >= 2 or (f_idx - regions[ri][4][-1][0]) <= 300 * rate_scale
                    ]

    zones: list[tuple[float, float, float, float]] = []
    for _, _, _, _, reg_items in regions:
        if len(reg_items) < 5:
            continue

        distinct_frames_in_region = len({f_idx for f_idx, _ in reg_items})
        min_sig_hits = (
            2
            if distinct_frames_in_region < 150 * rate_scale
            else max(2, int(0.02 * distinct_frames_in_region))
        )

        # Cluster appearances by edge_hash_distance <= 8, breaking early on >= 3 dialogue clusters
        clusters: list[tuple[int, dict[int, DetBox]]] = []
        exact_to_cluster: dict[int, int] = {}
        too_diverse = False
        for f_idx, b in reg_items:
            h = int(b.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF
            c_idx = exact_to_cluster.get(h, -1)
            if c_idx < 0:
                for idx, (rep_hash, _) in enumerate(clusters):
                    if edge_hash_distance(h, rep_hash) <= _EDGE_HASH_STATIC_DIST:
                        c_idx = idx
                        exact_to_cluster[h] = idx
                        break
            if c_idx >= 0:
                clusters[c_idx][1].setdefault(f_idx, b)
            else:
                exact_to_cluster[h] = len(clusters)
                clusters.append((h, {f_idx: b}))
                if len(clusters) >= 3 and sum(
                    1 for _, fm in clusters if len(fm) >= min_sig_hits
                ) >= 3:
                    too_diverse = True
                    break
            if (
                c_idx >= 0
                and len(clusters[c_idx][1]) == min_sig_hits
                and sum(1 for _, fm in clusters if len(fm) >= min_sig_hits) >= 3
            ):
                too_diverse = True
                break

        if too_diverse or sum(1 for _, fm in clusters if len(fm) >= min_sig_hits) >= 3:
            continue

        dom_hash, dom_f_map = max(clusters, key=lambda c: len(c[1]))
        _ = dom_hash
        dom_frames = sorted(dom_f_map.keys())
        dom_count = len(dom_frames)
        dom_coverage = dom_count / float(active_frames)

        # Longest unbroken run and total covered duration in dominant cluster
        max_run_frames = 0
        max_run_dur = 0.0
        covered_dur = 0.0
        run_start = 0
        for idx in range(len(dom_frames)):
            f_cur = dom_frames[idx]
            if idx == 0 or (f_cur - dom_frames[idx - 1]) > rate_scale:
                run_start = idx
            run_len = idx - run_start + 1
            run_dur = (ts[f_cur] - ts[dom_frames[run_start]]) + step_est
            if run_len > max_run_frames:
                max_run_frames = run_len
            if run_dur > max_run_dur:
                max_run_dur = run_dur
            if f_cur + 1 < n_frames and ts[f_cur + 1] > ts[f_cur]:
                dt = ts[f_cur + 1] - ts[f_cur]
                covered_dur += min(dt, 2.0 * step_est) if step_est > 0.0 else dt
            else:
                covered_dur += step_est

        long_unbroken = max_run_dur >= min_duration_sec and dom_count >= min_frames_eff
        high_coverage = (
            covered_dur >= min_duration_sec
            and dom_coverage >= min_coverage
            and dom_count >= min_frames_eff
        )
        if not (long_unbroken or high_coverage):
            continue

        dom_boxes = list(dom_f_map.values())
        zx1 = float(np.median([b.x1 for b in dom_boxes]))
        zy1 = float(np.median([b.y1 for b in dom_boxes]))
        zx2 = float(np.median([b.x2 for b in dom_boxes]))
        zy2 = float(np.median([b.y2 for b in dom_boxes]))
        zones.append((zx1, zy1, zx2, zy2))

    return zones


def apply_watermark_zones(
    frame_boxes: list[list[DetBox]],
    zones: list[tuple[float, float, float, float]],
) -> list[list[DetBox]]:
    """Remove DetBoxes that mutually match any detected static watermark zone."""
    if not zones:
        return [list(boxes) for boxes in frame_boxes]

    def _in_any_zone(b: DetBox) -> bool:
        box_area = max(1e-8, b.bw * b.bh)
        for zx1, zy1, zx2, zy2 in zones:
            ix1 = max(b.x1, zx1)
            iy1 = max(b.y1, zy1)
            ix2 = min(b.x2, zx2)
            iy2 = min(b.y2, zy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            zone_area = max(1e-8, (zx2 - zx1) * (zy2 - zy1))
            iou = inter / max(1e-8, box_area + zone_area - inter)
            if iou >= 0.50 or ((inter / box_area) >= 0.70 and (inter / zone_area) >= 0.70):
                return True
        return False

    return [[b for b in boxes if not _in_any_zone(b)] for boxes in frame_boxes]


def fit_visual_subtitle_profile(
    role: RoiRole,
    frame_det_boxes: list[list[DetBox]],
    timestamps: list[float] | None = None,
) -> SubtitleProfile | None:
    """Dim 3: Fit a SubtitleProfile from pre-Rec DetBoxes using visual edge_hash diversity."""
    rate_scale = _estimate_sample_rate_scale(timestamps)
    min_repeat_hits = 1 + rate_scale
    unique_frames = _dedup_unique_frames(frame_det_boxes)

    def _learn_visual_align(uframes: list[list[DetBox]], cy: float) -> tuple[str, float, float]:
        prim_frames = [
            fb
            for fb in uframes
            if any(abs(b.cy - cy) <= 0.08 and b.angle_deg <= _box_angle_limit(b, 8.0) for b in fb)
        ]
        max_align_frames = 1500 * rate_scale
        if len(prim_frames) > max_align_frames:
            prim_frames = _sample_bucket_items(prim_frames, max_align_frames)

        vis_sig_anchors: list[tuple[float, int]] = []
        anchor_cx_bins: dict[int, list[int]] = {}
        exact_sig_cache: dict[tuple[int, int], int] = {}

        def _vis_cluster_key(cl: list[DetBox]) -> int:
            cl_cx = 0.5 * (min(b.x1 for b in cl) + max(b.x2 for b in cl))
            rep_box = max(cl, key=lambda b: b.bw)
            cl_h = int(rep_box.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF
            cx_q = int(round(cl_cx * 100.0))
            cached = exact_sig_cache.get((cx_q, cl_h))
            if cached is not None:
                return cached
            cx_bin = int(cl_cx * 15.0)
            for nb in (cx_bin - 1, cx_bin, cx_bin + 1):
                for sig_id in anchor_cx_bins.get(nb, ())[-64:]:
                    a_cx, a_h = vis_sig_anchors[sig_id]
                    if (
                        abs(cl_cx - a_cx) <= 0.06
                        and edge_hash_distance(cl_h, a_h) <= _EDGE_HASH_DISTINCT_DIST
                    ):
                        exact_sig_cache[(cx_q, cl_h)] = sig_id
                        return sig_id
            sig_id = len(vis_sig_anchors)
            vis_sig_anchors.append((cl_cx, cl_h))
            anchor_cx_bins.setdefault(cx_bin, []).append(sig_id)
            exact_sig_cache[(cx_q, cl_h)] = sig_id
            return sig_id

        return _learn_alignment_from_frames(
            prim_frames,
            cy,
            cluster_key_fn=_vis_cluster_key,
            line_key_fn=lambda kboxes: _vis_cluster_key(kboxes),
            min_repeat_hits=min_repeat_hits,
        )

    return _fit_profile_core(
        role,
        unique_frames,
        min_boxes=_MIN_PROFILE_BOXES * rate_scale,
        distinct_count_fn=lambda boxes, cap=17: _count_distinct_visual_clusters(
            boxes, cap=cap, max_hamming=_EDGE_HASH_DISTINCT_DIST
        ),
        dedup_fn=lambda boxes: _dedup_boxes_by_visual(
            boxes, _MAX_PER_TEXT_SAMPLES, min_repeat_hits=min_repeat_hits
        ),
        build_band_fn=lambda boxes: _build_visual_vertical_band(
            boxes, min_repeat_hits=min_repeat_hits
        ),
        learn_align_fn=_learn_visual_align,
        weight_by_height=True,
        pass_a_min_bh_ratio=0.35,
        pass_a_max_bh_fn=lambda bh: max(1.0, 1.40 * bh) if bh >= 0.65 else min(0.85, 1.85 * bh),
        pass_a_tallest_ratio=0.35,
        rate_scale=rate_scale,
    )


def filter_post_rec_watermarks(
    event_specs: list[tuple[tuple[float, float, float, float], str]],
    profile: SubtitleProfile | None = None,
) -> set[int]:
    """Dim 4: Return indices of constant off-anchor corner strings repeating >= 35% (>= 5 times)."""
    n_total = len(event_specs)
    if n_total < 5:
        return set()

    buckets: dict[str, list[int]] = {}
    for idx, (_, text) in enumerate(event_specs):
        norm = _norm_box_text(text)
        if norm:
            buckets.setdefault(norm, []).append(idx)

    drop_indices: set[int] = set()
    min_repeat = max(5, math.ceil(0.35 * n_total))
    has_profile_anchor = profile is not None and profile.align_mode != "free"

    for norm_text, idxs in buckets.items():
        if len(idxs) < min_repeat:
            continue

        other_cxs: list[float] = []
        other_x1s: list[float] = []
        other_x2s: list[float] = []
        other_texts: set[str] = set()
        for j, (bbox, raw_txt) in enumerate(event_specs):
            if j in idxs:
                continue
            other_norm = _norm_box_text(raw_txt)
            if not other_norm or other_norm == norm_text:
                continue
            other_texts.add(other_norm)
            other_x1s.append(bbox[0])
            other_x2s.append(bbox[2])
            other_cxs.append(0.5 * (bbox[0] + bbox[2]))

        if len(other_texts) < 3:
            continue

        other_med_cx = float(np.median(other_cxs)) if other_cxs else 0.5
        other_med_x1 = float(np.median(other_x1s)) if other_x1s else 0.3
        other_med_x2 = float(np.median(other_x2s)) if other_x2s else 0.7
        off_idxs: list[int] = []
        for idx in idxs:
            nx1, _, nx2, _ = event_specs[idx][0]
            cx = 0.5 * (nx1 + nx2)
            if has_profile_anchor and profile is not None:
                if profile.align_mode == "center":
                    is_off = abs(cx - profile.align_anchor) > profile.align_tol
                elif profile.align_mode == "left":
                    is_off = abs(nx1 - profile.align_anchor) > profile.align_tol
                elif profile.align_mode == "right":
                    is_off = abs(nx2 - profile.align_anchor) > profile.align_tol
                else:
                    is_off = False
            else:
                is_corner = cx <= 0.28 or cx >= 0.72
                is_off = (
                    is_corner
                    and abs(cx - other_med_cx) >= 0.15
                    and abs(nx1 - other_med_x1) >= 0.12
                    and abs(nx2 - other_med_x2) >= 0.12
                )
            if is_off:
                off_idxs.append(idx)

        if len(off_idxs) < min_repeat:
            continue

        off_cxs = [0.5 * (event_specs[i][0][0] + event_specs[i][0][2]) for i in off_idxs]
        off_cys = [0.5 * (event_specs[i][0][1] + event_specs[i][0][3]) for i in off_idxs]
        if (max(off_cxs) - min(off_cxs)) <= 0.14 and (max(off_cys) - min(off_cys)) <= 0.14:
            drop_indices.update(off_idxs)

    return drop_indices
