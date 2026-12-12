"""Adaptive subtitle visual/geometric profiling to filter non-dialogue scene text."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TypeVar

import cv2
import numpy as np

from ..models import RoiRole

_T = TypeVar("_T")

_MIN_PROFILE_BOXES = 12
_MIN_PRIMARY_BOXES = 6
_MAX_PIXEL_SAMPLES = 192


def is_cjk_char(ch: str) -> bool:
    """Return True when ``ch`` falls in common CJK / fullwidth Unicode blocks."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0x3040 <= code <= 0x30FF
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

        # Keep tightly abutting CJK boxes contiguous; preserve space when visibly separated
        if is_cjk_char(last_ch) and is_cjk_char(first_ch):
            if gap < 0.15 * avg_h:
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
            if (gap >= 0.12 * avg_h or gap > 4.0) and not out.endswith(" "):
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


def extract_box_visual_stats(
    image_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float
) -> BoxVisualStats:
    """Compute lightweight contrast, canonical sharpness, foreground colors, and samples."""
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
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    p95 = float(np.percentile(gray, 95))
    p05 = float(np.percentile(gray, 5))
    p50 = float(np.percentile(gray, 50))
    contrast = max(0.0, p95 - p05)

    # Canonical height=32 gradient makes sharpness comparable across 720p / 1080p / 4K
    ch, cw = gray.shape[:2]
    rw = max(4, min(1024, int(round(32.0 * cw / max(1, ch)))))
    g_std = cv2.resize(gray, (rw, 32), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g_std, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_std, cv2.CV_32F, 0, 1, ksize=3)
    grad95 = float(np.percentile(np.hypot(gx, gy), 95))

    p85_thresh = float(np.percentile(gray, 85))
    p15_thresh = float(np.percentile(gray, 15))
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

    return BoxVisualStats(
        p95=p95,
        p05=p05,
        p50=p50,
        contrast=contrast,
        grad95=grad95,
        light_fg_bgr=light_fg_bgr,
        dark_fg_bgr=dark_fg_bgr,
        pixel_samples=samples,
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
    pts = np.asarray(box, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4:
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

    return BoxFeature(
        box=pts.copy(),
        text=cleaned,
        confidence=float(confidence),
        x1=nx1,
        y1=ny1,
        x2=nx2,
        y2=ny2,
        cx=0.5 * (nx1 + nx2),
        cy=0.5 * (ny1 + ny2),
        bh=max(1e-4, ny2 - ny1),
        bw=max(1e-4, nx2 - nx1),
        angle_deg=box_angle_deg(pts),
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
    align_mode: str  # "center" | "left" | "free"
    align_anchor: float
    align_tol: float
    polarity: str  # "light" | "dark"
    med_p95: float
    med_p05: float
    med_con: float
    med_grad95: float
    med_fg_bgr: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))

    def _matches_luma(self, visual: BoxVisualStats) -> bool:
        if self.polarity == "light":
            return visual.p95 >= self.med_p95 - max(35.0, 0.28 * self.med_p95)
        return visual.p05 <= self.med_p05 + max(35.0, 0.28 * (255.0 - self.med_p05))

    def matches_box(self, feat: BoxFeature) -> bool:
        """Return True if box geometry, crispness, and color signature match burnt-in subtitles."""
        if feat.angle_deg > 7.0:
            return False

        band_match = False
        for band in self.bands:
            cy_tol = max(0.06, min(0.11, 0.15 * band.bh))
            bh_lo = 0.62 * band.bh
            bh_hi = max(1.0, 1.42 * band.bh) if band.bh >= 0.65 else 1.45 * band.bh
            if abs(feat.cy - band.cy) <= cy_tol and bh_lo <= feat.bh <= bh_hi:
                band_match = True
                break
        if not band_match:
            return False

        v = feat.visual
        if v.contrast < max(32.0, 0.42 * self.med_con):
            return False
        if v.grad95 < 0.34 * self.med_grad95:
            return False
        if not self._matches_luma(v):
            return False

        # Foreground color pixel match ratio against video median subtitle color
        if v.pixel_samples.size > 0:
            diff = v.pixel_samples.astype(np.float32) - self.med_fg_bgr[None, :]
            m45 = float(np.mean(np.linalg.norm(diff, axis=-1) <= 45.0))
        else:
            m45 = 0.0

        if m45 < 0.035:
            luma_dev = (
                abs(v.p95 - self.med_p95)
                if self.polarity == "light"
                else abs(v.p05 - self.med_p05)
            )
            max_luma_dev = max(
                32.0,
                0.22 * (self.med_p95 if self.polarity == "light" else (255.0 - self.med_p05)),
            )
            crisp_highlight = (
                v.grad95 >= 0.65 * self.med_grad95
                and v.contrast >= 0.72 * self.med_con
                and luma_dev <= max_luma_dev
            )
            if not crisp_highlight:
                return False

        return True

    def filter_frame_boxes(
        self, feats: list[BoxFeature], min_confidence: float
    ) -> tuple[str, float]:
        """Filter frame boxes against profile, check line alignment, and join reading text."""
        effective_min_conf = profile_matched_min_confidence(min_confidence)
        candidates = [
            f for f in feats if f.confidence >= effective_min_conf and self.matches_box(f)
        ]
        if not candidates:
            return "", 0.0

        # Use pixel coordinates from underlying quads for line grouping & joining
        items: list[tuple[float, float, float, float, BoxFeature]] = []
        for f in candidates:
            px1 = float(np.min(f.box[:, 0]))
            px2 = float(np.max(f.box[:, 0]))
            py1 = float(np.min(f.box[:, 1]))
            py2 = float(np.max(f.box[:, 1]))
            items.append((px1, py1, px2, py2, f))

        lines = group_items_into_lines(items)
        rendered_lines: list[str] = []
        confs: list[float] = []

        for line in lines:
            # Split into contiguous horizontal clusters whenever empty gap > 8% of ROI width
            # so a distant corner watermark on the same row is checked independently
            clusters: list[list[tuple[float, float, float, float, BoxFeature]]] = []
            for it in line:
                if not clusters:
                    clusters.append([it])
                    continue
                prev_x2 = max(x[4].x2 for x in clusters[-1])
                if (it[4].x1 - prev_x2) > 0.08:
                    clusters.append([it])
                else:
                    clusters[-1].append(it)

            kept_items: list[tuple[float, float, float, float, BoxFeature]] = []
            for cluster in clusters:
                seg_nx1 = min(it[4].x1 for it in cluster)
                seg_nx2 = max(it[4].x2 for it in cluster)
                seg_cx = 0.5 * (seg_nx1 + seg_nx2)

                if self.align_mode == "center":
                    if abs(seg_cx - self.align_anchor) > self.align_tol:
                        continue
                elif self.align_mode == "left":
                    if abs(seg_nx1 - self.align_anchor) > self.align_tol:
                        continue
                kept_items.extend(cluster)

            if not kept_items:
                continue

            line_text = join_same_line_segments(
                [(it[0], it[2], max(1.0, it[3] - it[1]), it[4].text) for it in kept_items]
            )
            if line_text:
                rendered_lines.append(line_text)
                confs.extend(it[4].confidence for it in kept_items)

        if not rendered_lines:
            return "", 0.0

        mean_conf = float(sum(confs) / len(confs))
        if mean_conf < effective_min_conf:
            return "", 0.0
        return "\n".join(rendered_lines), mean_conf


def fit_subtitle_profile(
    role: RoiRole,
    frame_box_lists: list[list[BoxFeature]],
    min_boxes: int = _MIN_PROFILE_BOXES,
) -> SubtitleProfile | None:
    """Fit an adaptive ``SubtitleProfile`` from Stage 1 boxes; return None when data is sparse."""
    all_boxes = [b for fb in frame_box_lists for b in fb]
    if len(all_boxes) < min_boxes:
        return None

    cys = np.array([b.cy for b in all_boxes], dtype=np.float32)
    best_cy = float(np.median(cys))
    best_score = -1.0
    for cand in np.unique(np.round(cys, 2)):
        cboxes = [
            b for b in all_boxes if abs(b.cy - float(cand)) <= 0.06 and b.angle_deg <= 8.0
        ]
        if len(cboxes) < _MIN_PRIMARY_BOXES:
            continue
        distinct_cnt = len({b.text.strip().lower() for b in cboxes})
        cand_cxs = [b.cx for b in cboxes]
        cand_x1s = [b.x1 for b in cboxes]
        iqr_cx = float(np.percentile(cand_cxs, 75) - np.percentile(cand_cxs, 25))
        iqr_x1 = float(np.percentile(cand_x1s, 75) - np.percentile(cand_x1s, 25))
        coh_bonus = 2.0 if (iqr_cx <= 0.06 or iqr_x1 <= 0.05) else 1.0
        med_c = max(1.0, float(np.median([b.visual.contrast for b in cboxes])))
        med_g = max(1.0, float(np.median([b.visual.grad95 for b in cboxes])))
        vis_score = math.sqrt(med_c * med_g)
        score = len(cboxes) * (1.0 + 0.4 * min(distinct_cnt, 12)) * coh_bonus * vis_score
        if score > best_score:
            best_score = score
            best_cy = float(cand)

    if best_score < 0.0:
        return None

    prim = [
        b for b in all_boxes if abs(b.cy - best_cy) <= 0.08 and b.angle_deg <= 8.0
    ]
    if len(prim) < _MIN_PRIMARY_BOXES:
        return None

    med_cy = float(np.median([b.cy for b in prim]))
    med_bh = max(0.02, float(np.median([b.bh for b in prim])))
    med_p95 = float(np.median([b.visual.p95 for b in prim]))
    med_p05 = float(np.median([b.visual.p05 for b in prim]))
    med_p50 = float(np.median([b.visual.p50 for b in prim]))
    med_con = float(np.median([b.visual.contrast for b in prim]))
    med_grad95 = float(np.median([b.visual.grad95 for b in prim]))

    if med_p50 > 185.0 and med_p05 < 90.0:
        polarity = "dark"
        med_fg_bgr = np.median(
            np.stack([b.visual.dark_fg_bgr for b in prim]), axis=0
        ).astype(np.float32)
    else:
        polarity = "light"
        med_fg_bgr = np.median(
            np.stack([b.visual.light_fg_bgr for b in prim]), axis=0
        ).astype(np.float32)

    # Learn horizontal alignment mode from visual lines of primary band (handles split CJK boxes)
    line_cxs: list[float] = []
    line_x1s: list[float] = []
    for fb in frame_box_lists:
        prim_in_frame = [
            b for b in fb if abs(b.cy - best_cy) <= 0.08 and b.angle_deg <= 8.0
        ]
        if not prim_in_frame:
            continue
        items = [
            (
                float(np.min(b.box[:, 0])),
                float(np.min(b.box[:, 1])),
                float(np.max(b.box[:, 0])),
                float(np.max(b.box[:, 1])),
                b,
            )
            for b in prim_in_frame
        ]
        for line in group_items_into_lines(items):
            nx1 = min(it[4].x1 for it in line)
            nx2 = max(it[4].x2 for it in line)
            line_cxs.append(0.5 * (nx1 + nx2))
            line_x1s.append(nx1)

    align_mode = "free"
    align_anchor = 0.5
    align_tol = 1.0
    if len(line_cxs) >= 4:
        iqr_cx = float(np.percentile(line_cxs, 75) - np.percentile(line_cxs, 25))
        iqr_x1 = float(np.percentile(line_x1s, 75) - np.percentile(line_x1s, 25))
        if iqr_cx <= 0.06:
            align_mode = "center"
            align_anchor = float(np.median(line_cxs))
            align_tol = max(0.09, 4.0 * iqr_cx)
        elif iqr_x1 <= 0.05:
            align_mode = "left"
            align_anchor = float(np.median(line_x1s))
            align_tol = max(0.09, 4.0 * iqr_x1)

    bands: list[VerticalBand] = [VerticalBand(cy=med_cy, bh=med_bh, count=len(prim))]

    # Discover co-occurring secondary subtitle baselines (e.g. bilingual / wrapped 2-line cues)
    cooccurring: list[BoxFeature] = []
    min_band_sep = max(0.14, 0.45 * med_bh)
    for fb in frame_box_lists:
        has_primary = any(
            abs(b.cy - best_cy) <= 0.08 and b.angle_deg <= 8.0 for b in fb
        )
        if not has_primary:
            continue
        for b in fb:
            if abs(b.cy - med_cy) <= min_band_sep:
                continue
            if b.angle_deg > 6.0:
                continue
            if b.visual.contrast < max(35.0, 0.45 * med_con):
                continue
            if b.visual.grad95 < 0.45 * med_grad95:
                continue
            if polarity == "light":
                if b.visual.p95 < med_p95 - max(35.0, 0.28 * med_p95):
                    continue
            else:
                if b.visual.p05 > med_p05 + max(35.0, 0.28 * (255.0 - med_p05)):
                    continue
            bh_hi = max(1.0, 1.40 * med_bh) if med_bh >= 0.65 else 1.45 * med_bh
            if not (0.40 * med_bh <= b.bh <= bh_hi):
                continue
            cooccurring.append(b)

    remaining = list(cooccurring)
    for _ in range(2):
        if len(remaining) < 2:
            break
        rem_cys = np.array([b.cy for b in remaining], dtype=np.float32)
        sec_cy = float(rem_cys[0])
        sec_cnt = 0
        for cand in np.unique(np.round(rem_cys, 2)):
            cnt = int(np.sum(np.abs(rem_cys - cand) <= 0.08))
            if cnt > sec_cnt:
                sec_cnt = cnt
                sec_cy = float(cand)
        if sec_cnt < 2:
            break
        cluster = [b for b in remaining if abs(b.cy - sec_cy) <= 0.08]
        bands.append(
            VerticalBand(
                cy=float(np.median([b.cy for b in cluster])),
                bh=max(0.02, float(np.median([b.bh for b in cluster]))),
                count=len(cluster),
            )
        )
        remaining = [b for b in remaining if abs(b.cy - sec_cy) > 0.08]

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
    )
