"""Shared detector geometry and pixel measurements. No subtitle classification."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

_MAX_PIXEL_SAMPLES = 192
_EMPTY_PIXELS = np.empty((0, 3), dtype=np.uint8)
_EMPTY_COLOR = np.zeros(3, dtype=np.float32)
_EMPTY_PIXELS.flags.writeable = _EMPTY_COLOR.flags.writeable = False
_MORPH_K3 = np.ones((3, 3), dtype=np.uint8)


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


def detect_polarity(med_p05: float, med_p50: float, med_p95: float) -> str:
    """Classify dark-text-on-bright-backdrop vs light-text cues."""
    if (
        med_p05 < 90.0
        and med_p50 > 155.0
        and (med_p50 - med_p05) > 1.8 * max(0.0, med_p95 - med_p50)
    ):
        return "dark"
    return "light"


def box_angle_limit(feat: BoxFeature | DetBox, base_limit: float = 7.0) -> float:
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
    image_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float, *, lightweight: bool = False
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
    outline_score = float(0.65 * min(1.0, border_p90 / 255.0) + 0.35 * min(1.0, grad95 / 600.0))

    if lightweight:
        # The dialogue decoder uses registered edges. Only ROI discovery
        # and legacy callers need the box-relative hash and colour samples.
        return BoxVisualStats(
            p95,
            p05,
            p50,
            contrast,
            grad95,
            _EMPTY_COLOR,
            _EMPTY_COLOR,
            _EMPTY_PIXELS,
            outline_score=outline_score,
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

    sample_v_p95 = float(np.percentile(samples.max(axis=1), 95)) if samples.size > 0 else p95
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
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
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

    if nx2 <= nx1 or ny2 <= ny1:
        return None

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
