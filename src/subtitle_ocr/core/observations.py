"""Per-frame measurements. No cue boundaries or transcript decisions are made here."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from .coreml_static import (
    _calc_rec_resized_w,
    downscale_crop_for_rec,
    select_rec_width_bucket,
)
from .measurements import DetBox, build_det_box, extract_box_visual_stats
from .ocr_engine import OcrEngine
from .sampling import thumbnail


@dataclass(slots=True, eq=False)
class Reading:
    box: DetBox
    text: str = ""
    confidence: float = 0.0
    # Screen-registered edge support, sparse pixel indices, not box-relative.
    edges: np.ndarray | None = None
    inferred: bool = False
    presence: float = 1.0
    # Mutually exclusive segmentations of the same image, never two votes.
    alternative: Reading | None = None
    stacked: tuple[Reading, ...] = ()
    reused: bool = False
    track: int | None = None
    reuse_tick: int | None = None


@dataclass(slots=True, eq=False)
class Sample:
    frame_idx: int
    timestamp_sec: float
    readings: list[Reading]
    # Packed, screen-registered edges also cover undetected companion rows.
    screen: np.ndarray | None = None
    source_pts: int | None = None
    source_sec: float | None = None
    image_digest: str | None = None


Crop = tuple[Reading, np.ndarray]


def _separate_scales(image: np.ndarray, gray: np.ndarray, box: DetBox) -> DetBox | None:
    """Propose a second crop when small print and a larger line touch.

    Look for sustained changes in the vertical span of high-contrast strokes.
    Work in units of the detected height, independently of ROI placement.
    """
    h, w = gray.shape
    x1, x2 = round(w * box.x1), round(w * box.x2)
    y1, y2 = round(h * box.y1), round(h * box.y2)
    height = y2 - y1
    if height < 16 or x2 - x1 < 5 * height or box.visual.contrast < 80:
        return None
    step = round(height / 3)
    n = (x2 - x1) // step
    crop = gray[y1:y2, x1 : x1 + n * step]
    grad = cv2.morphologyEx(crop, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ink = grad.reshape(height, n, step).max(axis=2) >= 0.4 * box.visual.contrast
    spans = height - ink.argmax(0) - ink[::-1].argmax(0)
    spans[~ink.any(0)] = 0
    tall = spans >= 0.55 * height
    # Bridge narrow gaps within a glyph, never a whole word of small print.
    tall[1:-1] |= tall[2:] & tall[:-2]
    changes = np.flatnonzero(np.diff(np.r_[False, tall, False]))
    if not changes.size:
        return None
    a, b = max(zip(changes[::2], changes[1::2]), key=lambda pair: pair[1] - pair[0])
    if (b - a) * step < 2 * height or b - a > 0.72 * n:
        return None
    outside = np.r_[spans[:a], spans[b:]]
    small = (outside >= 0.12 * height) & (outside < 0.50 * height)
    if small.sum() < max(4, 0.65 * len(outside)):
        return None
    left, right = max(x1, x1 + (a - 1) * step), min(x2, x1 + (b + 1) * step)
    quad = np.array([[left, y1], [right, y1], [right, y2], [left, y2]], np.float32)
    visual = extract_box_visual_stats(image, left, y1, right, y2, lightweight=True)
    return build_det_box(quad, w, h, visual)


def _separate_baselines(image: np.ndarray, gray: np.ndarray, box: DetBox) -> list[DetBox]:
    """Propose two row crops when a horizontal gutter separates two stroke fields."""
    h, w = gray.shape
    x1, x2 = round(w * box.x1), round(w * box.x2)
    y1, y2 = round(h * box.y1), round(h * box.y2)
    height = y2 - y1
    if height < 16 or x2 - x1 < 3:
        return []
    crop = gray[y1:y2, x1:x2]
    kernel = np.ones((3, 3), np.uint8)
    contrast = cv2.morphologyEx(crop, cv2.MORPH_GRADIENT, kernel)
    mask = contrast > max(32, 0.4 * box.visual.contrast)
    density = mask.mean(axis=1)
    # Search for a gap relative to the observed density, not a fixed baseline.
    ink = density >= max(1 / crop.shape[1], 0.18 * density.mean())
    ids = np.flatnonzero(ink)
    if len(ids) < 6:
        return []
    gaps = np.diff(ids)
    cut = int(gaps.argmax())
    if gaps[cut] < max(3, 0.06 * height):
        return []
    seam = (ids[cut] + ids[cut + 1]) // 2
    result = []
    for rows in (ids[: cut + 1], ids[cut + 1 :]):
        if rows[-1] - rows[0] < height * 0.2 or len(rows) < height * 0.12:
            return []
        cols = np.flatnonzero(mask[rows].any(axis=0))
        pad = max(2, round((rows[-1] - rows[0]) * 0.12))
        left, right = max(x1, x1 + cols[0] - pad), min(x2, x1 + cols[-1] + pad + 1)
        top = y1 if rows[0] < seam else y1 + seam
        bottom = y1 + seam if rows[0] < seam else y2
        quad = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)
        visual = extract_box_visual_stats(image, left, top, right, bottom, lightweight=True)
        part = build_det_box(quad, w, h, visual)
        if part is None:
            return []
        result.append(part)
    return result


def measure(
    idx: int,
    ts: float,
    image: np.ndarray,
    boxes,
    visuals,
    enqueue: Callable[[Crop], bool],
    *,
    separate_scales: bool = False,
    collect_line=None,
) -> Sample:
    h, w = image.shape[:2]
    readings = []
    # Register features in ROI coordinates. Separate detections remain
    # separate until their motion and screen alignment have been evaluated.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = thumbnail(gray, (768, 72))
    edges = cv2.Canny(small, 75, 180)

    def submit(box: DetBox) -> Reading | None:
        left, top = max(0, round(box.x1 * w) - 4), max(0, round(box.y1 * h) - 2)
        right, bottom = round(box.x2 * w) + 4, round(box.y2 * h) + 2
        iy, ix = np.nonzero(
            edges[
                round(72 * box.y1) : round(72 * box.y2),
                round(768 * box.x1) : round(768 * box.x2),
            ]
        )
        pixels = (iy + round(72 * box.y1)) * 768 + ix + round(768 * box.x1)
        reading = Reading(box, edges=pixels.astype(np.uint16))
        crop = reading, downscale_crop_for_rec(image[top:bottom, left:right])
        if collect_line is not None:
            collect_line(crop, gray[top:bottom, left:right], left, top)
        elif not enqueue(crop):
            return None
        return reading

    for quad, visual in zip(boxes, visuals, strict=True):
        box = build_det_box(quad, w, h, visual)
        if box is None or box.bw * w < 2 or box.bh * h < 2:
            continue
        reading = submit(box)
        if reading is None:
            break
        if separate_scales:
            inner = _separate_scales(image, gray, box)
            if inner is not None:
                reading.alternative = submit(inner)
        # Only boxes spanning a substantial part of the ROI or taller than
        # the local line population need a second segmentation hypothesis.
        if box.bh > 0.6 or box.bw * w < 2 * box.bh * h:
            parts = _separate_baselines(image, gray, box)
            reading.stacked = tuple(r for part in parts if (r := submit(part)) is not None)
        readings.append(reading)
    return Sample(idx, ts, readings, np.packbits(edges))


def recognize(crops: Iterable[Crop], engine: OcrEngine, cancelled: Callable[[], bool]) -> None:
    """Consume queued line crops and assign first reads to their original boxes.

    Batch many lines of similar aspect ratio together to amortize CoreML session
    switches. Each bucket has a hard crop count limit, independent of video length.
    """
    pending: dict[int, list[Crop]] = defaultdict(list)

    def flush(bucket: int) -> None:
        items = pending.pop(bucket)
        batch = max(32, 4 * engine.rec_batch_size_for_bucket(bucket))
        for i in range(0, len(items), batch):
            if cancelled():
                return
            chunk = items[i : i + batch]
            decoded = engine.run_rec_texts_batch([im for _, im in chunk])
            for (reading, _), (text, score) in zip(chunk, decoded, strict=True):
                reading.text = text.strip()
                reading.confidence = float(score)

    for reading, crop in crops:
        if cancelled():
            return
        bucket = select_rec_width_bucket(_calc_rec_resized_w(*crop.shape[:2]))
        pending[bucket].append((reading, crop))
        if len(pending[bucket]) >= 256:
            flush(bucket)
    for bucket in sorted(pending):
        flush(bucket)
