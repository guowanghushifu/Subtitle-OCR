"""Validate a line against the screen-registered outline of its own track."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .temporal_fusion import ConsensusLineBox


@dataclass(slots=True)
class Foreground:
    box: ConsensusLineBox
    crops: list[np.ndarray]


def separate(event, box, frames, times):
    """Propose a masked competitor only for a strongly outlined, contested row.

    A local gradient is largely invariant to foreground polarity. Require the
    extreme contrast transitions to persist at the same screen coordinates
    across distinct exposures. Moving scene edges then have little influence
    on the shape of this proposal. Keep the original for recognition.
    """
    band = box.band_idx
    style = event.styles.get(band)
    if not style or len(frames) < 2 or band >= len(event.row_readings):
        return None
    axis, anchor = event.alignment[band]
    contrast, outline = style
    h, w = box.y2 - box.y1, box.x2 - box.x1
    if h < 16 or w < 4 * h or outline < 0.75:
        return None
    location = {"cx": (box.x1 + box.x2) / 2, "x1": box.x1, "x2": box.x2}[axis]
    offset = abs(location - anchor * frames[0].shape[1])
    boxes = [b for group in event.band_boxes_per_frame for b in group.get(band, ())]
    if not boxes:
        return None
    tilt = sum(b.angle_deg for b in boxes) / len(boxes)
    disputed = len({t for t, _ in event.row_readings[band]}) > 1
    if offset < h * 0.45 and tilt < 1 and not disputed:
        return None
    unique = dict(zip(times, frames, strict=True))
    if len(unique) < 2:
        return None
    keys = sorted(unique)
    indices = sorted({0, len(keys) // 2, len(keys) - 1})
    images = [unique[keys[i]][box.y1:box.y2, box.x1:box.x2] for i in indices]
    threshold = 0.84 * contrast
    ink = [
        cv2.morphologyEx(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.MORPH_GRADIENT, None)
        > threshold for img in images
    ]
    stable = np.sum(ink, axis=0, dtype=np.uint8) >= 2
    # Treat missing ink alone as unknown. A consistently tilted, low-contrast
    # line on a horizontal high-contrast track also contradicts its geometry.
    if stable.mean() < 0.003:
        if (
            tilt > 1 and offset > 0.4 * h
            and all(b.visual.contrast < 0.85 * contrast for b in boxes)
            and all(mask.mean() < 0.006 for mask in ink)
        ):
            event.ownership_note = "文字倾斜且缺少本轨的稳定描边，请核对归属"
        return None
    cols = np.flatnonzero(stable.sum(axis=0) >= 2)
    if not len(cols) or np.ptp(np.flatnonzero(stable.any(axis=1))) < 0.48 * h:
        return None
    pad = max(3, round(h * 0.10))
    lo, hi = max(0, int(cols[0]) - pad), min(w, int(cols[-1]) + pad + 1)
    pos = {"cx": (lo + hi) / 2, "x1": lo, "x2": hi}[axis] + box.x1
    if abs(pos - anchor * frames[0].shape[1]) > 0.4 * h or hi - lo < 1.5 * h:
        return None
    if max(lo, w - hi) < 0.65 * h or (offset < h * 0.45 and min(lo, w - hi) < 0.3 * h):
        return None
    # Even a small persistent mark outside the proposed span vetoes the trim.
    if stable[:, :lo].any() or stable[:, hi:].any():
        return None
    r = max(1, round(h * 0.04))
    mask = cv2.dilate(stable[:, lo:hi].astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    fill = 220 if box.polarity == "dark" else 36
    crops = []
    for image in images:
        crop = image[:, lo:hi].copy()
        crop[mask == 0] = fill
        crops.append(crop)
    return Foreground(replace(box, x1=box.x1 + lo, x2=box.x1 + hi, isolated=True), crops)
