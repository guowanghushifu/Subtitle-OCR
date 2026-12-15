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
from .measurements import DetBox, build_det_box
from .ocr_engine import OcrEngine


@dataclass(slots=True, eq=False)
class Reading:
    box: DetBox
    text: str = ""
    confidence: float = 0.0
    # Screen-registered edge support, sparse pixel indices, not box-relative.
    edges: np.ndarray | None = None
    inferred: bool = False
    presence: float = 1.0


@dataclass(slots=True, eq=False)
class Sample:
    frame_idx: int
    timestamp_sec: float
    readings: list[Reading]


Crop = tuple[Reading, np.ndarray]


def measure(
    idx: int, ts: float, image: np.ndarray, boxes, visuals, enqueue: Callable[[Crop], bool]
) -> Sample:
    h, w = image.shape[:2]
    readings = []
    if len(boxes) == 0:
        return Sample(idx, ts, readings)
    # Register features in ROI coordinates. Separate detections remain
    # separate until their motion and screen alignment have been evaluated.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (768, 72), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 75, 180)
    for quad, visual in zip(boxes, visuals, strict=True):
        box = build_det_box(quad, w, h, visual)
        if box is None or box.bw * w < 2 or box.bh * h < 2:
            continue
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
        if not enqueue((reading, downscale_crop_for_rec(image[top:bottom, left:right]))):
            break
        readings.append(reading)
    return Sample(idx, ts, readings)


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
