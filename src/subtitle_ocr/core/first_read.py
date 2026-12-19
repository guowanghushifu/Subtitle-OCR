"""Reduce repeated recognition without skipping detector observations."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .observations import Crop, recognize


@dataclass(slots=True, eq=False)
class Line:
    crop: Crop
    x: int
    y: int
    ink: np.ndarray
    tick: int | None = None

    @classmethod
    def from_crop(cls, crop, gray, x, y):
        # Use screen coordinates, not normalized Rec crops: changing the
        # crop by one pixel should neither move nor scale the ink.
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)
        threshold = max(48, crop[0].box.visual.contrast * 0.72)
        ink = cv2.threshold(grad, threshold, 1, cv2.THRESH_BINARY)[1]
        return cls(crop, x, y, ink)

    def matches(self, other: Line) -> bool:
        h, w = self.ink.shape
        oh, ow = other.ink.shape
        dx, dy = other.x - self.x, other.y - self.y
        if max(abs(dx), abs(dy), abs(dx + ow - w), abs(dy + oh - h)) > h * 0.26:
            return False
        # Compare the union. A new mark at the edge must not disappear
        # just because the previous box stopped before it.
        def pad(mask, left, top, right, bottom):
            return cv2.copyMakeBorder(mask, top, bottom, left, right, cv2.BORDER_CONSTANT)

        a, b = self.ink, other.ink
        if dx or dy or w != ow or h != oh:
            a = pad(a, max(0, -dx), max(0, -dy), max(0, dx + ow - w), max(0, dy + oh - h))
            b = pad(b, max(0, dx), max(0, dy), max(0, w - dx - ow), max(0, h - dy - oh))
        shared = cv2.bitwise_and(a, b)
        n = cv2.countNonZero(shared)
        if n < max(12, 0.025 * h * w) or n < 0.75 * max(
            cv2.countNonZero(a), cv2.countNonZero(b)
        ):
            return False
        # A long prefix cannot outvote a changed glyph or punctuation.
        tile = max(4, h // 3)
        delta = cv2.absdiff(a, b)
        occupied = cv2.bitwise_or(a, b)
        return not np.any(_changed(delta, occupied, tile))


def _changed(delta, occupied, tile):
    def blocks(im):
        return cv2.boxFilter(im, cv2.CV_32F, (tile, tile), normalize=False)[::4, ::4]
    return blocks(delta) > np.maximum(0.08 * tile**2, 0.70 * blocks(occupied))


def representatives(frames):
    # A reference is fixed for the whole run. Compare against the
    # original ink, never propagate a match through a chain of copies.
    active = {}
    for role, tick, lines in sorted(frames, key=lambda item: item[1]):
        key = role, tick % 2, tick // 10
        last, refs = active.get(key, (-10, []))
        available = list(refs) if tick == last + 2 else []
        current = []
        for line in lines:
            ref = next((r for r in available if r[0].matches(line)), None)
            if ref is None:
                line.tick = tick
                ref = line, []
                yield ref
            else:
                available.remove(ref)
                ref[1].append(line.crop)
            current.append(ref)
        active[key] = tick, current


def _blocks(frames):
    """Assemble common points by source second, independent of worker order.

    Intervening probes are always read independently. Incomplete blocks
    from variable-rate sources may still share within each contiguous run.
    """
    waiting = {}
    size = 0
    for role, tick, lines in frames:
        if tick % 2 == 0:
            yield [(role, tick, lines)]
            continue
        key = role, tick // 10
        group = waiting.setdefault(key, [])
        group.append((role, tick, lines))
        size += sum(line.ink.nbytes + line.crop[1].nbytes for line in lines)
        if len(group) == 5:
            del waiting[key]
            size -= _bytes(group)
            yield group
        while waiting and (len(waiting) > 64 or size > 48 * 1024**2):
            group = waiting.pop(next(iter(waiting)))
            size -= _bytes(group)
            yield group
    yield from waiting.values()


def _bytes(group):
    return sum(line.ink.nbytes + line.crop[1].nbytes for _, _, lines in group for line in lines)


def read_stream(frames: Iterator, engine, cancelled, stats):
    """Bound crop residency independently of the duration and frame rate."""
    batch = []
    size = 0

    def flush(groups):
        primary = [ref.crop for ref, _ in groups]
        recognize(primary, engine, cancelled)
        retry = []
        for ref, others in groups:
            reading = ref.crop[0]
            if not reading.text or reading.confidence < 0.95:
                retry.extend(others)
                continue
            for other, _ in others:
                other.text = reading.text
                other.confidence = reading.confidence
                other.reused = True
                other.reuse_tick = ref.tick
        recognize(retry, engine, cancelled)
        stats.initial_reads += len(primary) + len(retry)
        stats.rereads += len(retry)
        stats.reused += sum(len(others) for _, others in groups) - len(retry)

    # Keep at most one inference batch in flight while assembling the
    # next one. Always join before returning or releasing model sessions.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="InitialRead") as pool:
        pending = None
        for block in _blocks(frames):
            if cancelled():
                return
            batch.extend(representatives(block))
            size += _bytes(block)
            if size >= 96 * 1024**2 or len(batch) >= 512:
                groups, batch = batch, []
                size = 0
                if pending is not None:
                    pending.result()
                pending = pool.submit(flush, groups)
        if pending is not None:
            pending.result()
        if batch and not cancelled():
            flush(batch)
