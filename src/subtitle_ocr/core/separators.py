"""Use line typography to propose, then independently re-read, narrow separators."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .temporal_fusion import AlignedLineViews


@dataclass(slots=True)
class SeparatorRetry:
    expected: str
    crops: list[np.ndarray]

    def accepts(self, text: str, score: float, original_score: float) -> bool:
        return text == self.expected and score >= max(0.93, original_score - 0.02)


def _foreground(image: np.ndarray, dark: bool) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if dark:
        gray = 255 - gray
    size = 2 * max(1, round(len(gray) / 16)) + 1
    local_min = cv2.erode(gray, np.ones((size, size), np.uint8))
    return (gray >= 150) & (gray - local_min > 80)


def _terminal_dots(mask: np.ndarray) -> int:
    """Require compact components of like size at regular baseline intervals."""
    h, w = mask.shape
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
    dots = sorted(
        (float(x + dx / 2), float(y + dy / 2), float(dx))
        for x, y, dx, dy, area in stats
        if y > h * 0.52
        and 2 <= dx <= h * 0.2
        # At recognition scale a round dot may be just two pixels wide.
        and abs(dy - dx) <= max(1, 0.3 * dx)
        and area >= 0.55 * dx * dy
    )
    if len(dots) < 3 or w - dots[-1][0] > h / 2:
        return 0
    x, y, size = dots[-1]
    pitch = x - dots[-2][0]
    if not 1.2 * size <= pitch <= 3 * size:
        return 0
    count = 1
    for cx, cy, width in reversed(dots[:-1]):
        if (
            abs(cy - y) > 0.35 * size
            or abs(width - size) > 0.4 * size
            or abs(x - cx - pitch) > 0.25 * pitch
        ):
            break
        count += 1
        x = cx
    return count if count >= 3 else 0


def _han_gap(mask: np.ndarray, n: int, known: tuple[int, ...] = ()) -> tuple[int, int] | None:
    """Find a single extra advance in an otherwise monospaced Han line.

    Both a larger gap and a step in the centres are necessary. Narrow glyphs
    alone have wider margins but do not displace subsequent glyphs.
    """
    h, w = mask.shape
    pitch = w / n
    if not 0.55 * h <= pitch <= 1.25 * h:
        return None
    ink = mask[round(h * 0.14) : round(h * 0.88)].any(axis=0)
    cols = np.flatnonzero(ink)
    if not len(cols):
        return None
    gaps = np.diff(cols) - 1
    splits = np.flatnonzero(gaps >= 0.06 * pitch)
    if len(splits) < n - 1:
        return None
    cuts = sorted(splits, key=lambda i: gaps[i], reverse=True)[: n - 1]
    cuts.sort()
    left = cols[[0, *(i + 1 for i in cuts)]]
    right = cols[[*cuts, -1]]
    widths = right - left + 1
    if widths.min() < 0.5 * pitch or widths.max() > 1.08 * pitch:
        return None
    advances = np.diff((left + right) / 2)
    # A line can already contain valid breaks. Exclude these from the
    # ordinary advance estimate and preserve them in the retry target.
    remaining = np.delete(np.arange(n - 1), known)
    if len(remaining) < 3:
        return None
    j = int(remaining[np.argmax(advances[remaining])])
    ordinary = remaining[remaining != j]
    others = advances[ordinary]
    step = float(np.median(others))
    ordinary_gap = float(np.median(gaps[cuts][ordinary]))
    gap = gaps[cuts[j]]
    # Estimate the normal pitch without including the proposed separator.
    if not 1.12 * step <= advances[j] <= 1.65 * step:
        return None
    if max(abs(others - step)) > 0.12 * step:
        return None
    if gap < max(0.30 * step, ordinary_gap + 0.13 * step):
        return None
    if advances[j] < 1.18 * step and gap < 2 * ordinary_gap:
        return None
    return j + 1, int((right[j] + left[j + 1]) // 2)


def separator_retry(line: AlignedLineViews, text: str) -> SeparatorRetry | None:
    """Only raw views can corroborate a delimiter. Never vote synthetic copies."""
    raw = line.views[line.raw_view_offset :]
    if len(raw) < 2:
        return None
    dark = line.line_box.polarity == "dark"
    suffix = re.search(r"(?:\.{2,}|…+)$", text)
    if suffix:
        counts = Counter(_terminal_dots(_foreground(im, dark)) for im in raw)
        count, support = counts.most_common(1)[0]
        if not count or support <= len(raw) / 2 or count <= len(suffix.group().replace("…", "...")):
            return None
        return SeparatorRetry(
            text[: suffix.start()] + "." * count,
            [cv2.resize(im, None, fx=1.4, fy=1, interpolation=cv2.INTER_CUBIC) for im in line.views],
        )
    if not re.fullmatch(r"[\u4e00-\u9fff](?: ?[\u4e00-\u9fff]){3,}", text):
        return None
    # Fit the full grid on the temporal median. A foreign stroke under an
    # unrelated character on a raw frame must not veto a clean local gap.
    reference = line.views[max(0, line.raw_view_offset - 1)]
    positions = [i for i, ch in enumerate(text) if ch != " "]
    known = tuple(j for j, i in enumerate(positions[:-1]) if text[i + 1] == " ")
    proposal = _han_gap(_foreground(reference, dark), len(positions), known)
    if proposal is None:
        return None
    gap, x = proposal
    index = positions[gap]
    h, w = reference.shape[:2]
    radius = max(1, round(w / len(text) * 0.10))
    clear = 0
    for im in raw:
        ink = _foreground(im, dark)[round(h * 0.25) : round(h * 0.75)]
        region = ink[:, x - radius : x + radius + 1]
        left = ink[:, x - 5 * radius : x - radius]
        right = ink[:, x + radius + 1 : x + 5 * radius]
        if region.mean() < 0.04 and min(left.mean(), right.mean()) > 0.06:
            clear += 1
    if clear <= len(raw) / 2:
        return None
    # Expand only the measured blank. A changed character or a space
    # anywhere else in the second read invalidates the proposal.
    extra = max(1, round(raw[0].shape[1] / len(text) / 3))
    return SeparatorRetry(
        text[:index] + " " + text[index:],
        [
            np.concatenate((im[:, :x], im[:, x : x + 1].repeat(extra, 1), im[:, x:]), 1)
            for im in line.views
        ],
    )
