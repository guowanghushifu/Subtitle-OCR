"""Infer a dialogue layout from repeated, screen-fixed, changing text."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from math import sqrt
from statistics import median

import numpy as np

from ..models import RoiRole
from .line_layout import connected_fragments
from .measurements import box_angle_limit
from .observations import Reading, Sample
from .text_merger import normalize_for_compare


@dataclass(frozen=True, slots=True)
class Layout:
    axis: str
    anchor: float
    height: float
    contrast: float

    def distance(self, reading: Reading) -> float:
        return abs(getattr(reading.box, self.axis) - self.anchor)


def _translation(a: float, b: float) -> float:
    """Lower bound on translation when either side of the box can expand."""
    return min(abs(a), abs(b)) if a * b > 0 else 0.0


def _tracks(samples: list[Sample]):
    tracks: dict[str, list[tuple[float, Reading]]] = defaultdict(list)
    for sample in samples:
        for r in sample.readings:
            if not r.text:
                continue
            track = tracks[r.text]
            if track and not 0 < sample.timestamp_sec - track[-1][0] <= 0.41:
                yield track
                tracks[r.text] = track = []
            track.append((sample.timestamp_sec, r))
    yield from tracks.values()


def _motion(samples: list[Sample]) -> tuple[set[Reading], set[Reading]]:
    """Separate box growth from translation in screen coordinates."""
    moving, fixed = set(), set()
    for track in _tracks(samples):
        if len(track) < 2:
            continue
        first_t, first = track[0]
        last_t, last = track[-1]
        run = [r for _, r in track]
        h = median(r.box.bh for r in run)
        a, b = first.box, last.box
        dx = _translation(a.x1 - b.x1, a.x2 - b.x2)
        dy = _translation(a.y1 - b.y1, a.y2 - b.y2) / h
        if last_t - first_t >= 20 or dx > 0.022 or dy > 0.28:
            moving.update(run)
        elif dx <= 0.012 and dy <= 0.12:
            fixed.update(run)
    return moving, fixed


def _learn(readings: list[Reading]) -> Layout | None:
    """Each distinct transcript votes once per anchor, regardless of dwell time."""
    votes: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for r in readings:
        key = normalize_for_compare(r.text, fold_cjk_variants=True)
        if not key:
            continue
        for axis in ("cx", "x1", "x2"):
            cell = round(getattr(r.box, axis) * 50)
            for k in (cell - 1, cell, cell + 1):
                slot = votes[axis, k]
                slot[key] = max(slot.get(key, 0.0), r.confidence)
    if not votes:
        return None

    def rank(key):
        axis, k = key
        # Count distinct information rather than changes of a short
        # speaker label or logo. Cap the influence of any single long line.
        support = sum(sqrt(min(len(t), 16)) * conf**2 for t, conf in votes[key].items())
        return (len(votes[key]) >= 3, support, axis == "cx", -abs(k - 25))

    axis, k = max(votes, key=rank)
    if len(votes[axis, k]) < 3:
        return None
    near = [r.box for r in readings if abs(getattr(r.box, axis) - k / 50) <= 0.035]
    return Layout(
        axis,
        median(getattr(b, axis) for b in near),
        median(b.bh for b in near),
        median(b.visual.contrast for b in near),
    )


# A title and a separate name field, or repeated role cards. A word like
# "导演" within a sentence is insufficient evidence.
_ROLE = re.compile(
    r"^(?:总?制片人|出品人|总?导演|领衔主演|联合主演|主演|特别出演|编剧|监制|"
    r"executive producer|produced by|directed by|starring|cast)(?:[：:\s]+.+)?$",
    re.IGNORECASE,
)


def _word_groups(rows: list[Reading]) -> list[list[Reading]]:
    items = []
    for r in rows:
        points = r.box.box
        items.append((*points.min(axis=0), *points.max(axis=0), r))
    return connected_fragments(items)


def _credit_fields(rows: list[Reading], edge: bool) -> set[Reading]:
    """Find a table by matching baselines and column centers, without reading names."""
    fields: set[Reading] = set()
    if len(rows) == 1 and not edge:
        return fields
    # A single three-word line may cause three detections. Count columns
    # across physical gaps, never between adjacent parts of the same word.
    column = {r: i for i, group in enumerate(_word_groups(rows)) for r in group}
    pairs = []
    for r in rows:
        b = r.box
        peers = [p for p in rows if abs(p.box.cy - b.cy) < 0.45 * min(b.bh, p.box.bh)]
        if (
            edge
            and _ROLE.fullmatch(r.text)
            and (len(rows) > 1 or len(r.text.split()) > 1 or "：" in r.text)
        ):
            fields.update(peers)
        # A single two-part utterance isn't a table. Look for a repeated
        # column pair. At the film edges one row of three fields can suffice.
        right = [p for p in peers if p.box.cx - b.cx > 0.11 and column[p] != column[r]]
        if not right:
            continue
        last = max(right, key=lambda p: p.box.cx)
        if edge and any(column[p] != column[last] and last.box.cx - p.box.cx > 0.11 for p in right):
            fields.update(peers)
        for x1, x2, y, group in pairs:
            if (
                abs(x1 - b.cx) < 0.04
                and abs(x2 - last.box.cx) < 0.04
                and abs(y - b.cy) > 0.6 * b.bh
            ):
                fields.update(group)
                fields.update(peers)
                # Secondary text (e.g. transliterations) may only be
                # detected in one cell. Bound the fill to the table itself.
                fields.update(
                    p
                    for p in rows
                    if min(y, b.cy) < p.box.cy < max(y, b.cy)
                    and b.x1 <= p.box.cx <= last.box.x2
                    and p.box.bh < b.bh
                )
        pairs.append((b.cx, last.box.cx, b.cy, peers))
    return fields


def _credits(samples: list[Sample], duration: float) -> set[Reading]:
    """Carry table evidence across partial detections of the same card."""
    marked = set()
    near = []
    for s in samples:
        if not s.readings:
            continue
        edge = duration > 180 and (s.timestamp_sec < 100 or s.timestamp_sec > duration - 120)
        fields = _credit_fields(s.readings, edge)
        marked.update(fields)
        near.append((s, fields))
    for i, (s, _) in enumerate(near):
        adjacent = [
            q
            for other, labels in near[max(0, i - 3) : i + 4]
            if abs(other.timestamp_sec - s.timestamp_sec) <= 0.31
            for q in labels
        ]
        for r in s.readings:
            if any(
                abs(r.box.cx - q.box.cx) < 0.04 and abs(r.box.cy - q.box.cy) < 0.6 * q.box.bh
                for q in adjacent
            ):
                marked.add(r)
    return marked


def _recover_expansions(
    samples: list[Sample], layout: Layout, fixed: set[Reading], excluded: set[Reading]
) -> dict[Reading, Reading]:
    """Recover a stable inscription inside a box contaminated by adjacent pixels.

    Require independent agreement in screen space and in the OCR text. Never
    borrow a clean neighbour's confidence or count the inferred text as a vote.
    """
    recovered = {}
    left = 0
    right = 0
    for sample in samples:
        t = sample.timestamp_sec
        while samples[left].timestamp_sec < t - 0.8:
            left += 1
        while right < len(samples) and samples[right].timestamp_sec <= t + 0.8:
            right += 1
        for r in sample.readings:
            if r in excluded or r.edges is None or layout.distance(r) < 0.03:
                continue
            b = r.box
            raw = normalize_for_compare(r.text)
            if not raw:
                continue
            best = 0.55
            for nearby in samples[left:right]:
                for ref in nearby.readings:
                    if ref not in fixed or ref.confidence < 0.85 or layout.distance(ref) >= 0.03:
                        continue
                    q = ref.box
                    if (
                        b.bw < 1.3 * q.bw
                        or abs(b.cy - q.cy) > 0.4 * q.bh
                        or b.x1 > q.x1 + 0.015
                        or b.x2 < q.x2 - 0.015
                    ):
                        continue
                    key = normalize_for_compare(ref.text)
                    if not key or key not in raw or ref.edges is None or len(ref.edges) < 12:
                        continue
                    shared = np.intersect1d(ref.edges, r.edges, assume_unique=True)
                    score = len(shared) / len(ref.edges)
                    if score > best:
                        best = score
                        recovered[r] = Reading(q, ref.text, r.confidence, shared, inferred=True)
    return recovered


def _peripheral(cx: float, width: float) -> bool:
    return abs(cx - 0.5) > 0.30 and width < 0.30


def _aligned_fragments(
    rows: list[Reading], layout: Layout, peripheral_filter: bool
) -> set[Reading]:
    """Test alignment of entire neighbouring fragments, including punctuation."""
    aligned = set()
    if len(rows) < 2:
        return aligned
    for group in _word_groups(rows):
        if len(group) < 2 or max(r.box.bh for r in group) < 0.45 * layout.height:
            continue
        left = min(r.box.x1 for r in group)
        right = max(r.box.x2 for r in group)
        if peripheral_filter and _peripheral((left + right) / 2, right - left):
            continue
        anchor = {"cx": (left + right) / 2, "x1": left, "x2": right}[layout.axis]
        if abs(anchor - layout.anchor) <= 0.065:
            aligned.update(group)
    return aligned


def dialogue_rows(
    samples: list[Sample], role: RoiRole, fps: float, enabled: bool, duration: float
) -> list[list[Reading]]:
    if not enabled:
        return [s.readings for s in samples]
    excluded, fixed = _motion(samples)
    if role == RoiRole.MAIN:
        excluded.update(_credits(samples, duration))
    fixed.difference_update(excluded)
    # Fit the common grid first, with a fallback for sparse 10 Hz sequences.
    stable = [
        (s.frame_idx, r) for s in samples for r in s.readings if r in fixed and r.confidence >= 0.75
    ]
    layout = _learn([r for i, r in stable if fps != 10 or i % 2])
    if not layout and fps == 10:
        layout = _learn([r for _, r in stable])
    in_body = layout is not None and body_alignment(samples, layout, duration)

    compact = (
        _recover_expansions(samples, layout, fixed, excluded)
        if role == RoiRole.MAIN and layout
        else {}
    )
    result = []
    for sample in samples:
        t = sample.timestamp_sec
        edge = duration > 180 and (t < 100 or t > duration - 120) and role == RoiRole.MAIN
        peripheral_filter = edge and not in_body
        kept = []
        # A rejected detection must never extend another line's bounds.
        candidates = []
        for original in sample.readings:
            if original in excluded:
                continue
            r = compact.get(original, original)
            b = r.box
            if b.angle_deg > box_angle_limit(b, 12):
                continue
            if r.confidence < 0.45 and b.visual.outline_score < 0.55:
                continue
            if (
                role == RoiRole.MAIN
                and layout
                and original not in fixed
                and b.visual.contrast < 0.50 * layout.contrast
            ):
                continue
            candidates.append(r)
        aligned = (
            _aligned_fragments(candidates, layout, peripheral_filter)
            if role == RoiRole.MAIN and layout
            else set()
        )
        for r in candidates:
            b = r.box
            if role == RoiRole.MAIN and layout:
                if r not in aligned and (layout.distance(r) > 0.065 or b.bh < 0.45 * layout.height):
                    continue
            if r not in aligned and peripheral_filter and _peripheral(b.cx, b.bw):
                continue
            # A confident transcription alone doesn't establish text presence.
            # Stationary textures can recur too. Accumulate weak evidence
            # over elapsed time in the decoder instead of exempting repeats.
            if r.edges is not None and b.visual.outline_score < 0.40:
                r = replace(r, presence=b.visual.outline_score / 0.40)
            kept.append(r)
        result.append(kept)
    return result


def body_alignment(samples: list[Sample], layout: Layout, duration: float) -> bool:
    return any(
        100 <= s.timestamp_sec <= duration - 120 and layout.distance(r) < 0.04
        for s in samples
        for r in s.readings
    )
