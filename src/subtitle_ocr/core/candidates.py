"""Infer a dialogue layout from repeated, screen-fixed, changing text."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from math import sqrt
from statistics import median

from ..models import RoiRole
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


def _motion(samples: list[Sample]) -> tuple[set[Reading], set[Reading], list[list[Reading]]]:
    """Separate box growth from translation in screen coordinates."""
    moving, fixed, stable_runs = set(), set(), []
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
            stable_runs.append(run)
    return moving, fixed, stable_runs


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


def _credit_fields(rows: list[Reading], edge: bool) -> set[Reading]:
    """Find a table by matching baselines and column centers, without reading names."""
    fields: set[Reading] = set()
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
        right = [p for p in peers if p.box.cx - b.cx > 0.11]
        if not right:
            continue
        last = max(right, key=lambda p: p.box.cx)
        if edge and any(last.box.cx - p.box.cx > 0.11 for p in right):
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


def dialogue_rows(
    samples: list[Sample], role: RoiRole, fps: float, enabled: bool, duration: float
) -> list[list[Reading]]:
    if not enabled:
        return [s.readings for s in samples]
    excluded, fixed, runs = _motion(samples)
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

    # A growing box can absorb the background. Reuse a compact box only
    # if the same transcript was read in that contained region of the screen.
    compact = {}
    if role == RoiRole.MAIN and layout:
        for run in runs:
            aligned = [r.box for r in run if r in fixed and layout.distance(r) < 0.03]
            if not aligned:
                continue
            ref = min(aligned, key=lambda b: b.bw * b.bh)
            for r in run:
                b = r.box
                if (
                    b.bw > 1.3 * ref.bw
                    and b.x1 < ref.x1 + 0.015
                    and b.x2 > ref.x2 - 0.015
                    and abs(ref.cy - b.cy) < 0.4 * ref.bh
                ):
                    compact[r] = replace(r, box=ref)
    result = []
    for sample in samples:
        t = sample.timestamp_sec
        edge = duration > 180 and (t < 100 or t > duration - 120) and role == RoiRole.MAIN
        kept = []
        for original in sample.readings:
            if original in excluded:
                continue
            r = compact.get(original, original)
            b = r.box
            if role == RoiRole.MAIN and layout:
                if layout.distance(r) > 0.065 or b.bh < 0.45 * layout.height:
                    continue
                if b.visual.contrast < 0.50 * layout.contrast and original not in fixed:
                    continue
            if edge and not in_body and abs(b.cx - 0.5) > 0.30 and b.bw < 0.30:
                continue
            if b.angle_deg <= 12 and (r.confidence >= 0.45 or b.visual.outline_score >= 0.55):
                kept.append(r)
        result.append(kept)
    return result


def body_alignment(samples: list[Sample], layout: Layout, duration: float) -> bool:
    return any(
        100 <= s.timestamp_sec <= duration - 120 and layout.distance(r) < 0.04
        for s in samples
        for r in s.readings
    )
