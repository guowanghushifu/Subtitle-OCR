"""Re-open cue boundaries after native-frame measurement, before export."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from itertools import groupby
from math import inf

import cv2
import numpy as np

from .timeline import _row_edges, _screen_support


@dataclass(frozen=True, slots=True)
class Seam:
    # Signed support for continuity over replacement. Missing evidence is
    # deliberately distinct from an observed disappearance.
    continuity: float
    weakest_tile: float
    blank: bool
    localized_change: bool = False


def measure_seam(frames, boxes, left_scores, right_scores):
    """Test high-contrast strokes in character-sized tiles at screen resolution.

    In a long line the weakest *occupied* tile matters more than mean overlap.
    Compare both directions so that adding a word is visible too.
    """
    if len(frames) < 2 or not boxes or left_scores is None or right_scores is None:
        return None
    # The review window extends into the previous/next empty interval.
    # Only a disappearance *between* two observations is a blank gap.
    visible = np.flatnonzero(np.maximum(left_scores, right_scores) >= 0.45)
    if len(visible) < 2:
        return None
    first, last = int(visible[0]), int(visible[-1])
    blank = last - first + 1 > len(visible)
    if blank:
        return Seam(0, 0, True)
    if last >= len(frames):
        return None
    overlap = min(float(left_scores[last]), float(right_scores[first]))
    scores = []
    localized = False
    for box in boxes:
        h = box.y2 - box.y1
        if h < 4:
            continue

        def ink(frame, box=box):
            crop = frame[box.y1 : box.y2, box.x1 : box.x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)
            return grad > max(32, float(np.percentile(grad, 98)) * 0.55)

        a, b = ink(frames[first][1]), ink(frames[last][1])
        # Tolerate a subpixel change in the rasterized outline. Local
        # replacement must still remove ink on one side of the cut.
        kernel = np.ones((3, 3), np.uint8)
        near_a = cv2.dilate(a.astype(np.uint8), kernel)
        near_b = cv2.dilate(b.astype(np.uint8), kernel)
        common = (a & near_b) + (b & near_a)
        # Detect sparse edits relative to the rest of the line. Dilation
        # alone erases changes to thin strokes in an otherwise identical row.
        strict = []
        step = max(1, h // 2)
        for start in range(0, a.shape[1], step):
            part = np.s_[:, start : start + step]
            total = np.count_nonzero(a[part]) + np.count_nonzero(b[part])
            if total >= 0.055 * h * step:
                scores.append(common[part].sum() / total)
                strict.append(2 * np.count_nonzero(a[part] & b[part]) / total)
        if len(strict) >= 3:
            # Subtract common scene noise, retain an isolated glyph change.
            typical = float(np.median(strict))
            deviation = float(np.median(np.abs(np.asarray(strict) - typical)))
            localized |= typical - min(strict) > max(0.12, 5 * deviation)
    if not scores:
        return None
    return Seam(overlap, float(min(scores)), False, bool(localized))


def propose_cuts(samples, evidence, path):
    """Restore alternatives suppressed by the first DP, before averaging images."""
    states = list(path)
    cuts = set()
    for i in range(1, len(states) - 1):
        if not states[i - 1] or states[i - 1] != states[i + 1]:
            continue
        left, right = evidence[i - 1], evidence[i + 1]
        if left.key != right.key or left.key != states[i - 1]:
            continue
        if not evidence[i].key and samples[i].screen is not None:
            edges = [_row_edges(line) for line in left.rows]
            if edges and all(e is not None and len(e) >= 12 for e in edges):
                support = [_screen_support(samples[i].screen, e) for e in edges]
                if max(support) < 0.25:
                    states[i] = ()
                elif min(support) > 0.72:
                    states[i] = left.key

    # Preserve literal differences (including punctuation) through native
    # readout. Require new screen evidence for a suppressed substitution.
    for key, group in groupby(range(len(states)), key=states.__getitem__):
        if not key:
            continue
        ids = list(group)
        for text, part in groupby(ids, key=lambda i: evidence[i].text):
            run = list(part)
            i = run[0]
            if not text or len(run) < 2 or evidence[i].confidence < 0.85:
                continue
            neighbour = i - 1 if i > ids[0] else run[-1] + 1
            if neighbour > ids[-1] or evidence[neighbour].text == text:
                continue
            # A split needs a change on the disputed row. An unrelated
            # companion, a missing row or a synthetic extension cannot
            # establish a substitution. Test both directions to distinguish
            # a replacement from a one-sided change of crop.
            edge = i if neighbour < i else run[-1]
            current, other = evidence[edge], evidence[neighbour]
            if any(len(e.rows) != len(key) or len(e.key) != len(key) for e in (current, other)):
                continue
            a, b = samples[edge].screen, samples[neighbour].screen
            if a is None or b is None:
                continue
            pairs = zip(
                current.text.splitlines(), other.text.splitlines(), current.rows, other.rows
            )
            for x, y, left_row, right_row in pairs:
                if x == y or any(r.inferred for r in left_row + right_row):
                    continue
                left_ink, right_ink = _row_edges(left_row), _row_edges(right_row)
                if left_ink is None or right_ink is None or min(len(left_ink), len(right_ink)) < 12:
                    continue
                if max(_screen_support(b, left_ink), _screen_support(a, right_ink)) >= 0.8:
                    continue
                if other.key == current.key:
                    cuts.add(max(neighbour, edge))
                for j in run:
                    states[j] = evidence[j].key
                break
    return states, cuts


def centered_crop(frames, box, axis):
    """Compare the two symmetric crops of a one-sided detection on native pixels."""
    center = round(axis * frames[0].shape[1])
    left, right = center - box.x1, box.x2 - center
    h = box.y2 - box.y1
    if min(left, right) < 0.5 * h or abs(left - right) < 0.4 * h:
        return box
    short, long = sorted((left, right))
    if center - long < 0 or center + long > frames[0].shape[1]:
        return box

    def strength(frame):
        image = frame[box.y1 : box.y2, center - long : center + long]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)
        wing = long - short
        return [
            float(np.percentile(region, 94))
            for region in (grad[:, :wing], grad[:, wing:-wing], grad[:, -wing:])
        ]

    a, core, b = np.median([strength(f) for f in frames[::2]], axis=0)
    if core < 40:
        return box
    if max(a, b) < 0.65 * core:
        return replace(box, x1=center - short, x2=center + short)
    if min(a, b) >= 0.75 * core:
        return replace(box, x1=center - long, x2=center + long)
    return box


def _join_support(seam: Seam | None, left, right):
    if seam is None or seam.blank:
        return -inf
    if left == right:
        return (seam.continuity - 0.55) + 0.25 * (seam.weakest_tile - 0.35)
    if seam.localized_change:
        return -inf
    # Divergent readouts need positive evidence even at the disputed glyph.
    return min(seam.continuity - 0.84, seam.weakest_tile - 0.60)


def segment_costs(events, values):
    """Enumerate admissible segments ending at each cut and minimize total cost.

    A blank, an unavailable view or incompatible local strokes is a barrier.
    For each longer edge retain a histogram of *duration* by complete reading.
    The discrepancy cost couples all seams inside that edge, so transitive
    pairwise joins cannot win solely on a chain of short disputed fragments.
    """
    cost = [0.0]
    back = []
    for end in range(len(events)):
        candidates = []
        support = defaultdict(float)
        representative = {}
        gain = 0.0
        best_text = values[end][0]
        for i in reversed(range(end + 1)):
            event = events[i]
            text, confidence, _ = values[i]
            if i < end:
                if not event.abut_next or not text or not values[i + 1][0]:
                    break
                strength = _join_support(event.seam, text, values[i + 1][0])
                if strength <= 0:
                    break
                gain += strength
            weight = max(0.0, event.end_sec - event.start_sec) * confidence
            support[text] += weight
            if support[text] > support[best_text]:
                best_text = text
            # The longest underlying measurement supplies the score; do
            # not select the highest confidence to jump an export gate.
            representative[text] = max(
                representative.get(text, (-1, i)), (event.end_sec - event.start_sec, i)
            )
            # Charge only changed characters, including spaces and punctuation.
            # Unchanged portions of a long line should not independently
            # favour splitting an otherwise stable screen template.
            disagreement = 0.065 * sum(
                duration * (1 - SequenceMatcher(None, other, best_text, autojunk=False).ratio())
                for other, duration in support.items()
                if other != best_text
            )
            candidates.append((cost[i] + disagreement - gain, -i, representative[best_text][1]))
        candidates.sort()
        score, neg_start, winner = candidates[0]
        margin = candidates[1][0] - score if len(candidates) > 1 else None
        cost.append(score)
        back.append((-neg_start, winner, margin))
    groups = []
    last = len(events)
    while last:
        first, winner, margin = back[last - 1]
        groups.append((first, last, winner, cost[last] - cost[first], margin))
        last = first
    return list(reversed(groups))


def revise(events_by_role, texts, diagnostic=None):
    """Choose native-frame segments before applying export settings."""
    resolved, outputs = {}, {}
    for role, events in events_by_role.items():
        values = [texts.get((role, i), ("", 0.0, [])) for i in range(len(events))]
        resolved[role] = []
        for j, (first, last, winner, cost, margin) in enumerate(segment_costs(events, values)):
            a, b = events[first], events[last - 1]
            resolved[role].append(
                replace(events[winner], event_idx=j, start_sec=a.start_sec, end_sec=b.end_sec)
            )
            outputs[role, j] = values[winner]
            if diagnostic:
                diagnostic(
                    "revision",
                    role=role,
                    index=j,
                    sources=[first, last],
                    winner=winner,
                    cost=cost,
                    margin=margin,
                    start=a.start_sec,
                    end=b.end_sec,
                    seams=[asdict(e.seam) if e.seam else None for e in events[first:last]],
                )
    return resolved, outputs
