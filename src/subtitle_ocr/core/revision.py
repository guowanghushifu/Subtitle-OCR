"""Re-open cue boundaries after native-frame measurement, before export."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from itertools import groupby
from math import inf
from unicodedata import category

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
    strict_tile: float = 0.0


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
    strict_scores = []
    localized = False
    for box in boxes:
        h = box.y2 - box.y1
        if h < 4:
            continue

        def gradient(frame, box=box):
            crop = frame[box.y1:box.y2, box.x1:box.x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            return cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)

        def ink(frame):
            grad = gradient(frame)
            peak = float(np.percentile(grad, 98))
            return grad > max(32, peak * 0.55), grad, peak

        a, ga, pa = ink(frames[first][1])
        b, gb, pb = ink(frames[last][1])
        # Tolerate a subpixel change in the rasterized outline. Local
        # replacement must still remove ink on one side of the cut.
        kernel = np.ones((3, 3), np.uint8)
        near_a = cv2.dilate(a.astype(np.uint8), kernel)
        near_b = cv2.dilate(b.astype(np.uint8), kernel)
        common = (a & near_b) + (b & near_a)
        # Detect sparse edits relative to the rest of the line. Dilation
        # alone erases changes to thin strokes in an otherwise identical row.
        strict = []
        occupied = []
        step = max(1, h // 2)
        for start in range(0, a.shape[1], step):
            part = np.s_[:, start : start + step]
            total = np.count_nonzero(a[part]) + np.count_nonzero(b[part])
            if total >= 0.055 * h * step:
                scores.append(common[part].sum() / total)
                strict.append(2 * np.count_nonzero(a[part] & b[part]) / total)
                occupied.append((part, total))
        strict_scores.extend(strict)
        if len(strict) >= 3:
            # Subtract common scene noise, retain an isolated glyph change.
            typical = float(np.median(strict))
            deviation = float(np.median(np.abs(np.asarray(strict) - typical)))
            # A changed stroke may occupy only a fraction of a tile. Scale
            # the required loss by the other tiles' mismatch, so a stable
            # line can reveal a smaller edit than a noisy background can.
            noise = 1.0 - typical
            limit = max(noise + max(0.12, 5 * deviation), min(0.35, 5 * noise))
            inner = None
            for similarity, (part, total) in zip(strict, occupied):
                if 1 - similarity <= limit:
                    continue
                if 1 - similarity > 0.35:
                    localized = True
                    break
                # Weak edges are useful for alignment. A marginal change in
                # them can come from scenery crossing a stationary outline.
                # Require the lost or gained strokes to reach the contrast
                # of the row itself before using a small edit as a veto.
                lost = (ga[part] > 0.8 * pa) & a[part] & ~b[part]
                gained = (gb[part] > 0.8 * pb) & b[part] & ~a[part]
                if np.count_nonzero(lost) + np.count_nonzero(gained) <= limit * total:
                    continue
                # Suppress an isolated flash or a moving edge visible at
                # only one endpoint. Short windows lack this extra evidence.
                if last - first >= 3:
                    if inner is None:
                        inner = (gradient(frames[first + 1][1]), gradient(frames[last - 1][1]))
                    lost &= inner[0][part] > 0.55 * pa
                    gained &= inner[1][part] > 0.55 * pb
                if np.count_nonzero(lost) + np.count_nonzero(gained) > limit * total:
                    localized = True
                    break
    if not scores:
        return None
    return Seam(overlap, float(min(scores)), False, bool(localized), float(min(strict_scores)))


def _layout_key(text):
    # Spacing and glyph encodings may vary across OCR crops of one image.
    # Keep all punctuation, case, words and row boundaries for timing.
    return tuple(s.replace(" ", "").replace("・", "·") for s in text.splitlines())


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
        for text, part in groupby(ids, key=lambda i: _layout_key(evidence[i].text)):
            run = list(part)
            i = run[0]
            if not text or len(run) < 2 or evidence[i].confidence < 0.85:
                continue
            neighbour = i - 1 if i > ids[0] else run[-1] + 1
            if neighbour > ids[-1] or _layout_key(evidence[neighbour].text) == text:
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
                if _layout_key(x) == _layout_key(y) or any(
                    r.inferred for r in left_row + right_row
                ):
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


def isolate_foreground(frames, box):
    """Check for a centered, crisp foreground printed over weaker side text.

    A trim requires both margins, a wide stroke field and agreement on
    both ends across independent frames. Preserve one-sided punctuation.
    """
    height, width = box.y2 - box.y1, box.x2 - box.x1
    if len(frames) < 2 or height < 16 or width < 4 * height:
        return box
    bounds = []
    for frame in (frames[0], frames[-1]):
        roi = frame[box.y1:box.y2, box.x1:box.x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)
        peak = float(np.percentile(grad, 98))
        if peak < 80:
            return box
        ink = grad >= peak * 0.72
        cols = np.flatnonzero(ink.any(axis=0))
        if not len(cols) or np.ptp(np.flatnonzero(ink.any(axis=1))) < 0.55 * height:
            return box
        left, right = int(cols[0]), int(cols[-1]) + 1
        if min(left, width - right) < 0.38 * height or right - left < 2 * height:
            return box
        if abs(left - (width - right)) > height * 0.6:
            return box
        bounds.append((left, right))
    if max(abs(a - b) for a, b in zip(*bounds)) > 0.12 * height:
        return box
    pad = max(3, round(0.08 * height))
    return replace(
        box, x1=box.x1 + min(a for a, _ in bounds) - pad,
        x2=box.x1 + max(b for _, b in bounds) + pad, isolated=True,
    )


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
        # Two native readouts of the same text without an intervening
        # blank can straddle a cut in the background.
        return seam.continuity - 0.35
    if _layout_key(left) == _layout_key(right):
        return min(seam.continuity - 0.5, seam.weakest_tile - 0.45)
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
                if not text or not values[i + 1][0]:
                    break
                if getattr(event, "ownership_note", "") or getattr(events[i+1], "ownership_note", ""):
                    break
                if event.abut_next:
                    strength = _join_support(event.seam, text, values[i + 1][0])
                elif getattr(event, "continuous_next", False) and text == values[i+1][0]:
                    strength = 1.0
                else:
                    break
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


def _complete_reading(events, values, first, last, winner):
    """Choose an observed extension only within one verified continuous cue.

    Competing extensions cannot corroborate each other. Compare support for
    entire readings, never attach an isolated glyph or row to another cue.
    """
    text = values[winner][0]
    chosen = _layout_key(text)
    candidates = defaultdict(list)
    for k in range(first, last):
        other = values[k][0]
        key = _layout_key(other)
        if len(key) > len(chosen) and all(t in key for t in chosen):
            candidates[key].append(k)
        elif len(other) > len(text) and other.startswith(text) and all(
            category(ch).startswith("P") for ch in other[len(text):]
        ):
            candidates[key].append(k)
    if len(candidates) != 1:
        return winner
    key, ids = next(iter(candidates.items()))

    def duration(k):
        return events[k].end_sec - events[k].start_sec

    selected = max(ids, key=duration)
    if len(key) > len(chosen):
        span = events[last - 1].end_sec - events[first].start_sec
        if len(ids) >= 2 or sum(map(duration, ids)) >= span / 2:
            return selected
    else:
        # A native punctuation reading also needs independent support
        # from the disputed row. Use the time-cell votes, excluding copies.
        votes = Counter(
            t for event in events[first:last] if len(event.row_readings) == len(key)
            for t, c in event.row_readings[-1] if c >= 0.90
        )
        # Two disjoint native intervals can independently see the same
        # terminal mark even when the lower-resolution scan misses it.
        if len(ids) >= 2 or votes[values[selected][0].splitlines()[-1]] >= 2:
            return selected
    return winner


def revise(events_by_role, texts, diagnostic=None):
    """Choose native-frame segments before applying export settings."""
    resolved, outputs = {}, {}
    for role, events in events_by_role.items():
        values = [texts.get((role, i), ("", 0.0, [])) for i in range(len(events))]
        resolved[role] = []
        for first, last, winner, cost, margin in segment_costs(events, values):
            a, b = events[first], events[last - 1]
            if last - first > 1:
                winner = _complete_reading(events, values, first, last, winner)
            gaps = sorted(g for e in events[first:last] for g in e.gaps
                          if a.start_sec < g[0] < g[1] < b.end_sec)
            start = a.start_sec
            j = len(resolved[role])
            for stop, following in [*gaps, (b.end_sec, b.end_sec)]:
                if stop > start:
                    idx = len(resolved[role])
                    resolved[role].append(
                        replace(events[winner], event_idx=idx, start_sec=start, end_sec=stop)
                    )
                    outputs[role, idx] = values[winner]
                start = max(start, following)
            if diagnostic:
                diagnostic(
                    "revision",
                    role=role,
                    index=j,
                    sources=[first, last],
                    winner=winner,
                    gaps=gaps,
                    cost=cost,
                    margin=margin,
                    start=a.start_sec,
                    end=b.end_sec,
                    seams=[asdict(e.seam) if e.seam else None for e in events[first:last]],
                )
    return resolved, outputs


def probe_internal(samples, indices, boxes):
    """Propose an internal check at an abrupt change outside an unchanged line."""
    if len(indices) < 4 or not boxes[0]:
        return []
    left, right = 1., 0.
    for group in boxes:
        for line in group.values():
            for box in line:
                left, right = min(left, box.x1), max(right, box.x2)
    x, y = int(left * 96), int(right * 96) + 1
    scores = []
    for i in indices:
        if samples[i].screen is None or samples[i].screen.size != 6912:
            return []
        screen = samples[i].screen.reshape(72, 96)
        scores.append(cv2.countNonZero(screen[:, :x]) + cv2.countNonZero(screen[:, y:]))
    peaks = []
    for j in range(2, len(scores) - 1):
        a, b = scores[j - 1:j + 1]
        delta = abs(a - b)
        noise = max(abs(scores[j-2] - a), abs(scores[j+1] - b))
        if delta > max(24, 0.45 * max(a, b), 2 * noise):
            lo, hi = (samples[i].timestamp_sec for i in indices[j-1:j+1])
            if hi - lo <= 0.41:
                peaks.append((delta, lo, hi))
    return sorted((lo, hi) for _, lo, hi in sorted(peaks, reverse=True)[:3])


def check_interval(frames, boxes, fps):
    """Return positive continuity, a witnessed blank interval, or no finding.

    Inspect only common, sharp endpoint strokes at their original coordinates.
    A scene cut, a missing exposure or the disappearance of one row alone
    cannot establish an interruption in the complete dialogue.
    """
    if len(frames) < 3 or not boxes or fps <= 0:
        return None
    times, images = zip(*frames)
    if any(not 0 < b - a < 1.6 / fps for a, b in zip(times, times[1:])):
        return None
    height, width = images[0].shape[:2]
    evidence = []
    for band in boxes:
        if not band:
            return None
        x1, x2 = round(min(b.x1 for b in band)*width), round(max(b.x2 for b in band)*width)
        y1, y2 = round(min(b.y1 for b in band)*height), round(max(b.y2 for b in band)*height)
        if y2 <= y1 or x2 <= x1:
            return None
        gradient = [
            cv2.morphologyEx(cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY),
                             cv2.MORPH_GRADIENT, None) for im in images
        ]
        peak = min(g.max() for g in (gradient[0], gradient[-1]))
        if peak < 80:
            return None
        first, last = (g > 0.83 * peak for g in (gradient[0], gradient[-1]))
        common = first & last
        n = common.sum()
        if n < max(24, 0.5 * min(first.sum(), last.sum())):
            return None
        evidence.append([(g[common] > 0.55 * peak).mean() for g in gradient])
    support = np.array(evidence)
    if support.min() >= 0.65:
        return True
    absent = np.flatnonzero(support.max(axis=0) < 0.15)
    if not len(absent) or absent[-1] - absent[0] + 1 != len(absent):
        return None
    lo, hi = int(absent[0]), int(absent[-1]) + 1
    if min(support[:, lo - 1].min(), support[:, hi].min()) < 0.65:
        return None
    return times[lo], times[hi]
