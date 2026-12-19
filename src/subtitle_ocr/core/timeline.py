"""Infer cue identity over a whole sequence before averaging any pixels."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby, pairwise
from statistics import mean

import numpy as np

from ..models import OcrSettings, RoiRole, SubtitleEntry
from .line_layout import group_items_into_lines, join_same_line_segments
from .measurements import detect_polarity
from .observations import Reading, Sample
from .text_merger import merge_role_entries, normalize_for_compare, text_similarity
from .visual_tracker import VisualSubtitleEvent

State = tuple[str, ...]
BLANK: State = ()


@dataclass(slots=True)
class Evidence:
    key: State
    text: str
    confidence: float
    rows: list[list[Reading]]
    presence: float = 1.0


def observe(readings: list[Reading]) -> Evidence:
    lines = group_items_into_lines([(r.box.x1, r.box.y1, r.box.x2, r.box.y2, r) for r in readings])
    rows = [[item[-1] for item in line] for line in lines]
    text = []
    for row in rows:
        line = join_same_line_segments(
            [
                (
                    float(r.box.box[:, 0].min()),
                    float(r.box.box[:, 0].max()),
                    float(r.box.box[:, 1].max() - r.box.box[:, 1].min()),
                    r.text,
                )
                for r in row
            ]
        )
        if line:
            text.append(line)
    key = tuple(normalize_for_compare(line, fold_cjk_variants=True) or line for line in text)
    confidence = mean(r.confidence for r in readings) if readings else 0.0
    return Evidence(
        key, "\n".join(text), confidence, rows, max((r.presence for r in readings), default=0.0)
    )


def _substitution(a: str, b: str) -> float:
    if a == b:
        return 0.0
    # Even one changed word incurs a penalty independent of prefix length.
    return 0.30 if text_similarity(a, b) >= 0.75 else 1.45


def _line_distance(observed: State, expected: State) -> float:
    """Match ordered rows. A dropped row and a typo can occur together."""
    if len(observed) == len(expected):
        return min(1.45, sum(_substitution(a, b) for a, b in zip(observed, expected)))

    # Align the smaller group to a subsequence of the larger. Never turn
    # a substitution into a cheaper deletion followed by an insertion.
    if len(observed) < len(expected):
        short, long, gap = observed, expected, 0.15
    else:
        short, long, gap = expected, observed, 0.85
    costs = [0.0] + [float("inf")] * len(short)
    for line in long:
        for j in range(len(short), 0, -1):
            costs[j] = min(costs[j] + gap, costs[j - 1] + _substitution(short[j - 1], line))
        costs[0] += gap
    return min(1.45, costs[-1])


def _cost(obs: Evidence, state: State) -> float:
    if obs.key == state:
        return 0.0
    if not obs.key:
        return 0.42
    certainty = (obs.confidence * obs.presence) ** 2
    return (1.5 if not state else _line_distance(obs.key, state)) * certainty


def _row_edges(row: list[Reading]) -> np.ndarray | None:
    parts = [r.edges for r in row if r.edges is not None]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))


def _switch_cost(left: Evidence, right: Evidence) -> float:
    """Test the actual disputed rows, including changes in box segmentation."""
    if not left.key or not right.key:
        return 0.055
    if len(left.rows) != len(right.rows):
        return 0.06
    scores = []
    for a, b in zip(left.rows, right.rows):
        x, y = _row_edges(a), _row_edges(b)
        if x is None or y is None or min(len(x), len(y)) < 12:
            continue
        shared = np.intersect1d(x, y, assume_unique=True).size
        # A one-sided expansion can add scenery without changing a glyph.
        # Require at least some support in both directions.
        overlap = shared / min(len(x), len(y))
        dice = 2 * shared / (len(x) + len(y))
        scores.append((overlap + dice) / 2)
    return 0.04 + 0.24 * min(scores) ** 2 if scores else 0.06


def _screen_support(screen: np.ndarray, edges: np.ndarray) -> float:
    """Fraction of registered edges that persist to within one pixel."""

    def coverage(indices):
        return (screen[indices >> 3] >> (7 - (indices & 7))) & 1

    hit = coverage(edges)
    # Permit subpixel rasterization jitter but penalize the additional
    # accidental matches this allows in textured backgrounds.
    pixels = edges[hit == 0].astype(np.int32)
    if not pixels.size:
        return 1.0
    neighbours = pixels[:, None] + np.array([-768, -1, 1, 768], np.int32)
    np.clip(neighbours, 0, screen.size * 8 - 1, out=neighbours)
    near = coverage(neighbours).any(axis=1)
    return (int(hit.sum()) + 0.5 * int(near.sum())) / len(edges)


def _extend_visible_rows(samples, raw, result):
    """Test missing portions of a line in screen coordinates on both sides.

    A missing box is not a blank. A shorter detection must be contained
    spatially as well as textually, and the *missing* ink must still be there.
    Inferred rows can carry geometry but never add votes or seed another scan.
    """
    best = [0.0] * len(raw)
    for i, ref in enumerate(raw):
        if len(ref.rows) != 1 or not ref.key or any(r.inferred for r in ref.rows[0]):
            continue
        for direction in (-1, 1):
            j = i + direction
            if not 0 <= j < len(raw) or raw[j].key == ref.key:
                continue
            edges = _row_edges(ref.rows[0])
            if edges is None or len(edges) < 24:
                continue
            while (
                0 <= j < len(raw)
                and abs(samples[j].timestamp_sec - samples[i].timestamp_sec) <= 1.2
            ):
                obs = raw[j]
                screen = samples[j].screen
                if screen is None or obs.key == ref.key:
                    break
                missing = edges
                if obs.key:
                    if len(obs.key) != 1 or obs.key[0] not in ref.key[0]:
                        break
                    lo = min(r.box.x1 for r in obs.rows[0]) * 768
                    hi = max(r.box.x2 for r in obs.rows[0]) * 768
                    xs = edges % 768
                    missing = edges[(xs < lo) | (xs > hi)]
                    if len(missing) < 16:
                        break
                support = min(_screen_support(screen, edges), _screen_support(screen, missing))
                if support < 0.66:
                    break
                if support > best[j]:
                    copies = [replace(r, inferred=True) for r in ref.rows[0]]
                    result[j] = replace(ref, rows=[copies], presence=ref.presence * support)
                    best[j] = support
                j += direction


def complete_rows(samples: list[Sample], rows: list[list[Reading]]) -> list[Evidence]:
    """Test missing companion rows against the actual screen, in both directions.

    A proposal is anchored in a direct detection. No chaining of inferred
    glyphs or copying across an empty frame or a changed companion.
    """
    raw = [observe(row) for row in rows]
    result = raw.copy()
    _extend_visible_rows(samples, raw, result)
    support = [0.0] * len(rows)
    for i, ref in enumerate(raw):
        if len(ref.rows) < 2 or len(ref.rows) != len(ref.key):
            continue
        for step in (-1, 1):
            j = i + step
            if not 0 <= j < len(rows) or not raw[j].key or len(raw[j].key) >= len(ref.key):
                continue
            for line, band in enumerate(ref.rows):
                remaining = ref.key[:line] + ref.key[line + 1 :]
                if raw[j].key != remaining or any(r.inferred for r in band):
                    continue
                edges = _row_edges(band)
                if edges is None or len(edges) < 12:
                    continue
                k = j
                while 0 <= k < len(rows) and raw[k].key == remaining:
                    screen = samples[k].screen
                    if (
                        screen is None
                        or abs(samples[k].timestamp_sec - samples[i].timestamp_sec) > 1
                    ):
                        break
                    score = _screen_support(screen, edges)
                    if score < 0.55:
                        break
                    if score > support[k]:
                        copies = [replace(r, inferred=True) for r in band]
                        proposal = rows[k] + copies
                        obs = observe(proposal)
                        if obs.key == ref.key:
                            result[k] = obs
                            support[k] = score
                    k += step
    return result


def _support(
    observations: list[Evidence], widths: list[float], changes: list[float]
) -> list[float]:
    """Integrate by elapsed time, with one proposal opportunity per run."""
    weights = widths.copy()
    for key, group in groupby(range(len(observations)), key=lambda i: observations[i].key):
        if not key:
            continue
        ids = list(group)
        strength = [(observations[i].confidence * observations[i].presence) ** 2 for i in ids]
        peak = max(strength)
        # A recognizer flicker in an unchanged image has no new exposure
        # bonus. Integrate it for its actual duration only.
        stationary = (ids[0] > 0 and changes[ids[0]] > 0.11) or (
            ids[-1] + 1 < len(observations) and changes[ids[-1] + 1] > 0.11
        )
        if peak and not stationary:
            duration = sum(widths[i] * q for i, q in zip(ids, strength)) / peak
            weights[ids[strength.index(peak)]] += max(0.0, 0.2 - duration)
    return weights


@dataclass(slots=True)
class PathEstimate:
    states: list[State]
    margins: list[float]
    alternatives: list[State | None]
    cost: float = 0.0
    prior_cost: float | None = None


def solve(
    observations: list[Evidence],
    times: list[float],
    start: float,
    end: float,
    prior: list[State] | None = None,
) -> PathEstimate:
    """Compare the old and new hypotheses on one mixed-rate time axis.

    Forward and backward minima give the extra path cost of changing each
    decision, including the consequences for the two neighbouring cuts.
    """
    if not observations:
        return PathEstimate([], [], [])
    boundaries = [start, *((a + b) / 2 for a, b in pairwise(times)), end]
    widths = [max(0.0, b - a) for a, b in pairwise(boundaries)]
    changes = [0.0] + [_switch_cost(a, b) for a, b in pairwise(observations)]
    weights = _support(observations, widths, changes)
    scores = {BLANK: 0.0}
    forward = []
    prior_cost = 0.0 if prior else None
    for i, obs in enumerate(observations):
        change = changes[i]
        lo = bisect_left(times, times[i] - 0.4 - 1e-8)
        hi = bisect_right(times, times[i] + 0.4 + 1e-8)
        states = dict.fromkeys([BLANK, *(o.key for o in observations[lo:hi])])
        if prior and prior[i] in states:
            # Prefer the existing path only to break a tie. Unsupported
            # hypotheses may not create events with no matching geometry.
            states = dict.fromkeys([prior[i], *states])
        if not obs.key and i in (0, len(observations) - 1):
            states = {BLANK: None}
        if prior_cost is not None:
            if prior[i] not in states:
                # No valid realization of this path in the enlarged graph.
                prior_cost = None
            else:
                prior_cost += _cost(obs, prior[i]) * weights[i]
                if i and prior[i - 1] != prior[i]:
                    prior_cost += change
        switch = min(scores.values()) + change
        scores = {
            state: min(scores.get(state, switch), switch) + _cost(obs, state) * weights[i]
            for state in states
        }
        forward.append(scores)

    path = [BLANK] * len(times)
    margins = [float("inf")] * len(times)
    alternatives: list[State | None] = [None] * len(times)
    suffix = dict.fromkeys(scores, 0.0)
    for i in reversed(range(len(times))):
        scores = forward[i]
        if i == len(times) - 1:
            path[i] = min(scores, key=scores.get)
        else:
            stay = path[i + 1]
            best = min(scores, key=scores.get)
            path[i] = (
                stay if scores.get(stay, float("inf")) <= scores[best] + changes[i + 1] else best
            )
        if len(scores) > 1:
            winner = path[i]
            cost, alternatives[i] = min(
                (score + suffix[state], state) for state, score in scores.items() if state != winner
            )
            margins[i] = max(0.0, cost - scores[winner] - suffix[winner])
        if i:
            future = {
                state: tail + _cost(observations[i], state) * weights[i]
                for state, tail in suffix.items()
            }
            switch = min(future.values()) + changes[i]
            suffix = {state: min(future.get(state, switch), switch) for state in forward[i - 1]}
    return PathEstimate(path, margins, alternatives, min(forward[-1].values()), prior_cost)


def infer_path(observations: list[Evidence], fps: float) -> list[State]:
    times = [(i + 0.5) / fps for i in range(len(observations))]
    return solve(observations, times, 0, len(times) / fps).states


def infer_events(
    role: RoiRole,
    samples: list[Sample],
    rows: list[list[Reading]],
    fps: float,
    start: float,
    end: float,
    *,
    observations: list[Evidence] | None = None,
    path: list[State] | None = None,
    cuts: set[int] | None = None,
    low_rows: dict[float, Evidence] | None = None,
    profiles=(),
) -> list[VisualSubtitleEvent]:
    obs = observations if observations is not None else [observe(row) for row in rows]
    if path is None:
        path = solve(obs, [s.timestamp_sec for s in samples], start, end).states
    events = []
    segment = 0

    def segment_key(i):
        nonlocal segment
        if cuts and i in cuts:
            segment += 1
        return segment, path[i]

    for (_, key), group in groupby(range(len(path)), key=segment_key):
        if not key:
            continue
        ids = list(group)
        matched = [i for i in ids if obs[i].key == key]
        if not matched:
            continue
        a, b = ids[0], ids[-1]
        prev = samples[a - 1].timestamp_sec if a else None
        nxt = samples[b + 1].timestamp_sec if b + 1 < len(samples) else None
        timestamps = [samples[i].timestamp_sec for i in matched]
        # The state determines which frames can contribute geometry and
        # transcription. An inconsistent frame never expands the crop.
        boxes = [{j: [r.box for r in line] for j, line in enumerate(obs[i].rows)} for i in matched]
        pols = {}
        for j, line in boxes[0].items():
            v = line[0].visual
            pols[j] = detect_polarity(v.p05, v.p50, v.p95)
        # Repeated crops in one original 200 ms cell do not buy votes.
        # Aggregate conflicting alternatives separately per row and cell.
        independent = [{} for _ in key]
        common = [{} for _ in key]
        for i in ids:
            cell = int((samples[i].timestamp_sec - start) * 5 + 1e-7)
            low = (low_rows or {}).get(samples[i].timestamp_sec)
            if low is not None and low.key == key and len(low.rows) == len(key):
                for j, (text, band) in enumerate(zip(low.text.splitlines(), low.rows)):
                    if band and not any(r.inferred or r.reused for r in band):
                        common[j].setdefault((cell, text), []).append(mean(r.confidence for r in band))
            if len(obs[i].key) != len(key) or len(obs[i].rows) != len(key):
                continue
            for j, (text, band) in enumerate(zip(obs[i].text.splitlines(), obs[i].rows)):
                if any(r.inferred or r.reused for r in band):
                    continue
                votes = independent[j]
                quality = mean(r.confidence for r in band)
                votes.setdefault((cell, text), []).append(quality)
        inner = timestamps[1:-1] if len(timestamps) >= 4 else timestamps
        if len(inner) > 11:
            inner = [inner[round(i * (len(inner) - 1) / 10)] for i in range(11)]
        from .revision import probe_internal

        tracks = {}
        for band in range(len(key)):
            votes = Counter(
                r.track for i in matched if band < len(obs[i].rows)
                for r in obs[i].rows[band] if r.track is not None and not r.inferred
            )
            if votes:
                track, count = votes.most_common(1)[0]
                if count * 2 > votes.total() and track < len(profiles):
                    tracks[band] = track
            elif len(profiles) == 1 and len(key) == 1:
                tracks[band] = 0
        events.append(
            VisualSubtitleEvent(
                probes=probe_internal(samples, matched, boxes) if cuts is not None else [],
                tracks=tracks,
                styles={
                    j: (profiles[k].contrast, profiles[k].location[3])
                    for j, k in tracks.items() if getattr(profiles[k], "location", ())
                },
                alignment={j: (profiles[k].axis, profiles[k].anchor) for j, k in tracks.items()},
                role=role,
                event_idx=len(events),
                start_sec=start if prev is None else 0.5 * (prev + samples[a].timestamp_sec),
                end_sec=end if nxt is None else 0.5 * (nxt + samples[b].timestamp_sec),
                first_seen_t=timestamps[0],
                last_seen_t=timestamps[-1],
                prev_diff_t=prev,
                next_diff_t=nxt,
                abut_prev=bool(a and path[a - 1]),
                abut_next=bool(nxt is not None and path[b + 1]),
                frame_indices=[samples[i].frame_idx for i in matched],
                timestamps=timestamps,
                band_boxes_per_frame=boxes,
                band_polarities=pols,
                interior_timestamps=inner,
                presence=mean(obs[i].presence for i in matched),
                common_readings=[
                    [(text, mean(values)) for (_, text), values in votes.items()]
                    for votes in common
                ] if low_rows else [],
                row_readings=[
                    [
                        (text, mean(score))
                        for (_, text), score in votes.items()
                    ]
                    for votes in independent
                ],
                readings=[
                    (obs[i].text, obs[i].confidence)
                    for i in ids
                    if obs[i].text and not any(r.inferred or r.reused for band in obs[i].rows for r in band)
                ],
            )
        )
        if len(events) > 1 and not events[-2].abut_next and cuts is not None:
            previous = events[-2]
            # Some gaps in the chosen path contain many conflicting boxes.
            # Require native evidence before joining across any such gap.
            if (0 < timestamps[0] - previous.last_seen_t <= 0.6
                    and previous.tracks == tracks and len(tracks) == 1):
                j = a - 1
                while j >= 0 and samples[j].timestamp_sec > previous.last_seen_t:
                    if len(samples[j].readings) > 1:
                        previous.check_next = True
                        break
                    j -= 1
    return events


def transcript(
    readings: list[tuple[str, float]], fused: str, confidence: float, verified: bool = False
) -> tuple[str, float]:
    """Select a complete observed path. Correlated synthetic views count only once."""
    if not readings:
        return fused, confidence
    votes = Counter(t for t, c in readings if t and c >= 0.85)
    if not votes:
        return fused, confidence
    best, count = votes.most_common(1)[0]
    majority = count >= 2 and count > len(readings) / 2
    # Narrow separators have asymmetric loss under downsampling. Preserve
    # a repeatedly observed more detailed spelling on a close vote, without
    # inventing a new candidate or changing any letters.
    for text, support in votes.most_common():
        if (
            support >= 2
            and support * 2 >= count
            and len(text) > len(best)
            and len(text.splitlines()) == len(best.splitlines())
            and normalize_for_compare(text) == normalize_for_compare(best)
        ):
            best = text
            break
    scores = [c for t, c in readings if t == best]
    if best == fused:
        # Native readout is the designated quality measurement. Agreement
        # with initial crops is not another chance to pass the user gate.
        return best, confidence
    if fused and confidence >= 0.85 and (
        fused.startswith(best + " ") or fused.endswith(" " + best)
    ):
        # A repeated tight crop cannot corroborate the absence of a
        # separate word outside its field of view.
        return fused, confidence
    if verified and fused:
        # Compare independent acquisition methods, not the number of
        # adjacent frames obtained with an identical initial crop.
        if fused in votes or confidence >= mean(scores):
            return fused, confidence
        # A recovered margin must survive both the refined crop and its
        # independent rescaling. Substitutions have no such spatial support.
        if best and (fused.endswith(best) or fused.startswith(best)):
            return fused, confidence
    if not fused or majority:
        # A novel punctuation insertion from the detailed pass may have
        # stronger local evidence than the lower-resolution first pass.
        if (
            normalize_for_compare(best) == normalize_for_compare(fused)
            and len(fused.strip()) > len(best.strip())
            and confidence >= 0.93
        ):
            return fused, confidence
        return best, mean(scores)
    return fused, confidence


def render(
    events_by_role: dict[RoiRole, list[VisualSubtitleEvent]],
    event_texts,
    settings: OcrSettings,
    duration: float,
    diagnostic=None,
    *,
    pending=None,
    counts=None,
) -> list[SubtitleEntry]:
    """No text comparisons are allowed after path inference."""

    start = max(0.0, settings.start_sec)
    end = duration if duration > 0 else float("inf")
    if settings.end_sec is not None and settings.end_sec > start:
        end = min(end, settings.end_sec)
    by_role = {}
    for role, events in events_by_role.items():
        entries = []
        for i, event in enumerate(events):
            result = event_texts.get((role, i))
            text, conf, _ = result or ("", 0.0, [])
            lo, hi = max(start, event.start_sec), min(end, event.end_sec)
            if entries:
                lo = max(lo, entries[-1].end_sec)
            reason = "accepted"
            if not text:
                reason = "no_readout"
            elif hi <= lo or hi - lo + 0.0001 < settings.min_duration_sec:
                reason = "duration"
            else:
                entry = SubtitleEntry(role, lo, hi, text, conf, min_confidence=settings.min_confidence)
                if getattr(event, "ownership_note", ""):
                    reason = "ownership"
                    entry.review_note = event.ownership_note
                elif entry.below_threshold:
                    reason = "confidence"
                    entry.review_note = f"置信度低于本次识别阈值 {settings.min_confidence:.0%}"
                else:
                    # Keep intermediate disagreements for benchmark diagnostics only.
                    entry.review_note = getattr(event, "review_note", "")
                if reason == "accepted":
                    entries.append(entry)
                elif pending is not None:
                    pending.append(entry)
            if counts is not None:
                counts[reason] = counts.get(reason, 0) + 1
            if diagnostic:
                diagnostic(
                    "decision",
                    role=role,
                    index=i,
                    start=lo,
                    end=hi,
                    text=text,
                    confidence=conf,
                    reason=reason,
                    review=getattr(event, "review_note", ""),
                )
        by_role[role] = entries
    return merge_role_entries(by_role)
