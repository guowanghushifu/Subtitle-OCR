"""Infer cue identity over a whole sequence before averaging any pixels."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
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


def _missing_rows(shorter: State, longer: State) -> bool:
    """An occlusion may delete rows, but cannot reorder or duplicate them."""
    if len(shorter) >= len(longer):
        return False
    it = iter(longer)
    return all(line in it for line in shorter)


def _cost(obs: Evidence, state: State) -> float:
    if obs.key == state:
        return 0.0
    if not obs.key:
        return 0.42  # A missing detection costs less than a contradiction.
    certainty = (obs.confidence * obs.presence) ** 2
    if not state:
        return 1.5 * certainty
    if _missing_rows(obs.key, state):
        return 0.15 * certainty  # An occluded line is possible.
    if _missing_rows(state, obs.key):
        return 0.85 * certainty
    # A single changed word must retain a nonzero penalty, independent
    # of prefix length. An isolated near match can still be OCR noise.
    similar = len(obs.key) == len(state) and all(
        a == b or text_similarity(a, b) >= 0.75 for a, b in zip(obs.key, state)
    )
    # Simultaneous substitutions in two languages are independent evidence.
    changed = sum(a != b for a, b in zip(obs.key, state))
    return (0.30 * changed if similar else 1.45) * certainty


def _switch_cost(left: Evidence, right: Evidence) -> float:
    """Corroborate a text change by measuring replacement of screen-fixed edges."""
    if not left.key or not right.key:
        return 0.055
    scores = []
    for a, b in zip(left.rows, right.rows):
        if len(a) != 1 or len(b) != 1:
            continue
        x, y = a[0].edges, b[0].edges
        if x is not None and y is not None and min(len(x), len(y)) >= 12:
            shared = np.intersect1d(x, y, assume_unique=True).size
            scores.append(2 * shared / (len(x) + len(y)))
    if not scores:
        return 0.06
    # At a cut the two masks share few edges. Within a static caption,
    # stable glyphs survive even if the recognizer dropped a letter.
    return 0.04 + 0.16 * min(scores) ** 2


def _support(observations: list[Evidence], fps: float) -> list[float]:
    """Combine an instantaneous sighting with elapsed evidence without double counting.

    A readable line can propose an event even if only one exposure samples it.
    Credit the strongest observation once per run, or its integrated support,
    whichever is larger. Empty cells still measure time only.
    """
    weights = [1 / fps] * len(observations)
    for key, group in groupby(range(len(observations)), key=lambda i: observations[i].key):
        if not key:
            continue
        ids = list(group)
        strength = [(observations[i].confidence * observations[i].presence) ** 2 for i in ids]
        peak = max(strength)
        if peak:
            weights[ids[strength.index(peak)]] += max(0.0, 0.2 - sum(strength) / (fps * peak))
    return weights


def infer_path(observations: list[Evidence], fps: float) -> list[State]:
    """Viterbi with costs in seconds. State space is sparse and local."""
    if not observations:
        return []
    radius = max(1, round(0.4 * fps))
    scores = {BLANK: 0.0}
    back = []
    weights = _support(observations, fps)
    for i, obs in enumerate(observations):
        change = _switch_cost(observations[i - 1], obs) if i else 0.0
        states = dict.fromkeys(
            [BLANK, *(o.key for o in observations[max(0, i - radius) : i + radius + 1])]
        )
        # A dropout may be bridged between observations, never extrapolated
        # across an explicitly empty endpoint of the job.
        if not obs.key and i in (0, len(observations) - 1):
            states = {BLANK: None}
        best = min(scores, key=scores.get)
        current, parents = {}, {}
        for state in states:
            stay = scores.get(state, float("inf"))
            switch = scores[best] + change
            parents[state] = state if stay <= switch else best
            current[state] = min(stay, switch) + _cost(obs, state) * weights[i]
        back.append(parents)
        scores = current
    state = min(scores, key=scores.get)
    path = []
    for parents in reversed(back):
        path.append(state)
        state = parents[state]
    return path[::-1]


def infer_events(
    role: RoiRole,
    samples: list[Sample],
    rows: list[list[Reading]],
    fps: float,
    start: float,
    end: float,
) -> list[VisualSubtitleEvent]:
    obs = [observe(row) for row in rows]
    path = infer_path(obs, fps)
    events = []
    for key, group in groupby(range(len(path)), key=path.__getitem__):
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
        inner = timestamps[1:-1] if len(timestamps) >= 4 else timestamps
        if len(inner) > 11:
            inner = [inner[round(i * (len(inner) - 1) / 10)] for i in range(11)]
        events.append(
            VisualSubtitleEvent(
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
                readings=[
                    (obs[i].text, obs[i].confidence)
                    for i in matched
                    if not any(r.inferred for r in rows[i])
                ],
            )
        )
    return events


def transcript(
    readings: list[tuple[str, float]], fused: str, confidence: float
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
        return best, max(confidence, mean(scores))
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
            if result is None:
                continue
            text, conf, _ = result
            if not text or conf < settings.min_confidence:
                continue
            lo, hi = max(start, event.start_sec), min(end, event.end_sec)
            if entries:
                lo = max(lo, entries[-1].end_sec)
            if hi > lo and hi - lo + 0.0001 >= settings.min_duration_sec:
                entries.append(SubtitleEntry(role, lo, hi, text, conf))
        by_role[role] = entries
    return merge_role_entries(by_role)
