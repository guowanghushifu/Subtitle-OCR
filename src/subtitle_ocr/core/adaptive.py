"""Schedule independent measurements before committing to a subtitle path."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import groupby, pairwise
from pathlib import Path

import cv2
import numpy as np

from ..models import OcrSettings, RoiRole, VideoMeta
from . import scan
from .candidates import Layout, dialogue_rows, learn_profiles
from .ffmpeg import stream_roi_frames_sharded
from .observations import Reading, Sample
from .timeline import Evidence, PathEstimate, State, complete_rows, solve

Frames = dict[RoiRole, np.ndarray]
FrameStream = Iterator[tuple[int, float, Frames]]


@dataclass(slots=True)
class Estimate:
    samples: list[Sample]
    rows: list[list[Reading]]
    observations: list[Evidence]
    path: PathEstimate
    prior: list[State] | None
    details: list[dict] | None = None
    profiles: tuple[Layout, ...] = ()


@dataclass(slots=True)
class ScanStats:
    primary: int = 0
    probes: int = 0
    transient: int = 0
    requested: int = 0
    supplemental: int = 0
    windows: int = 0
    decisions_changed: int = 0
    phase_changes: int = 0
    reasons: dict[str, int] = field(default_factory=dict)


def _strokes(frame: np.ndarray) -> np.ndarray:
    thumb = cv2.resize(frame, (384, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)


def _transient(left: np.ndarray, middle: np.ndarray, right: np.ndarray) -> bool:
    # Look for a localized strip of new (or missing) strokes. Movement that
    # affects most of the picture raises the noise floor of the same frame.
    upper = np.maximum(left, right)
    lower = np.minimum(left, right)
    residual = cv2.add(cv2.subtract(middle, upper), cv2.subtract(lower, middle))
    energy = cv2.blur(residual, (12, 6))
    # Estimate the noise floor robustly. A high-contrast caption can
    # raise mean + 5*std above the full 8-bit range all by itself.
    peak = int(energy.max())
    if peak <= 38:
        return False
    histogram = cv2.calcHist([energy], [0], None, [256], [0, 256]).ravel()
    cumulative = histogram.cumsum()
    median = int(cumulative.searchsorted(energy.size * 0.5))
    q75 = int(cumulative.searchsorted(energy.size * 0.75))
    return peak > median + 5 * (q75 - median)


def probe_intervals(
    stream: FrameStream,
    stats: ScanStats,
    record=None,
) -> FrameStream:
    """Join neighbours by grid index, even when decode shards interleave.

    Each shard emits in order. Only an unfinished cell at either end of
    each shard can be outstanding. An odd tick needs just its thumbnail.
    """
    pending = {}
    neighbours = {}

    def emit(mid):
        when, images = pending.pop(mid)
        refs = neighbours.pop(mid, {})
        left, right = refs.get(mid - 1), refs.get(mid + 1)
        stats.probes += len(images)
        selected = {
            role: image
            for role, image in images.items()
            if left is None or right is None or _transient(left[role], _strokes(image), right[role])
        }
        if record:
            record(mid, selected)
            yield mid, when, images
        elif selected:
            stats.transient += len(selected)
            yield mid, when, selected

    for index, ts, frames in stream:
        if index % 2:
            current = {role: _strokes(frame) for role, frame in frames.items()}
            for mid in (index - 1, index + 1):
                refs = neighbours.setdefault(mid, {})
                refs[index] = current
                if mid in pending and (mid == 0 or len(refs) == 2):
                    yield from emit(mid)
            stats.primary += len(frames)
            yield index, ts, frames
        else:
            pending[index] = (ts, frames)
            if len(neighbours.get(index, ())) == 2:
                yield from emit(index)
    for mid in sorted(pending):
        yield from emit(mid)


def _project(base: Estimate, times: list[float]) -> list[State]:
    stamps = [s.timestamp_sec for s in base.samples]
    boundaries = [(a + b) / 2 for a, b in pairwise(stamps)]
    return [base.path.states[bisect_left(boundaries, t)] for t in times]


def estimate(
    samples: list[Sample],
    role: RoiRole,
    settings: OcrSettings,
    duration: float,
    start: float,
    end: float,
    previous: Estimate | None = None,
    *,
    explain: bool = False,
    profiles: tuple[Layout, ...] | None = None,
) -> Estimate:
    # Extra observations are selected *because* they are atypical.
    # Never let this biased population re-fit an established source prior.
    if profiles is None:
        profiles = (
            learn_profiles(samples)
            if role == RoiRole.MAIN and settings.filter_background_text
            else ()
        )
    details = [] if explain else None
    rows = dialogue_rows(
        samples,
        role,
        settings.sample_fps,
        settings.filter_background_text,
        duration,
        details=details,
        profiles=profiles,
    )
    observations = complete_rows(samples, rows)
    times = [s.timestamp_sec for s in samples]
    prior = _project(previous, times) if previous and previous.samples else None
    path = solve(observations, times, start, end, prior)
    return Estimate(samples, rows, observations, path, prior, details, profiles)


def requests(base: Estimate, start: float, end: float, target: int, stats: ScanStats) -> set[int]:
    """Return missing grid points around conflicting runs, bounded by stable evidence."""
    times = [s.timestamp_sec for s in base.samples]
    known = {round((t - start) * target) for t in times}
    wanted = set()
    obs = base.observations
    for state, group in groupby(range(len(times)), key=base.path.states.__getitem__):
        ids = list(group)
        # Union all sources of doubt. A local disagreement must not
        # shadow another issue at the far end of the same cue.
        flagged = set()
        for i in ids:
            reasons = set()
            if obs[i].key != state:
                reasons.add("conflict")
            if base.prior and base.prior[i] != state:
                reasons.add("phase")
            if any(r.inferred for band in obs[i].rows for r in band):
                reasons.add("inferred")
            if state and base.path.margins[i] < 0.055:
                reasons.add("ambiguous")
            if state and len(ids) <= 2:
                reasons.add("sparse")
            if state and obs[i].confidence < 0.85:
                reasons.add("weak")
            if reasons:
                flagged.update(reasons)
                tick = round((times[i] - start) * target)
                radius = round(target * 0.4)
                wanted.update(range(max(0, tick - radius), tick + radius + 1))
        for reason in sorted(flagged):
            stats.reasons[reason] = stats.reasons.get(reason, 0) + 1
    return {k for k in wanted - known if start + k / target < end - 1e-8}


def _intervals(ticks: set[int], rate: int) -> list[tuple[int, int]]:
    """Group seeks when decoding the intervening GOP is cheaper than another seek."""
    merged = []
    for k in sorted(ticks):
        if not merged or k - merged[-1][1] > rate:
            merged.append((k, k + 1))
        else:
            merged[-1] = (merged[-1][0], k + 1)
    return merged


def _supplement(
    stream: Callable,
    targets: dict[RoiRole, set[int]],
    rate: int,
    start: float,
    end: float,
    stats: ScanStats,
    cancel_event=None,
) -> FrameStream:
    ticks = set.union(*targets.values())
    intervals = _intervals(ticks, rate)
    # Charge each seek for a GOP plus pre-roll. Sequential decoding may
    # also run in parallel shards. Only requested ticks reach inference.
    if len(intervals) > 1:
        first, last = intervals[0][0], intervals[-1][1]
        cost = sum(b - a + 2.5 * rate for a, b in intervals)
        if cost >= last - first + 2.5 * rate:
            intervals = [(first, last)]
    for left, right in intervals:
        if cancel_event is not None and cancel_event.is_set():
            return
        # Pre-roll from a common 200 ms cell. The first frame after an input
        # seek may be later than the requested tick for non-integral rates.
        stride = rate // 5
        origin = max(0, (left // stride - 1) * stride)
        stats.windows += 1
        for i, _, frames in stream(
            rate, start + origin / rate, min(end, start + right / rate), False
        ):
            k = origin + i
            selected = {role: im for role, im in frames.items() if k in targets[role]}
            if selected:
                stats.supplemental += len(selected)
                yield k, start + k / rate, selected


def scan_video(
    engine,
    ffmpeg_path: Path,
    video_path: Path,
    meta: VideoMeta,
    pixel_rects: dict,
    settings: OcrSettings,
    start: float,
    end: float | None,
    hdr_lut,
    cancel_event,
    on_progress,
    stats: ScanStats,
    diagnostic=None,
) -> dict[RoiRole, Estimate] | None:
    rate = settings.sample_fps
    span = end - start if end is not None else 1.0

    def stream(stop, hz, lo, hi, ordered):
        return stream_roi_frames_sharded(
            video_path,
            pixel_rects,
            hz,
            ffmpeg_path,
            lo,
            hi,
            meta.duration_sec,
            cancel_event=stop,
            hdr_lut=hdr_lut,
            ordered=ordered,
        )

    triggers = {role: [] for role in pixel_rects}

    def mark(index, selected):
        for role in selected:
            triggers[role].append(index)

    def primary(stop):
        if rate == 5 and meta.fps >= 10:
            yield from probe_intervals(stream(stop, 10, start, end, False), stats)
            return
        if rate == 10 and meta.fps >= 10 and diagnostic:
            # Only an explicit diagnostic run computes the 5 Hz detector
            # requests on the full-rate frames for cache replay.
            source = probe_intervals(stream(stop, 10, start, end, False), ScanStats(), mark)
        else:
            # Cap the filter itself. Decimating its repeated output by
            # rounded frame number can skip a real exposure after a seek.
            hz = min(meta.fps, rate) if meta.fps > 0 else rate
            source = stream(stop, hz, start, end, False)
        for index, ts, images in source:
            if 0 < meta.fps < rate and meta.fps != 5:
                ts = start + index / meta.fps
            stats.primary += len(images)
            yield index * 2 if rate == 10 else index, ts, images

    def detect(frames, progress):
        return scan.detect_samples(
            engine,
            ffmpeg_path,
            video_path,
            meta,
            pixel_rects,
            settings,
            start,
            end,
            span,
            hdr_lut,
            cancel_event,
            progress,
            frames=frames,
        )

    def primary_progress(fraction, message):
        # Probe-triggered detections do not consume nominal timeline ticks.
        if rate == 5 and meta.fps >= 10:
            scanned = stats.primary
            if end is not None:
                fraction = 0.46 * min(0.99, scanned / max(1, span * rate * len(pixel_rects)))
            message = scan._format_stage1_progress_msg(
                scanned, rate, len(pixel_rects), span, end is not None
            )
        on_progress(fraction, message)

    records = detect(primary, primary_progress if on_progress else None)
    if records is None:
        return None
    if end is None:
        end = (
            max((s.timestamp_sec for rs in records.values() for s in rs), default=start)
            + 0.5 / rate
        )
    if on_progress:
        on_progress(0.46, "阶段1/3：检查观测冲突与换句证据")
    estimates = {}
    targets = {}
    target = int(2 * rate)
    for role, samples in records.items():
        if cancel_event is not None and cancel_event.is_set():
            return None
        samples.sort(key=lambda s: s.timestamp_sec)
        common = None
        if rate == 10 and meta.fps >= 10:
            subset = [s for s in samples if s.frame_idx % 4 == 2]
            if subset:
                common = estimate(subset, role, settings, meta.duration_sec, start, end)
        profiles = None
        if (
            rate == 5
            and meta.fps >= 10
            and role == RoiRole.MAIN
            and settings.filter_background_text
        ):
            profiles = learn_profiles([s for s in samples if s.frame_idx % 2])
        base = estimate(
            samples,
            role,
            settings,
            meta.duration_sec,
            start,
            end,
            common,
            explain=bool(diagnostic),
            profiles=profiles,
        )
        if base.prior:
            stats.phase_changes += sum(old != new for old, new in zip(base.prior, base.path.states))
        estimates[role] = base
        targets[role] = set()
        if rate in (5, 10) and meta.fps >= target:
            targets[role] = requests(base, start, end, target, stats)

        if diagnostic:
            diagnostic(
                "initial",
                role=role,
                estimate=base,
                target=target,
                ticks=sorted(targets[role]),
                triggers=triggers[role],
            )
    stats.requested = sum(map(len, targets.values()))
    if not stats.requested:
        return estimates

    def extra(stop):
        def source(hz, lo, hi, ordered):
            return stream(stop, hz, lo, hi, ordered)

        yield from _supplement(source, targets, target, start, end, stats, stop)

    def report(*_):
        if on_progress:
            done = stats.supplemental
            on_progress(
                0.46 + 0.03 * done / stats.requested,
                f"阶段1/3：按需补采 {target} fps ({done}/{stats.requested})",
            )

    report()
    more = detect(extra, report)
    if more is None:
        return None
    for role, added in more.items():
        if cancel_event is not None and cancel_event.is_set():
            return None
        if not added:
            continue
        base = estimates[role]
        combined = sorted(base.samples + added, key=lambda s: s.timestamp_sec)
        updated = estimate(
            combined,
            role,
            settings,
            meta.duration_sec,
            start,
            end,
            base,
            explain=bool(diagnostic),
            profiles=base.profiles,
        )
        by_time = {s.timestamp_sec: state for s, state in zip(combined, updated.path.states)}
        stats.decisions_changed += sum(
            by_time[s.timestamp_sec] != key for s, key in zip(base.samples, base.path.states)
        )
        estimates[role] = updated
    return estimates
