"""Schedule independent measurements before committing to a subtitle path."""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import groupby, pairwise
from pathlib import Path

import cv2
import numpy as np

from ..models import OcrSettings, RoiRole, VideoMeta
from . import exposures, progress, scan
from .candidates import Layout, dialogue_rows, learn_profiles
from .ffmpeg import stream_roi_frames_sharded
from .observations import Reading, Sample
from .sampling import thumbnail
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
    disputed: set[int] = field(default_factory=set)
    # Preserve low-rate readings before denser sampling changes the selected rows.
    low_rows: dict[float, Evidence] | None = None


@dataclass(slots=True)
class ScanStats:
    initial_reads: int = 0
    reused: int = 0
    rereads: int = 0
    primary: int = 0
    probes: int = 0
    transient: int = 0
    requested: int = 0
    supplemental: int = 0
    windows: int = 0
    decisions_changed: int = 0
    phase_changes: int = 0
    time_source: str = "grid"
    duplicates: int = 0
    deferred: int = 0
    ambiguous_layers: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    decisions: dict[str, int] = field(default_factory=dict)


def _strokes(frame: np.ndarray) -> np.ndarray:
    gray = thumbnail(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (384, 48))
    return cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)


def _transient(left: np.ndarray, middle: np.ndarray, right: np.ndarray) -> bool:
    # Look for a localized strip of new (or missing) strokes. Movement that
    # affects most of the picture raises the noise floor of the same frame.
    # Allow a one-pixel displacement of a background edge. For a
    # disappearance search for the *old* strokes in the middle frame,
    # rather than eroding the references (which would erase fine text).
    upper = cv2.dilate(np.maximum(left, right), None)
    lower = np.minimum(left, right)
    residual = cv2.add(cv2.subtract(middle, upper), cv2.subtract(lower, cv2.dilate(middle, None)))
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
        profiles = learn_profiles(samples) if settings.filter_background_text else ()
    details = [] if explain else None
    disputed = set()
    rows = dialogue_rows(
        samples,
        role,
        settings.sample_fps,
        settings.filter_background_text,
        duration,
        details=details,
        disputed=disputed,
        profiles=profiles,
    )
    observations = complete_rows(samples, rows)
    times = [s.timestamp_sec for s in samples]
    prior = _project(previous, times) if previous and previous.samples else None
    path = solve(observations, times, start, end, prior)
    result = Estimate(samples, rows, observations, path, prior, details, profiles, disputed)
    if previous and settings.sample_fps == 10:
        result.low_rows = previous.low_rows if previous.low_rows is not None else {
            s.timestamp_sec: obs
            for s, obs, state in zip(previous.samples, previous.observations, previous.path.states)
            if obs.key and obs.key == state
        }
    return result


def requests(base: Estimate, start: float, end: float, target: int, stats: ScanStats) -> set[int]:
    """Return missing grid points around conflicting runs, bounded by stable evidence."""
    times = [s.timestamp_sec for s in base.samples]
    known = {round((t - start) * target) for t in times}
    priorities = {}
    obs = base.observations
    for state, group in groupby(range(len(times)), key=base.path.states.__getitem__):
        ids = list(group)
        # Union all sources of doubt. A local disagreement must not
        # shadow another issue at the far end of the same cue.
        flagged = set()
        # A whole row can vanish from every initial detection. Check for a
        # temporary drop between two multi-row cues, even when the remaining
        # row is perfectly legible and its own path has a high margin.
        before, after = ids[0] - 1, ids[-1] + 1
        while (
            state and before >= 0 and not base.path.states[before]
            and times[ids[0]] - times[before] < 1
        ):
            before -= 1
        while (
            state and after < len(times) and not base.path.states[after]
            and times[after] - times[ids[-1]] < 1
        ):
            after += 1
        missing_row = (
            bool(state) and before >= 0 and after < len(times)
            and len(base.path.states[before]) > len(state)
            and len(base.path.states[after]) > len(state)
        )
        for i in ids:
            reasons = set()
            if missing_row:
                reasons.add("missing_row")
            if obs[i].key != state:
                reasons.add("conflict")
            # A denser grid normally moves a clear transition. Spend
            # additional decoding on genuinely contested phase changes.
            if (
                base.prior
                and base.prior[i] != state
                and (
                    obs[i].key != state
                    or base.path.margins[i] < 0.055
                    or (state and len(ids) <= 2)
                )
            ):
                reasons.add("phase")
            if any(r.inferred for band in obs[i].rows for r in band):
                reasons.add("inferred")
            if state and base.path.margins[i] < 0.055:
                reasons.add("ambiguous")
            if state and len(ids) <= 2:
                reasons.add("sparse")
            if state and obs[i].confidence < 0.85:
                reasons.add("weak")
            if i in base.disputed:
                reasons.add("layer")
            if (
                not state
                and any(r.confidence >= 0.90 and r.presence >= 0.55 for r in base.rows[i])
            ):
                reasons.add("rejected")
            if reasons:
                flagged.update(reasons)
                tick = round((times[i] - start) * target)
                priority = (
                    4
                    if reasons & {"sparse", "rejected"}
                    else 3
                    if reasons & {"conflict", "layer", "inferred", "missing_row"}
                    else 2
                    if reasons - {"phase"}
                    else 1
                )
                for k in (tick - 1, tick + 1):
                    if k >= 0 and k not in known and start + k / target < end - 1e-8:
                        priorities[k] = max(priorities.get(k, 0), priority)
        for reason in sorted(flagged):
            stats.reasons[reason] = stats.reasons.get(reason, 0) + 1
    # Cap extra full detections per minute. Resolve spatial/CTC disputes
    # separately using the native-rate frames already read by stage 2.
    budget = max(12, round((end - start) * 0.22))
    # Favour neighbouring requests and distribute ties over the whole
    # source. A noisy opening must not starve late short events.
    blocks = {}
    for k in sorted(priorities):
        key = (
            priorities[k],
            int(k - 2 in priorities) + int(k + 2 in priorities),
            k // (60 * target),
        )
        blocks.setdefault(key, []).append(k)
    ranked = [
        k
        for _, _, _, k in sorted(
            (-priority, -near, order, k)
            for (priority, near, _), ticks in blocks.items()
            for order, k in enumerate(ticks)
        )
    ]
    stats.deferred += max(0, len(ranked) - budget)
    return set(ranked[:budget])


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
    frame_bytes=0,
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
    if len(intervals) > 4:
        # Short seeks used to serialize decoder startup and leave the GPU
        # idle. Bound both pending intervals and the number of retained images.
        stride = rate // 5

        def fetch(bounds):
            left, right = bounds
            origin = max(0, (left // stride - 1) * stride)
            result = []
            if cancel_event is not None and cancel_event.is_set():
                return result
            for i, _, images in stream(
                rate, start + origin / rate, min(end, start + right / rate), False
            ):
                k = origin + i
                if k < left or k >= right:
                    continue
                selected = {r: im for r, im in images.items() if k in targets[r]}
                if selected:
                    result.append((k, start + k / rate, selected))
            return result

        # Only selected frames survive fetch(). Charge the memory budget
        # for those frames, not for the elapsed time between them. A sparse
        # request spanning a GOP should incur only one seek and pre-roll.
        capacity = max(1, (64 * 1024**2) // max(frame_bytes, 1))
        ordered = sorted(ticks)

        def chunks():
            for a, b in intervals:
                lo, hi = bisect_left(ordered, a), bisect_left(ordered, b)
                for i in range(lo, hi, capacity):
                    yield ordered[i], ordered[min(i + capacity, hi) - 1] + 1

        work = chunks()
        pending = deque()
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="Review") as pool:
            while cancel_event is None or not cancel_event.is_set():
                while len(pending) < 4 and (bounds := next(work, None)) is not None:
                    pending.append(pool.submit(fetch, bounds))
                    stats.windows += 1
                if not pending:
                    return
                for item in pending.popleft().result():
                    stats.supplemental += len(item[2])
                    yield item
        return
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
            if not left <= k < right:
                continue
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
    partial = end if end is not None and end < meta.duration_sec else None
    index = exposures.index_video(video_path, ffmpeg_path, cancel_event, start=start, end=partial)
    redundant = exposures.redundant_ticks(index, start, end) if rate in (5, 10) else set()
    if index:
        stats.time_source = f"packet_pts:v{index.stream}:{index.time_base}:{index.origin}"
    grid = meta.fps >= 10 or index is not None

    def stream(stop, hz, lo, hi, ordered):
        # A non-grid seek can discard the exposure covering lo. Decode
        # from a preceding cell, preserving the original phase.
        pre = min(int(lo * hz + 1e-8), int(hz)) if index and lo == start else 0
        hw_kwargs: dict[str, object] = {}
        if not settings.use_gpu:
            hw_kwargs["use_hwaccel"] = False
        if getattr(settings, "gpu_device_id", -1) >= 0:
            hw_kwargs["gpu_device_id"] = int(settings.gpu_device_id)
        source = stream_roi_frames_sharded(
            video_path,
            pixel_rects,
            hz,
            ffmpeg_path,
            lo - pre / hz,
            hi,
            meta.duration_sec,
            cancel_event=stop,
            hdr_lut=hdr_lut,
            ordered=ordered,
            **hw_kwargs,
        )

        for k, t, images in source:
            if k >= pre:
                yield k - pre, (lo + (k - pre) / hz if pre else t), images

    triggers = {role: [] for role in pixel_rects}

    def mark(index, selected):
        for role in selected:
            triggers[role].append(index)

    def primary_grid(stop):
        if rate == 5 and grid:
            yield from probe_intervals(stream(stop, 10, start, end, False), stats)
            return
        if rate == 10 and grid:
            # Simulate the adaptive 5 Hz acquisition without a second decode.
            source = probe_intervals(stream(stop, 10, start, end, False), ScanStats(), mark)
        else:
            # Cap the filter itself. Decimating its repeated output by
            # rounded frame number can skip a real exposure after a seek.
            hz = min(meta.fps, rate) if meta.fps > 0 else rate
            source = stream(stop, hz, start, end, False)
        for frame_index, ts, images in source:
            if index is None and 0 < meta.fps < rate and meta.fps != 5:
                ts = start + frame_index / meta.fps
            stats.primary += len(images)
            yield frame_index * 2 if rate == 10 else frame_index, ts, images

    def primary(stop):
        for k, t, images in primary_grid(stop):
            if (k // 2 if rate == 10 else k) in redundant:
                stats.duplicates += len(images)
                continue
            yield k, t, images

    def detect(frames, callback):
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
            callback,
            frames=frames,
            stats=stats,
            **({"trace_frame": diagnostic.includes} if hasattr(diagnostic, "includes") else {}),
            reuse=frames is primary and grid and rate in (5, 10),
        )

    def primary_progress(*_):
        # Count grid positions before PTS deduplication, excluding extra probes.
        hz = rate if grid or meta.fps <= 0 else min(rate, meta.fps)
        scanned = stats.primary
        fraction = min(0.99, scanned / max(1, span * hz * len(pixel_rects)))
        on_progress(
            progress.SCAN_END * fraction,
            scan._format_stage1_progress_msg(scanned, hz, len(pixel_rects), span, end is not None),
        )

    records = detect(primary, primary_progress if on_progress else None)
    if records is None:
        return None
    if end is None:
        end = (
            max((s.timestamp_sec for rs in records.values() for s in rs), default=start)
            + 0.5 / rate
        )
    if on_progress:
        on_progress(progress.SCAN_END, "阶段 1/3：分析字幕样式与换句位置")
    estimates = {}
    targets = {}
    target = int(2 * rate)
    for role, samples in records.items():
        if cancel_event is not None and cancel_event.is_set():
            return None
        samples.sort(key=lambda s: s.timestamp_sec)
        common = None
        profiles = None
        if grid and rate in (5, 10):
            # Retain the public 5 Hz exposure when a VFR hold hits both phases.
            stride = 2 if rate == 5 else 4
            anchors = [s for s in samples if s.frame_idx % stride == stride // 2]
            others = [s for s in samples if s.frame_idx % stride != stride // 2]
            unique = exposures.unique_samples(anchors + others, index)
            stats.duplicates += len(samples) - len(unique)
            samples = sorted(unique, key=lambda s: s.timestamp_sec)
            anchors = [s for s in samples if s.frame_idx % stride == stride // 2]
            if settings.filter_background_text:
                profiles = learn_profiles(anchors)
            if rate == 10:
                trigger_set = set(triggers[role])
                low = [s for s in samples if s.frame_idx % 4 or s.frame_idx // 2 in trigger_set]
                if low:
                    first = estimate(
                        low, role, settings, meta.duration_sec, start, end, profiles=profiles
                    )
                    wanted = requests(first, start, end, 10, ScanStats())
                    selected = trigger_set | wanted
                    subset = [s for s in samples if s.frame_idx % 4 or s.frame_idx // 2 in selected]
                    common = (
                        first
                        if len(subset) == len(low)
                        else estimate(
                            subset,
                            role,
                            settings,
                            meta.duration_sec,
                            start,
                            end,
                            first,
                            profiles=profiles,
                        )
                    )
                    # This is the final simulated 5 fps path, including supplemental points.
                    common.low_rows = None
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
        stats.ambiguous_layers += len(base.disputed)
        if base.prior:
            stats.phase_changes += sum(old != new for old, new in zip(base.prior, base.path.states))
        estimates[role] = base
        targets[role] = set()
        if rate in (5, 10) and (meta.fps >= target or index is not None):
            targets[role] = exposures.novel_ticks(
                requests(base, start, end, target, stats), samples, index, target, start
            )

        if diagnostic:
            diagnostic(
                "initial",
                role=role,
                estimate=base,
                target=target,
                ticks=sorted(targets[role]),
                triggers=triggers[role],
                time_source=stats.time_source,
                roi_pixels=pixel_rects[role],
                grid_origin=start,
            )
    stats.requested = sum(map(len, targets.values()))
    if not stats.requested:
        return estimates

    def extra(stop):
        def source(hz, lo, hi, ordered):
            return stream(stop, hz, lo, hi, ordered)

        frame_bytes = sum(w * h * 3 for _, _, w, h in pixel_rects.values())
        yield from _supplement(source, targets, target, start, end, stats, stop, frame_bytes)

    last_reported = -1

    def report(*_):
        nonlocal last_reported
        if on_progress and last_reported != stats.supplemental:
            done = stats.supplemental
            last_reported = done
            on_progress(
                progress.fraction(progress.SCAN_END, progress.SUPPLEMENT_END, done, stats.requested),
                f"阶段 1/3：复查疑难片段（{target} fps · {done}/{stats.requested} 个采样点）",
            )

    report()
    more = detect(extra, report)
    if more is None:
        return None
    report()
    for role, added in more.items():
        if cancel_event is not None and cancel_event.is_set():
            return None
        if not added:
            continue
        base = estimates[role]
        combined = sorted(
            base.samples + exposures.unique_samples(added, index), key=lambda s: s.timestamp_sec
        )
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
