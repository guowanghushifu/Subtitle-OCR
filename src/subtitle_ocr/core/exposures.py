"""Map grid times to presentation intervals, without decoding a second time."""

from __future__ import annotations

import itertools
import subprocess
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .ffmpeg import _subprocess_kwargs, _terminate_process, find_ffprobe


@dataclass(frozen=True, slots=True)
class ExposureIndex:
    stream: int
    time_base: str
    pts: tuple[int, ...]
    origin: float
    tick: float

    def at(self, seconds: float) -> int | None:
        # Same half-open convention as fps:round=up. Packet order may be DTS.
        i = bisect_right(self.pts, (seconds + self.origin) / self.tick + 1e-7)
        return self.pts[i - 1] if i else None

    def time(self, pts: int) -> float:
        return self.tick * pts - self.origin


def parse_index(lines):
    pts = []
    meta = {}
    for line in lines:
        tag, *items = line.strip().split("|")
        if tag == "packet":
            if not items or not items[0].startswith("pts="):
                return None
            pts.append(int(items[0][4:]))
        elif tag in ("stream", "format"):
            meta.update(item.split("=", 1) for item in items if "=" in item)
    pts.sort()
    if not pts or any(a == b for a, b in itertools.pairwise(pts)):
        return None
    unit = float(Fraction(meta["time_base"]))
    if unit <= 0:
        return None
    return ExposureIndex(
        int(meta["index"]), meta["time_base"], tuple(pts), float(meta["start_time"]), unit
    )


def index_video(path: Path, ffmpeg: Path, cancel=None, *, start=0.0, end=None):
    """Packet PTS is a proxy for presentation order, not a decoded-frame hash.

    Missing/ambiguous packet timing keeps the grid-only fallback explicit.
    """
    if not path.is_file() or not (ffprobe := find_ffprobe(ffmpeg)):
        return None
    cmd = [
        str(ffprobe),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts:stream=time_base,index:format=start_time",
        "-of",
        "compact",
        str(path),
    ]
    try:
        if end is not None:
            # ffprobe -read_intervals is in the absolute stream clock. A
            # clip of a transport stream may start many hours after PTS 0.
            clock = subprocess.run(
                [
                    str(ffprobe),
                    "-v",
                    "error",
                    "-show_entries",
                    "format=start_time",
                    "-of",
                    "default=nk=1:nw=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
                **_subprocess_kwargs(),
            )
            origin = float(clock.stdout.strip())
            lo = origin + max(0.0, start - 2)
            cmd[-1:-1] = ["-read_intervals", f"{lo:.6f}%{origin + end + 2:.6f}"]
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            **_subprocess_kwargs(),
        ) as proc:
            try:

                def lines():
                    for line in proc.stdout:
                        if cancel and cancel.is_set():
                            return
                        yield line

                index = parse_index(lines())
                if index is not None and not (cancel and cancel.is_set()) and proc.wait() == 0:
                    return index
            finally:
                _terminate_process(proc)
    except (
        OSError,
        KeyError,
        IndexError,
        ValueError,
        ZeroDivisionError,
        subprocess.SubprocessError,
    ):
        pass
    return None


def unique_samples(samples, index):
    if index is None:
        return samples
    kept = []
    seen = set()
    for sample in samples:
        pts = index.at(sample.timestamp_sec)
        if pts is None or pts in seen:
            continue
        seen.add(pts)
        sample.source_pts = pts
        sample.source_sec = index.time(pts)
        kept.append(sample)
    return kept


def novel_ticks(ticks, samples, index, rate, start):
    if index is None:
        return ticks
    used = {s.source_pts for s in samples}
    selected = set()
    for k in sorted(ticks):
        pts = index.at(start + k / rate)
        if pts is not None and pts not in used:
            used.add(pts)
            selected.add(k)
    return selected


def redundant_ticks(index, start, end):
    """Choose the first common exposure even if shards finish out of order."""
    from math import ceil

    if index is None or end is None:
        return set()
    count = ceil((end - start) * 10 - 1e-8)
    redundant = set()
    seen = set()
    for phase in (1, 0):
        for tick in range(phase, count, 2):
            pts = index.at(start + tick * 0.1)
            if pts is None or pts in seen:
                redundant.add(tick)
            else:
                seen.add(pts)
    return redundant
