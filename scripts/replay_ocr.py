"""Opt-in, local observation traces. Replay path inference without OCR or video."""

import argparse
import gzip
import json
import math
from base64 import b64decode, b64encode
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from subtitle_ocr.core.adaptive import ScanStats, estimate, requests
from subtitle_ocr.core.measurements import BoxVisualStats, DetBox
from subtitle_ocr.core.observations import Reading, Sample
from subtitle_ocr.core.pipeline import SubtitleOcrPipeline
from subtitle_ocr.core.revision import propose_cuts
from subtitle_ocr.core.text_merger import normalize_for_compare
from subtitle_ocr.core.timeline import infer_events
from subtitle_ocr.models import OcrSettings, RoiRole


def _encode(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype in (np.uint8, np.uint16):
            return b64encode(obj.tobytes()).decode("ascii")
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def _reading(data, spatial):
    box = data.pop("box")
    box["box"] = np.array(box["box"], np.float32)
    visual = box.pop("visual")
    for key in ("light_fg_bgr", "dark_fg_bgr", "pixel_samples"):
        value = visual[key]
        if isinstance(value, str):
            value = np.frombuffer(b64decode(value), np.uint8)
        visual[key] = np.asarray(value, np.float32)
    box["visual"] = BoxVisualStats(**visual)
    if data["edges"] is not None:
        data["edges"] = np.frombuffer(b64decode(data["edges"]), np.uint16)
    alt = data.pop("alternative")
    stacked = data.pop("stacked")
    return Reading(
        box=DetBox(**box),
        **data,
        alternative=_reading(alt, spatial) if spatial and alt else None,
        stacked=tuple(_reading(r, spatial) for r in stacked) if spatial else (),
    )


class Trace:
    """Write one sample at a time. Contains OCR text and edge masks, no raw images."""

    def includes(self, start, end):
        return not self.window or (start <= self.window[1] and end >= self.window[0])

    def __init__(self, stream, settings, meta, roi, window=None):
        self.window = window
        self.stream = stream
        self.write(
            "source",
            pipeline=SubtitleOcrPipeline.version,
            settings=asdict(settings),
            duration=meta.duration_sec,
            window=window,
            fps=meta.fps,
            roi=roi.to_dict(),
        )

    def write(self, stage, **fields):
        print(
            json.dumps(
                dict(stage=stage, **fields), default=_encode, allow_nan=False, ensure_ascii=False
            ),
            file=self.stream,
        )

    def __call__(self, stage, *, role, estimate=None, **fields):
        if "start" in fields and not self.includes(fields["start"], fields["end"]):
            return
        if estimate is not None:
            fields.update(cost=estimate.path.cost, prior_cost=estimate.path.prior_cost)
            fields["profiles"] = [
                {**asdict(p), "bands": sorted(p.bands)} for p in estimate.profiles
            ]
        self.write(stage, role=role, **fields)
        if estimate is None:
            return
        for i, sample in enumerate(estimate.samples):
            if not self.includes(sample.timestamp_sec, sample.timestamp_sec):
                continue
            margin = estimate.path.margins[i]
            obs = estimate.observations[i]
            self.write(
                "sample",
                role=role,
                pass_name=stage,
                sample=asdict(sample),
                kept=[r.text for r in estimate.rows[i]],
                selection=estimate.details[i] if estimate.details else None,
                observed=obs.text,
                state=estimate.path.states[i],
                alternative=estimate.path.alternatives[i],
                margin=margin if math.isfinite(margin) else None,
                prior=estimate.prior[i] if estimate.prior else None,
            )


def replay_layers(path, refit=False):
    """Replay the final acquisition with the frozen full-source model or a local fit."""
    from subtitle_ocr.core.candidates import Layout, learn_profiles
    from subtitle_ocr.core.layers import Layer

    samples, expected = [], []
    profiles = None
    with gzip.open(path, "rt", encoding="utf8") as stream:
        source = json.loads(next(stream))
        grid = source["fps"] >= 10
        for line in stream:
            item = json.loads(line)
            if item["role"] != RoiRole.MAIN.value:
                continue
            if item["stage"] == "initial":
                grid |= item.get("time_source", "").startswith("packet_pts:")
            if item["stage"] == "resolved" and not refit:
                models = []
                for p in item["profiles"]:
                    p["bands"] = frozenset(p["bands"])
                    models.append(Layer(**p) if "location" in p else Layout(**p))
                profiles = tuple(models)
            if item["stage"] != "sample" or item["pass_name"] != "resolved":
                continue
            raw = item["sample"]
            raw["readings"] = [_reading(r, True) for r in raw["readings"]]
            if raw["screen"]:
                raw["screen"] = np.frombuffer(b64decode(raw["screen"]), np.uint8)
            samples.append(Sample(**raw))
            expected.append(item["observed"])
    if not samples:
        raise ValueError("No resolved MAIN samples in trace window")
    settings = OcrSettings(**source["settings"])
    if refit and settings.filter_background_text:
        # Match scan_video: ambiguous intervals receive extra measurements
        # but must not get extra weight when learning the subtitle layout.
        anchors = samples
        if grid and settings.sample_fps in (5, 10):
            stride = 2 if settings.sample_fps == 5 else 4
            anchors = [s for s in samples if s.frame_idx % stride == stride // 2]
        profiles = learn_profiles(anchors)
    start, end = source.get("window") or (settings.start_sec, settings.end_sec or source["duration"])
    result = estimate(samples, RoiRole.MAIN, settings, source["duration"], start, end,
                      profiles=profiles, explain=True)
    return {"samples": len(samples), "profiles": len(result.profiles),
            "changes": [[sample.timestamp_sec, old, obs.text]
                        for sample, old, obs in zip(samples, expected, result.observations)
                        if old != obs.text]}


def replay(path, spatial=True):
    """Compare the same 10 Hz measurements with and without extra samples."""
    samples = []
    role = RoiRole.MAIN
    triggers = set()
    with gzip.open(path, "rt", encoding="utf8") as stream:
        source = json.loads(next(stream))
        settings = OcrSettings(**source["settings"])
        if source.get("window"):
            raise ValueError("Use --layers with a windowed trace")
        if settings.sample_fps != 10 or source["fps"] < 10:
            raise ValueError("Replay requires a full 10 Hz scan at source rate >= 10")
        for line in stream:
            data = json.loads(line)
            if data["role"] != role.value:
                continue
            if data["stage"] == "initial":
                triggers.update(data["triggers"])
            if data["stage"] != "sample" or data["pass_name"] != "initial":
                continue
            raw = data["sample"]
            mask = raw["screen"]
            samples.append(
                Sample(
                    raw["frame_idx"] // 2,
                    raw["timestamp_sec"],
                    [_reading(r, spatial) for r in raw["readings"]],
                    np.frombuffer(b64decode(mask), np.uint8) if mask and spatial else None,
                    raw.get("source_pts"),
                    raw.get("source_sec"),
                )
            )
    start, end = settings.start_sec, settings.end_sec or source["duration"]

    def run(rows, fps, prior=None, profiles=None):
        return estimate(
            rows,
            role,
            replace(settings, sample_fps=fps),
            source["duration"],
            start,
            end,
            prior,
            profiles=profiles,
        )

    common = run([s for s in samples if s.frame_idx % 2], 5)
    first = run(
        [s for s in samples if s.frame_idx % 2 or s.frame_idx in triggers],
        5,
        profiles=common.profiles,
    )
    wanted = requests(first, start, end, 10, ScanStats())
    selected = triggers | wanted
    added = [s for s in samples if s.frame_idx in wanted]
    adaptive = first
    if added:
        adaptive = run(
            [s for s in samples if s.frame_idx % 2 or s.frame_idx in selected],
            5,
            first,
            first.profiles,
        )
    full = run(samples, 10, adaptive, common.profiles)
    paths = {}
    for name, result in (
        ("common", common),
        ("probes", first),
        ("adaptive", adaptive),
        ("full", full),
    ):
        states, cuts = result.path.states, set()
        if settings.enable_boundary_refine:
            states, cuts = propose_cuts(result.samples, result.observations, states)
        events = infer_events(
            role,
            result.samples,
            result.rows,
            10,
            start,
            end,
            observations=result.observations,
            path=states,
            cuts=cuts,
        )
        paths[name] = {
            "samples": len(result.samples),
            "cost": result.path.cost,
            "prior_cost": result.path.prior_cost,
            "events": [[event.start_sec, event.end_sec, event.readings] for event in events],
            "states": [
                [s.timestamp_sec, key] for s, key in zip(result.samples, result.path.states)
            ],
        }
    return paths


def review_counts(path, annotation):
    """Measure proposal quality separately from final, literal transcription.

    A reference is covered when its normalized row state is chosen for at
    least half its visible time. Use the actual first and second pass traces,
    not a hypothetical replay, to measure the effect of supplementary frames.
    """
    _, offset, _, fps, cues, *_ = annotation
    paths = {"initial": [], "resolved": []}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        source = json.loads(next(stream))
        start = source["settings"]["start_sec"]
        end = source["settings"]["end_sec"] or source["duration"]
        for line in stream:
            item = json.loads(line)
            if item["role"] != RoiRole.MAIN.value:
                continue
            if item["stage"] == "initial":
                requested = [start + k / item["target"] for k in item["ticks"]]
            if item["stage"] == "sample":
                paths[item["pass_name"]].append((item["sample"]["timestamp_sec"], item["state"]))

    def covered(samples):
        matched = set()
        i = 0
        for j, (a, b, text) in enumerate(cues):
            lo, hi = offset + a / fps, offset + b / fps
            expected = [
                normalize_for_compare(t, fold_cjk_variants=True) or t for t in text.splitlines()
            ]
            support = 0.0
            while i < len(samples):
                time, key = samples[i]
                left = (time + samples[i - 1][0]) / 2 if i else start
                right = (time + samples[i + 1][0]) / 2 if i + 1 < len(samples) else end
                if key == expected:
                    support += max(0, min(hi, right) - max(lo, left))
                if right > hi:
                    break
                i += 1
            if support * 2 >= hi - lo - 1e-8:
                matched.add(j)
        return matched

    before, after = covered(paths["initial"]), covered(paths["resolved"])
    reviewed = {
        j
        for j, (a, b, _) in enumerate(cues)
        if any(offset + a / fps <= t < offset + b / fps for t in requested)
    }
    return {
        "gold": len(cues),
        "initial_correct": len(before),
        "resolved_correct": len(after),
        "reviewed": sorted(reviewed),
        "reviewed_errors": sorted(reviewed - before),
        "corrected": sorted(after - before),
        "regressed": sorted(before - after),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--no-spatial", action="store_true", help="Disable alternate crops and companion recovery."
    )
    parser.add_argument(
        "--gold", type=Path, help="Score initial and resolved states recorded in either preset."
    )
    parser.add_argument("--clip", type=int, help="Zero-based index into --gold.")
    parser.add_argument("--layers", choices=["frozen", "refit"])
    args = parser.parse_args()
    if args.layers:
        result = replay_layers(args.trace, args.layers == "refit")
    elif args.gold:
        if args.clip is None:
            parser.error("--gold requires --clip")
        truth = json.loads(args.gold.read_text(encoding="utf8"))[args.clip]
        result = review_counts(args.trace, truth)
    else:
        result = replay(args.trace, not args.no_spatial)
    print(json.dumps(result, ensure_ascii=False))
