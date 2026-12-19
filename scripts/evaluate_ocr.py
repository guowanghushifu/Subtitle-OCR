"""Run both presets against manually marked frame ranges, never exported SRTs."""

import argparse
import gzip
import json
import sys
import unicodedata
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

if __package__:
    from .ocr_metrics import summary
else:
    from ocr_metrics import summary

from subtitle_ocr.core import OcrEngine, SubtitleOcrPipeline, find_ffmpeg, probe_video
from subtitle_ocr.core.roi_detector import detect_main_subtitle_roi
from subtitle_ocr.models import NormalizedRect, OcrSettings, RoiRole


def evaluate(truth, results, fps):
    matches, errors = [], []
    used = set()
    for i, (a, b, text) in enumerate(truth):
        candidates = []
        for j, (x, y, actual) in enumerate(results):
            if j in used:
                continue
            overlap = max(0.0, min(b, y) - max(a, x))
            candidates.append((overlap / (max(b, y) - min(a, x)), j))
        iou, j = max(candidates, default=(0.0, -1))
        if iou + 1e-9 < 0.5:
            errors.append(["missing", i, text])
            continue
        used.add(j)
        x, y, actual = results[j]
        if actual != text:
            errors.append(["text", i, text, actual])
        matches.append(
            {
                "index": i,
                "result": j,
                "exact": actual == text,
                "short": (b - a) / fps <= 0.5,
                "start_ms": round(1000 * (x - a) / fps, 2),
                "end_ms": round(1000 * (y - b) / fps, 2),
            }
        )
    for j, row in enumerate(results):
        if j not in used:
            errors.append(["extra", row])
    return matches, errors


def content_metrics(truth, results, matches):
    """Separate fragments and merged spans from independent false alarms.

    Use at least half the shorter interval to ignore small boundary jitter.
    The primary one-to-one IoU metric is unchanged.
    """
    references = [0] * len(truth)
    predictions = [0] * len(results)
    exact_overlaps = []
    for i, (a, b, _) in enumerate(truth):
        for j, (x, y, _) in enumerate(results):
            overlap = min(b, y) - max(a, x)
            if overlap > 0 and 2 * overlap >= min(b - a, y - x):
                references[i] += 1
                predictions[j] += 1
                if truth[i][2] == results[j][2]:
                    exact_overlaps.append((i, j))

    def punctuation(text):
        return "".join(c for c in text if unicodedata.category(c).startswith("P"))

    pairs = [(truth[m["index"]][2], results[m["result"]][2]) for m in matches]
    return {
        # Content-only: tolerate timing jitter, but a duplicate, partial
        # split or merged neighbour disqualifies the entire reference.
        "unique_exact": sum(
            references[i] == predictions[j] == 1 for i, j in exact_overlaps
        ),
        "splits": sum(n > 1 for n in references),
        "merges": sum(n > 1 for n in predictions),
        "independent_extras": predictions.count(0),
        "fewer_lines": sum(a.count("\n") > b.count("\n") for a, b in pairs),
        "punctuation_mismatch": sum(punctuation(a) != punctuation(b) for a, b in pairs),
    }


def compare_presets(report):
    """Never let a new hit on one line offset a regression on another."""
    lost, gained, more_extras = [], [], []
    for low, high in zip(report[::2], report[1::2], strict=True):
        if low["clip"] != high["clip"] or (low["hz"], high["hz"]) != (5, 10):
            raise ValueError("Expected paired 5/10 fps results for each clip")
        a, b = [{m["index"] for m in clip["matches"] if m["exact"]} for clip in (low, high)]
        lost.extend((low["clip"], i) for i in sorted(a - b))
        gained.extend((high["clip"], i) for i in sorted(b - a))
        small, large = [sum(e[0] == "extra" for e in clip["errors"]) for clip in (low, high)]
        if large > small:
            more_extras.append((high["clip"], large - small))
    return {"lost_exact": lost, "gained_exact": gained, "additional_extras": more_extras}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--gold", type=Path, default=Path(__file__).resolve().parents[1] / "tests/ocr_gold.json"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--clips", type=int, nargs="+")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--hz", type=int, choices=[5, 10], help="Run a single preset.")
    parser.add_argument(
        "--auto-roi",
        action="store_true",
        help="Detect the main ROI once per source, using the same detector as the GUI.",
    )
    parser.add_argument(
        "--context",
        type=float,
        default=0,
        help="Also process this many seconds on both sides. Only score marked frames.",
    )
    parser.add_argument(
        "--trace-dir", type=Path, help="Write compressed local OCR observations for replay."
    )
    parser.add_argument(
        "--whole",
        action="store_true",
        help="Learn from the whole source before scoring marked windows.",
    )
    parser.add_argument("--trace-window", type=float, nargs=2, metavar=("START", "END"))
    args = parser.parse_args()
    if args.trace_window and (not args.trace_dir or not 0 <= args.trace_window[0] < args.trace_window[1]):
        parser.error("Supply --trace-dir and a nonempty --trace-window in seconds")
    if args.output and args.output.resolve() == args.gold.resolve():
        parser.error("Choose an output path separate from the annotations")
    if args.trace_dir:
        if __package__:
            from .replay_ocr import Trace
        else:
            from replay_ocr import Trace

        args.trace_dir.mkdir(parents=True, exist_ok=True)
    if args.context < 0:
        parser.error("context must be nonnegative")
    ff = find_ffmpeg()
    if not ff:
        parser.error("ffmpeg missing")
    model = OcrEngine(use_gpu=not args.cpu)
    pipe = SubtitleOcrPipeline(model, ff)
    print(model.active_backend, model.model_variant, flush=True)
    rates = (args.hz,) if args.hz else (5, 10)
    report = []
    locations = {}
    cached = {}
    for i, (name, start, end, fps, truth, *custom) in enumerate(
        json.loads(args.gold.read_text(encoding="utf8"))
    ):
        if args.clips and i not in args.clips:
            continue
        videos = [
            p for p in args.directory.glob(name + "*") if p.suffix.lower() in {".mp4", ".mkv"}
        ]
        if len(videos) != 1:
            parser.error(f"Expected one video for {name!r}, found {len(videos)}")
        video = videos[0]
        meta = probe_video(video, ff)
        if abs(meta.fps - fps) > 0.001 or meta.duration_sec < end:
            raise ValueError(f"Wrong video edition: {video}")
        lo, hi = max(0, start - args.context), min(meta.duration_sec, end + args.context)
        if args.whole:
            lo, hi = 0.0, meta.duration_sec
        if args.auto_roi:
            if video not in locations:
                t0 = perf_counter()
                result = detect_main_subtitle_roi(video, ff, model, meta=meta)
                locations[video] = result.rect if result.detected else None
                print(
                    name,
                    "auto ROI",
                    locations[video],
                    result.reason,
                    round(perf_counter() - t0, 2),
                    flush=True,
                )
            roi = locations[video]
        else:
            roi = NormalizedRect(*(custom[0] if custom else (0.05, 0.80, 0.90, 0.18)))
        for hz in rates:
            t0 = perf_counter()
            key = (video, hz, lo, hi, tuple(roi.to_dict().values()) if roi else None)
            reused = key in cached
            if reused:
                entries, stats = cached[key]
            elif roi is None:
                entries, stats = [], {}
            else:
                settings = OcrSettings(
                    sample_fps=hz, start_sec=lo, end_sec=hi, use_gpu=not args.cpu
                )
                with ExitStack() as stack:
                    stream = None
                    if args.trace_dir:
                        trace = args.trace_dir / f"{i}-{hz}.jsonl.gz"
                        stream = stack.enter_context(gzip.open(trace, "wt", encoding="utf8"))
                    entries = pipe.run(
                        video,
                        {RoiRole.MAIN: roi},
                        settings,
                        diagnostic=Trace(stream, settings, meta, roi, args.trace_window) if stream else None,
                    )
                stats = asdict(pipe.stats)
                if args.whole:
                    cached[key] = entries, stats
            peak_mb = None
            if sys.platform != "win32":
                import resource

                scale = 1024**2 if sys.platform == "darwin" else 1024
                peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)
            elapsed = round(perf_counter() - t0, 2)
            rows = [
                [
                    round((max(start, e.start_sec) - start) * fps, 3),
                    round((min(end, e.end_sec) - start) * fps, 3),
                    e.text,
                ]
                for e in entries
                if e.end_sec > start + 1e-6 and e.start_sec < end - 1e-6
            ]
            matches, errors = evaluate(truth, rows, fps)
            if roi is None:
                errors.append(["roi_failed", name])
            print(i, hz, elapsed, len(matches), len(truth), errors, flush=True)
            report.append(
                {
                    "clip": i,
                    "roi": roi.to_dict() if roi else None,
                    "auto_roi": args.auto_roi,
                    "hz": hz,
                    "backend": model.active_backend,
                    "seconds": elapsed,
                    "process_peak_mib": peak_mb,
                    "sample_counts": stats if not reused else {},
                    "reused": reused,
                    "window": [lo, hi],
                    "scored": [start, end],
                    "content": content_metrics(truth, rows, matches),
                    "ordered": summary(truth, rows, fps, end-start),
                    "total_entries": len(entries),
                    "gold": len(truth),
                    "short_gold": sum((b - a) / fps <= 0.5 for a, b, _ in truth),
                    "matches": matches,
                    "errors": errors,
                    "results": rows,
                }
            )
            if args.output:
                args.output.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
                )
    if not report:
        parser.error("no test clips selected")
    for hz in rates:
        clips = [c for c in report if c["hz"] == hz]
        matches = [m for c in clips for m in c["matches"]]
        duration = sum(c["scored"][1] - c["scored"][0] for c in clips)
        metrics = {k: sum(c["content"][k] for c in clips) for k in clips[0]["content"]}
        delta = [abs(m[k]) for m in matches for k in ("start_ms", "end_ms")]
        print(
            hz,
            {
                "gold": sum(c["gold"] for c in clips),
                **metrics,
                "independent_extras_per_hour": round(
                    metrics["independent_extras"] * 3600 / duration, 2
                ),
                "found": len(matches),
                "missing": sum(c["gold"] for c in clips) - len(matches),
                "roi_failed": sum(c["roi"] is None for c in clips),
                "extra": sum(len(c["results"]) - len(c["matches"]) for c in clips),
                "exact": sum(m["exact"] for m in matches),
                "short_gold": sum(c["short_gold"] for c in clips),
                "short_found": sum(m["short"] for m in matches),
                "short_exact": sum(m["short"] and m["exact"] for m in matches),
                "mae_ms": round(sum(delta) / len(delta), 2) if delta else None,
                "max_error_ms": max(delta, default=None),
                "seconds": round(sum(c["seconds"] for c in clips), 2),
                "scans": {
                    name: sum(c["sample_counts"].get(name, 0) for c in clips)
                    for name in (
                        "primary",
                        "probes",
                        "transient",
                        "supplemental",
                        "decisions_changed",
                    )
                },
            },
        )

    if not args.hz:
        print("10 fps vs 5 fps", compare_presets(report))
    if any(c["errors"] for c in report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
