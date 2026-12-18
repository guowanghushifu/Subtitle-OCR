"""Run both presets against manually marked frame ranges, never exported SRTs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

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
        if iou < 0.5:
            errors.append(["missing", i, text])
            continue
        used.add(j)
        x, y, actual = results[j]
        if actual != text:
            errors.append(["text", i, text, actual])
        matches.append(
            {
                "index": i,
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


def compare_presets(report):
    """Never let a new hit on one line offset a regression on another."""
    lost, gained, more_extras = [], [], []
    for low, high in zip(report[::2], report[1::2], strict=True):
        if low["clip"] != high["clip"] or (low["hz"], high["hz"]) != (5, 10):
            raise ValueError("Expected paired 5/10 fps results for each clip")
        a, b = [
            {m["index"] for m in clip["matches"] if m["exact"]} for clip in (low, high)
        ]
        lost.extend((low["clip"], i) for i in sorted(a - b))
        gained.extend((high["clip"], i) for i in sorted(b - a))
        small, large = [
            sum(e[0] == "extra" for e in clip["errors"]) for clip in (low, high)
        ]
        if large > small:
            more_extras.append((high["clip"], large - small))
    return {"lost_exact": lost, "gained_exact": gained, "additional_extras": more_extras}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--gold", type=Path, default=Path(__file__).resolve().parents[1] / "tests/ocr_v3_gold.json"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--clips", type=int, nargs="+")
    parser.add_argument("--cpu", action="store_true")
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
    args = parser.parse_args()
    if args.context < 0:
        parser.error("context must be nonnegative")
    ff = find_ffmpeg()
    if not ff:
        parser.error("ffmpeg missing")
    model = OcrEngine(use_gpu=not args.cpu)
    pipe = SubtitleOcrPipeline(model, ff)
    print(model.active_backend, model.model_variant, flush=True)
    report = []
    locations = {}
    for i, (name, start, end, fps, truth, *custom) in enumerate(
        json.loads(args.gold.read_text(encoding="utf8"))
    ):
        if args.clips and i not in args.clips:
            continue
        (video,) = [
            p for p in args.directory.glob(name + "*") if p.suffix.lower() in {".mp4", ".mkv"}
        ]
        meta = probe_video(video, ff)
        if abs(meta.fps - fps) > 0.001 or meta.duration_sec < end:
            raise ValueError(f"Wrong video edition: {video}")
        lo, hi = max(0, start - args.context), min(meta.duration_sec, end + args.context)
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
        for hz in (5, 10):
            t0 = perf_counter()
            entries = (
                []
                if roi is None
                else pipe.run(
                    video,
                    {RoiRole.MAIN: roi},
                    OcrSettings(sample_fps=hz, start_sec=lo, end_sec=hi, use_gpu=not args.cpu),
                )
            )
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
                    "window": [lo, hi],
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
    for hz in (5, 10):
        clips = [c for c in report if c["hz"] == hz]
        matches = [m for c in clips for m in c["matches"]]
        delta = [abs(m[k]) for m in matches for k in ("start_ms", "end_ms")]
        print(
            hz,
            {
                "gold": sum(c["gold"] for c in clips),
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
            },
        )

    print("10 fps vs 5 fps", compare_presets(report))
    if any(c["errors"] for c in report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
