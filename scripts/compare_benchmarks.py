"""Compare a single pair of OCR runs or verify the full alternating benchmark."""

import argparse
import json
from pathlib import Path
from statistics import median


def compare_once(baseline, candidate):
    """Single-pair check. Do not treat this as a repeated measurement."""
    for key in ("source", "duration", "settings", "backend"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Inconsistent {key}")
    if baseline["pipeline"] is not None or candidate["pipeline"] != "v4.3":
        raise ValueError("Supply main first, then V4.3")
    settings = baseline["settings"]
    if settings["start_sec"] != 0 or settings["end_sec"] is not None:
        raise ValueError("A full-source measurement is required")
    for report in (baseline, candidate):
        if (
            report["total_s"] <= 0
            or "1.0" not in report["stages"]
            or not report["videotoolbox_preflight"]
            or not report["entries"]
            or report["count"] != len(report["entries"])
        ):
            raise ValueError("Incomplete benchmark")
    delta = candidate["total_s"] - baseline["total_s"]
    return {
        settings["sample_fps"]: {
            "runs_per_version": 1,
            "main_s": baseline["total_s"],
            "v43_s": candidate["total_s"],
            "delta_s": delta,
            "passed": delta <= 60,
        }
    }


def compare(runs, baseline, candidate):
    if baseline == candidate or len(runs) != 12:
        raise ValueError("Expected two distinct revisions and twelve completed runs")
    ordered = sorted(runs, key=lambda r: r["started_at"])
    first = ordered[0]
    last_end = 0
    groups = {5: [], 10: []}
    for run in ordered:
        if run["started_at"] < last_end:
            raise ValueError("Overlapping runs")
        last_end = run["started_at"] + run["total_s"]
        if any(run[k] != first[k] for k in ("source", "duration", "backend")):
            raise ValueError("Inconsistent source or backend")
        hz = run["settings"]["sample_fps"]
        if hz not in groups or run["settings"] != {**first["settings"], "sample_fps": hz}:
            raise ValueError("Inconsistent OCR settings")
        if (
            run["settings"]["start_sec"] != 0
            or run["settings"]["end_sec"] is not None
            or run["total_s"] <= 0
            or not run["hardware_requests"]
            or not run["videotoolbox_preflight"]
            or not run["count"]
            or len(run["entries"]) != run["count"]
            or "1.0" not in run["stages"]
        ):
            raise ValueError("Incomplete full-source run")
        if run["revision"].startswith(baseline) and run["pipeline"] is None:
            key = "main"
        elif run["revision"].startswith(candidate) and run["pipeline"] == "v4.3":
            key = "v4.3"
        else:
            raise ValueError("Unexpected revision or pipeline")
        groups[hz].append((key, run))

    result = {}
    for hz, pairs in groups.items():
        order = [key for key, _ in pairs]
        if (
            len(order) != 6
            or order[0] == order[2]
            or order[0] != order[4]
            or any(a == b for a, b in zip(order[::2], order[1::2], strict=True))
        ):
            raise ValueError(f"Expected three paired runs with alternating order for {hz} fps")
        timing = {"order": order}
        for engine in ("main", "v4.3"):
            reports = [run for key, run in pairs if key == engine]
            times = [run["total_s"] for run in reports]
            timing[engine] = {
                "times": times,
                "median_s": median(times),
                "model_s": median(run["model_s"] for run in reports),
                "roi_s": median(run["roi_s"] for run in reports),
                "child_cpu_s": median(run["child_cpu_s"] for run in reports),
                "max_rss_mib": max(run["peak_rss_bytes"] for run in reports) / 1024**2,
                "counts": [run["count"] for run in reports],
                "repeatable_text": len({tuple(x[2] for x in r["entries"]) for r in reports}) == 1,
            }
        timing["delta_s"] = timing["v4.3"]["median_s"] - timing["main"]["median_s"]
        timing["passed"] = timing["delta_s"] <= 60
        result[hz] = timing
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument(
        "--once", action="store_true", help="One main report followed by one V4.3 report"
    )
    args = parser.parse_args()
    runs = [json.loads(path.read_text(encoding="utf8")) for path in args.reports]
    if args.once:
        if (
            len(runs) != 2
            or not runs[0]["revision"].startswith(args.baseline)
            or not runs[1]["revision"].startswith(args.candidate)
        ):
            parser.error("Expected a single pair matching --baseline and --candidate")
        results = compare_once(*runs)
    else:
        results = compare(runs, args.baseline, args.candidate)
    print(json.dumps(results, indent=2))
    if not all(r["passed"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
