"""Full-source benchmark. Set PYTHONPATH to the checkout under test."""

import argparse
import json
import resource
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, time
from unittest.mock import patch

import subtitle_ocr
from subtitle_ocr.core import (
    OcrEngine,
    SubtitleOcrPipeline,
    ffmpeg,
    find_ffmpeg,
    probe_video,
)
from subtitle_ocr.core.roi_detector import detect_main_subtitle_roi
from subtitle_ocr.models import OcrSettings, RoiRole


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("hz", type=int, choices=[5, 10])
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-confidence", type=float, default=0.90)
    args = parser.parse_args()
    if not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence must be in [0, 1]")
    if args.output.exists():
        parser.error("Choose a new output file for each run")
    root = Path(subtitle_ocr.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    ff = find_ffmpeg()
    settings = OcrSettings(
        sample_fps=args.hz,
        min_duration_sec=0.2,
        min_confidence=args.min_confidence,
        use_gpu=True,
        filter_background_text=True,
        enable_boundary_refine=True,
    )
    print(root, revision, ff, settings, flush=True)
    # A successful exit from "-hwaccel videotoolbox" alone does not prove
    # hardware decoding: FFmpeg can silently negotiate a software format.
    hw = subprocess.run(
        [
            str(ff),
            "-hide_banner",
            "-v",
            "debug",
            "-hwaccel",
            "videotoolbox",
            "-i",
            str(args.video),
            "-frames:v",
            "2",
            "-an",
            "-sn",
            "-dn",
            "-f",
            "null",
            "-",
        ],
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    ).stderr
    if (
        "Format videotoolbox_vld chosen" not in hw
        or "Failed setup for format videotoolbox_vld" in hw
    ):
        raise RuntimeError("VideoToolbox preflight failed")
    before = perf_counter()
    engine = OcrEngine(use_gpu=True, model_variant="medium")
    print(engine.active_backend, flush=True)
    if "Apple GPU" not in engine.active_backend:
        raise RuntimeError("Invalid GPU benchmark")
    pipe = SubtitleOcrPipeline(engine, ff)
    stages = {}
    last = -10

    # Older checkouts use different progress weights.
    marks = getattr(pipe, "progress_marks", (0.46, 0.5, 0.75, 1.0))

    def progress(p, message):
        nonlocal last
        now = perf_counter() - start
        if now - last >= 15 or p == 1:
            print(round(now, 2), round(p, 4), message, flush=True)
            last = now
        for fraction in marks:
            if p >= fraction:
                stages.setdefault(fraction, now)

    hw_args = ffmpeg._hwaccel_args
    modes = []

    def audit_decode(enabled, **kwargs):
        flags = hw_args(enabled, **kwargs)
        modes.append("videotoolbox" in flags)
        return flags

    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    started_at = time()
    start = perf_counter()
    meta = probe_video(args.video, ff)
    location = detect_main_subtitle_roi(args.video, ff, engine, meta=meta)
    located = perf_counter()
    print(location, located - start, flush=True)
    if not location.detected:
        raise RuntimeError(location.reason)
    with patch.object(ffmpeg, "_hwaccel_args", audit_decode):
        entries = pipe.run(
            args.video, {RoiRole.MAIN: location.rect}, settings, on_progress=progress
        )
    done = perf_counter()
    if not modes or not all(modes) or 1.0 not in stages or not entries:
        raise RuntimeError(f"Incomplete run or decoder fallback ({modes.count(False)} software)")
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = {
        "started_at": started_at,
        "child_cpu_s": usage.ru_utime + usage.ru_stime - children.ru_utime - children.ru_stime,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "hardware_requests": len(modes),
        "videotoolbox_preflight": True,
        "pipeline": getattr(pipe, "version", None),
        "revision": revision,
        "source": args.video.name,
        "duration": meta.duration_sec,
        "backend": engine.active_backend,
        "settings": asdict(settings),
        "model_s": start - before,
        "roi_s": located - start,
        "total_s": done - start,
        "stages": stages,
        "roi": location.rect.to_dict(),
        "count": len(entries),
        "stats": asdict(pipe.stats) if hasattr(pipe, "stats") else {},
    }
    print(report, flush=True)
    report["review"] = [
        [e.start_sec, e.end_sec, e.text, e.confidence, e.review_note]
        for e in entries if getattr(e, "review_note", "")
    ]
    report["pending"] = [
        [e.start_sec, e.end_sec, e.text, e.confidence]
        for e in getattr(pipe, "pending_review", [])
    ]
    report["entries"] = [[e.start_sec, e.end_sec, e.text] for e in entries]
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
