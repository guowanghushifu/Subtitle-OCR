"""CLI & GUI entry point for SubtitleOCR (including --self-check for packaged verification)."""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np


def run_self_check() -> int:
    """Verify offline PP-OCRv6 small & medium models, OCR inference, latency, and FFmpeg."""
    from .config import get_bundled_model_dir, load_config
    from .constants import APP_VERSION, OCR_MODEL_VARIANTS
    from .core.ffmpeg import find_ffmpeg
    from .core.ocr_engine import OcrEngine

    print(f"[CHECK] App version: v{APP_VERSION}")
    cfg = load_config()
    img = np.full((120, 560, 3), 245, dtype=np.uint8)
    cv2.putText(img, "SubtitleOCR SelfCheck 2026", (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)

    for variant in OCR_MODEL_VARIANTS:
        model_dir = get_bundled_model_dir(variant)
        print(f"[CHECK] Model ({variant}) directory: {model_dir}")
        if not model_dir.exists():
            print(f"[FAIL] Bundled model directory not found: {model_dir}", file=sys.stderr)
            return 1

        engine = OcrEngine(
            use_gpu=cfg.ocr_settings.use_gpu,
            model_variant=variant,
            cpu_threads=cfg.ocr_settings.cpu_threads,
            model_dir=model_dir,
        )
        t0 = time.perf_counter()
        text, conf = engine.recognize(img, min_confidence=0.5)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[CHECK] ({variant}) backend={engine.active_backend}, "
            f"latency={dt_ms:.1f}ms, text={text!r}, conf={conf:.4f}"
        )
        if "SubtitleOCR" not in text:
            print(f"[FAIL] Synthetic OCR recognition failed for variant={variant}", file=sys.stderr)
            return 2

    ffmpeg_path = find_ffmpeg(cfg.custom_ffmpeg_path)
    print(f"[CHECK] FFmpeg path: {ffmpeg_path if ffmpeg_path else 'NOT FOUND (external dependency)'}")
    print("[PASS] SubtitleOCR self-check succeeded")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="subtitle-ocr", add_help=True)
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run headless offline model, OCR, and FFmpeg check and exit.",
    )
    args, remaining = parser.parse_known_args(argv)

    if args.self_check:
        return run_self_check()

    from .app import run_gui

    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    return run_gui([sys.argv[0], *remaining])


if __name__ == "__main__":
    raise SystemExit(main())
