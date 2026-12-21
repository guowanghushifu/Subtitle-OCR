"""CLI & GUI entry point for SubtitleOCR (including --self-check for packaged verification)."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def _ensure_cli_streams(*, attach_console: bool = True) -> None:
    """Ensure stdout/stderr are writable for frozen Windows GUI executables running CLI checks."""
    if sys.platform != "win32":
        return
    # A windowed EXE can inherit redirected streams using the runner's ANSI
    # code page. Backend labels and model paths can contain non-ASCII text.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="backslashreplace")
            except (OSError, ValueError):
                pass
    if sys.stdout is not None and sys.stderr is not None:
        return
    attached = False
    if attach_console:
        try:
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                attached = bool(windll.kernel32.AttachConsole(-1))  # ATTACH_PARENT_PROCESS
        except Exception:
            attached = False

    target = "CONOUT$" if attached else os.devnull
    if sys.stdout is None:
        try:
            sys.stdout = open(target, "w", encoding="utf-8", errors="replace", buffering=1)
        except OSError:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        try:
            sys.stderr = open(target, "w", encoding="utf-8", errors="replace", buffering=1)
        except OSError:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")


def run_self_check(log_path: Path | None = None) -> int:
    """Verify offline PP-OCRv6 small & medium models, OCR inference, Qt GUI deps, GPU, and FFmpeg."""
    _ensure_cli_streams(attach_console=(log_path is None))
    from .config import get_bundled_model_dir, load_config
    from .constants import APP_VERSION, OCR_MODEL_VARIANTS
    from .core.ffmpeg import _hwaccel_args, find_ffmpeg, ocr_decode_options
    from .core.ocr_engine import OcrEngine
    from .core.win_gpu import enumerate_windows_gpus

    log_lines: list[str] = []

    def _emit(msg: str, *, err: bool = False) -> None:
        log_lines.append(msg)
        stream = sys.stderr if err else sys.stdout
        if stream is not None:
            try:
                print(msg, file=stream, flush=True)
            except (OSError, UnicodeEncodeError):
                # The UTF-8 log retains the original message even for fixed-encoding streams.
                pass

    def _flush_log() -> None:
        if log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            except OSError:
                pass

    try:
        _emit(f"[CHECK] App version: v{APP_VERSION}")
        cfg = load_config()
        if sys.platform == "win32":
            adapters = enumerate_windows_gpus(include_software=False)
            if adapters:
                summary = ", ".join(a.display_label() for a in adapters)
                _emit(f"[CHECK] Windows hardware GPUs: {summary}")
            else:
                _emit("[CHECK] Windows hardware GPUs: none detected (will fall back to CPU)")

        img = np.full((120, 560, 3), 245, dtype=np.uint8)
        cv2.putText(
            img,
            "SubtitleOCR SelfCheck 2026",
            (24, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (10, 10, 10),
            2,
        )

        for variant in OCR_MODEL_VARIANTS:
            model_dir = get_bundled_model_dir(variant)
            _emit(f"[CHECK] Model ({variant}) directory: {model_dir}")
            if not model_dir.exists():
                _emit(f"[FAIL] Bundled model directory not found: {model_dir}", err=True)
                return 1

            engine = OcrEngine(
                use_gpu=cfg.ocr_settings.use_gpu,
                model_variant=variant,
                cpu_threads=cfg.ocr_settings.cpu_threads,
                model_dir=model_dir,
                gpu_device_id=cfg.ocr_settings.gpu_device_id,
            )
            t0 = time.perf_counter()
            text, conf = engine.recognize(img, min_confidence=0.5)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _emit(
                f"[CHECK] ({variant}) backend={engine.active_backend}, "
                f"async_gpu={engine.supports_async_gpu_pipeline}, "
                f"latency={dt_ms:.1f}ms, text={text!r}, conf={conf:.4f}"
            )
            engine.release_cached_sessions(keep_rec=0, keep_det=0)
            if "SubtitleOCR" not in text:
                _emit(f"[FAIL] Synthetic OCR recognition failed for variant={variant}", err=True)
                return 2

        ffmpeg_path = find_ffmpeg(cfg.custom_ffmpeg_path)
        _emit(
            f"[CHECK] FFmpeg path: {ffmpeg_path if ffmpeg_path else 'NOT FOUND (external dependency)'}"
        )
        options = ocr_decode_options(cfg.ocr_settings.use_gpu, cfg.ocr_settings.gpu_device_id)
        hw_flags = _hwaccel_args(**options)
        _emit(f"[CHECK] FFmpeg hwaccel args: {' '.join(hw_flags) if hw_flags else 'software (CPU)'}")

        # Verify PySide6 GUI and QtMultimedia modules load cleanly inside frozen bundles.
        from PySide6 import QtCore, QtGui, QtMultimedia, QtMultimediaWidgets, QtWidgets

        _emit(
            f"[CHECK] Qt runtime: PySide6 / Qt {QtCore.qVersion()} "
            f"({QtWidgets.__name__}, {QtMultimedia.__name__}, {QtMultimediaWidgets.__name__}, {QtGui.__name__})"
        )
        _emit("[PASS] SubtitleOCR self-check succeeded")
        return 0
    finally:
        _flush_log()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="subtitle-ocr", add_help=True)
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run headless offline model, OCR, and FFmpeg check and exit.",
    )
    parser.add_argument(
        "--self-check-log",
        type=Path,
        default=None,
        help="Optional file path to write --self-check output (useful for Windows GUI exe).",
    )
    args, remaining = parser.parse_known_args(argv)

    if args.self_check:
        return run_self_check(log_path=args.self_check_log)

    from .app import run_gui

    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    return run_gui([sys.argv[0], *remaining])


if __name__ == "__main__":
    raise SystemExit(main())
