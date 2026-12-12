"""Application constants and defaults for SubtitleOCR."""

from __future__ import annotations

from pathlib import Path

APP_NAME = "SubtitleOCR"
APP_VERSION = "0.1.1"
APP_ORGANIZATION = "SubtitleOCR"

OCR_MODEL_VARIANTS: tuple[str, ...] = ("small", "medium")
DEFAULT_OCR_MODEL_VARIANT = "medium"
DEFAULT_MIN_CONFIDENCE = 0.95
DEFAULT_SIMILARITY_THRESHOLD = 0.90

MODEL_VARIANT_DIRS: dict[str, Path] = {
    "small": Path("models/ppocrv6_small"),
    "medium": Path("models/ppocrv6_medium"),
}

MODEL_VARIANT_LABELS: dict[str, str] = {
    "small": "PP-OCRv6 small（速度更快）",
    "medium": "PP-OCRv6 medium（精度更高，默认）",
}

MODEL_VARIANT_SHORT_LABELS: dict[str, str] = {
    "small": "PP-OCRv6 small",
    "medium": "PP-OCRv6 medium",
}

MODEL_DIR_REL = MODEL_VARIANT_DIRS[DEFAULT_OCR_MODEL_VARIANT]
MODEL_DISPLAY_NAME = MODEL_VARIANT_SHORT_LABELS[DEFAULT_OCR_MODEL_VARIANT]

VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".ts",
    ".m2ts",
    ".flv",
    ".webm",
    ".wmv",
    ".m4v",
)

ROLE_LABELS = {
    "main": "主字幕",
    "top_note": "顶部注释",
}

ROLE_COLORS = {
    "main": "#3B82F6",      # Blue
    "top_note": "#F59E0B",  # Amber
}

DEFAULT_MAIN_ROI = (0.10, 0.78, 0.80, 0.17)
DEFAULT_TOP_NOTE_ROI = (0.12, 0.04, 0.76, 0.14)

LOW_CONFIDENCE_HIGHLIGHT_THRESHOLD = 0.78

MACOS_FALLBACK_BIN_DIRS: tuple[str, ...] = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/opt/local/bin",
)
