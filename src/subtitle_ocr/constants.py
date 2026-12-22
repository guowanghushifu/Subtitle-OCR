"""Application constants and defaults for SubtitleOCR."""

from __future__ import annotations

import importlib.metadata
import plistlib
import sys
import tomllib
from pathlib import Path


def _strip_version_prefix(raw: str) -> str:
    text = str(raw or "").strip()
    if text[:1] in ("v", "V"):
        text = text[1:].strip()
    return text


def resolve_app_version(
    *,
    meipass: str | Path | None = None,
    pyproject_path: Path | None = None,
    dist_name: str = "subtitle-ocr",
) -> str:
    """Resolve the application version from frozen bundle, pyproject.toml, or package metadata."""
    frozen_root = (
        Path(meipass)
        if meipass is not None
        else (Path(mp) if (mp := getattr(sys, "_MEIPASS", None)) else None)
    )
    if frozen_root is not None:
        version_file = frozen_root / "APP_VERSION"
        try:
            if version_file.is_file():
                bundled = _strip_version_prefix(version_file.read_text(encoding="utf-8"))
                if bundled:
                    return bundled
        except OSError:
            pass

        if meipass is None and sys.platform == "darwin":
            info_plist = Path(sys.executable).resolve().parent.parent / "Info.plist"
            try:
                if info_plist.is_file():
                    plist_data = plistlib.loads(info_plist.read_bytes())
                    if isinstance(plist_data, dict):
                        plist_ver = _strip_version_prefix(
                            str(plist_data.get("CFBundleShortVersionString") or "")
                        )
                        if plist_ver:
                            return plist_ver
            except Exception:
                pass

    pp = (
        pyproject_path
        if pyproject_path is not None
        else (Path(__file__).resolve().parents[2] / "pyproject.toml")
    )
    try:
        if pp.is_file():
            data = tomllib.loads(pp.read_text(encoding="utf-8"))
            project = data.get("project")
            if isinstance(project, dict) and project.get("name") == dist_name:
                ver = _strip_version_prefix(str(project.get("version") or ""))
                if ver:
                    return ver
    except Exception:
        pass

    try:
        meta_ver = _strip_version_prefix(importlib.metadata.version(dist_name))
        if meta_ver:
            return meta_ver
    except Exception:
        pass

    return "0.0.0"


APP_NAME = "SubtitleOCR"
APP_VERSION = resolve_app_version()
APP_ORGANIZATION = "SubtitleOCR"

GITHUB_REPO_OWNER = "guowanghushifu"
GITHUB_REPO_NAME = "Subtitle-OCR"
GITHUB_REPO = f"{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_REPO}"
GITHUB_RELEASES_URL = f"{GITHUB_REPO_URL}/releases"
GITHUB_LATEST_RELEASE_PAGE_URL = f"{GITHUB_RELEASES_URL}/latest"
GITHUB_RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases"
GITHUB_LATEST_RELEASE_API_URL = f"{GITHUB_RELEASES_API_URL}/latest"
UPDATE_CHECK_STARTUP_DELAY_MS = 1500
UPDATE_CHECK_TIMEOUT_SEC = 8.0

OCR_MODEL_VARIANTS: tuple[str, ...] = ("small", "medium")
DEFAULT_OCR_MODEL_VARIANT = "medium"
DEFAULT_MIN_CONFIDENCE = 0.90
DEFAULT_SIMILARITY_THRESHOLD = 0.90
STAGE1_SAMPLE_FPS_OPTIONS: tuple[float, ...] = (5.0, 10.0)
DEFAULT_STAGE1_SAMPLE_FPS: float = 5.0
STAGE1_SAMPLE_FPS_LABELS: dict[float, str] = {
    5.0: "5 fps（默认，推荐）",
    10.0: "10 fps（高密度采样，适合短台词）",
}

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

ROLE_BADGE_LABELS = {
    "main": "主",
    "top_note": "注",
}

ROLE_COLORS = {
    "main": "#3B82F6",      # Blue
    "top_note": "#F59E0B",  # Amber
}

DEFAULT_MAIN_ROI = (0.10, 0.78, 0.80, 0.17)
DEFAULT_TOP_NOTE_ROI = (0.12, 0.04, 0.76, 0.14)
MAX_REMEMBERED_VIDEO_ROIS = 50

MACOS_FALLBACK_BIN_DIRS: tuple[str, ...] = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/opt/local/bin",
)

WINDOWS_FALLBACK_BIN_DIRS: tuple[str, ...] = (
    r"C:\ffmpeg\bin",
    r"C:\Program Files\ffmpeg\bin",
    r"C:\Program Files (x86)\ffmpeg\bin",
    r"C:\ProgramData\chocolatey\bin",
)
