"""Configuration persistence and bundled resource path resolution."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import (
    APP_NAME,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_OCR_MODEL_VARIANT,
    DEFAULT_SIMILARITY_THRESHOLD,
    MODEL_VARIANT_DIRS,
    OCR_MODEL_VARIANTS,
)
from .models import NormalizedRect, OcrSettings, RoiRole, default_main_roi


def get_app_config_dir() -> Path:
    """Return the platform-standard per-user config directory."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / APP_NAME
        return Path.home() / "AppData" / "Roaming" / APP_NAME
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / APP_NAME


def get_config_path() -> Path:
    return get_app_config_dir() / "config.json"


def get_resource_root() -> Path:
    """Return root directory containing bundled runtime resources (models, etc.).

    In PyInstaller builds, resources live under sys._MEIPASS.
    In development checkouts, resources live under <repo>/assets.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)

    # <repo>/src/subtitle_ocr/config.py -> parents[2] == <repo>
    repo_root = Path(__file__).resolve().parents[2]
    assets_dir = repo_root / "assets"
    if assets_dir.exists():
        return assets_dir
    return repo_root


def get_bundled_model_dir(model_variant: str = DEFAULT_OCR_MODEL_VARIANT) -> Path:
    variant = model_variant if model_variant in OCR_MODEL_VARIANTS else DEFAULT_OCR_MODEL_VARIANT
    return get_resource_root() / MODEL_VARIANT_DIRS[variant]


def get_app_icon_path() -> Path | None:
    """Return path to bundled application icon PNG if present."""
    icon_path = get_resource_root() / "icons" / "SubtitleOCR.png"
    return icon_path if icon_path.is_file() else None


@dataclass
class AppConfig:
    """Persisted user application configuration."""

    config_version: int = 5
    custom_ffmpeg_path: str = ""
    theme_mode: str = "dark"  # "system" | "dark" | "light"
    last_video_dir: str = ""
    ocr_settings: OcrSettings = field(default_factory=OcrSettings)
    last_rois: dict[RoiRole, NormalizedRect] = field(
        default_factory=lambda: {RoiRole.MAIN: default_main_roi()}
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_version": self.config_version,
            "custom_ffmpeg_path": self.custom_ffmpeg_path,
            "theme_mode": self.theme_mode,
            "last_video_dir": self.last_video_dir,
            "ocr_settings": self.ocr_settings.to_persisted_dict(),
            "last_rois": {
                (role.value if isinstance(role, RoiRole) else str(role)): rect.to_dict()
                for role, rect in self.last_rois.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AppConfig":
        if not data:
            return cls()
        theme_mode = str(data.get("theme_mode", "dark"))
        if theme_mode not in {"system", "dark", "light"}:
            theme_mode = "dark"

        raw_rois = data.get("last_rois") or {}
        last_rois: dict[RoiRole, NormalizedRect] = {}
        for role in RoiRole:
            raw_rect = raw_rois.get(role.value)
            if isinstance(raw_rect, dict):
                try:
                    last_rois[role] = NormalizedRect.from_dict(raw_rect)
                except (KeyError, TypeError, ValueError):
                    pass
        if RoiRole.MAIN not in last_rois:
            last_rois[RoiRole.MAIN] = default_main_roi()

        raw_ver = int(data.get("config_version", 1) or 1)
        ocr_settings = OcrSettings.from_persisted_dict(data.get("ocr_settings"))
        if raw_ver < 2:
            if ocr_settings.sample_fps == 3.0:
                ocr_settings.sample_fps = 5.0
            if ocr_settings.static_diff_threshold == 3.5:
                ocr_settings.static_diff_threshold = 4.0
            if ocr_settings.heartbeat_sec == 1.5:
                ocr_settings.heartbeat_sec = 0.8
            if ocr_settings.min_duration_sec == 0.25:
                ocr_settings.min_duration_sec = 0.20
        if raw_ver < 3:
            if abs(ocr_settings.min_confidence - 0.60) < 1e-6:
                ocr_settings.min_confidence = DEFAULT_MIN_CONFIDENCE
        if raw_ver < 4:
            if ocr_settings.model_variant == "small":
                ocr_settings.model_variant = DEFAULT_OCR_MODEL_VARIANT
        if raw_ver < 5:
            if abs(ocr_settings.similarity_threshold - 0.80) < 1e-6:
                ocr_settings.similarity_threshold = DEFAULT_SIMILARITY_THRESHOLD

        return cls(
            config_version=5,
            custom_ffmpeg_path=str(data.get("custom_ffmpeg_path", "") or ""),
            theme_mode=theme_mode,
            last_video_dir=str(data.get("last_video_dir", "") or ""),
            ocr_settings=ocr_settings,
            last_rois=last_rois,
        )


def load_config(path: Path | None = None) -> AppConfig:
    cfg_path = path or get_config_path()
    try:
        if not cfg_path.exists():
            return AppConfig()
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return AppConfig.from_dict(raw)
    except Exception:
        pass
    return AppConfig()


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    cfg_path = path or get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(cfg_path)
    return cfg_path
