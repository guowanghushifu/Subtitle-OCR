"""Configuration persistence and bundled resource path resolution."""

from __future__ import annotations

import json
import math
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
    MAX_REMEMBERED_VIDEO_ROIS,
    MODEL_VARIANT_DIRS,
    OCR_MODEL_VARIANTS,
)
from .file_io import write_text_atomic
from .models import (
    NormalizedRect,
    OcrSettings,
    RoiRole,
    clone_rois,
    default_main_roi,
    normalize_stage1_sample_fps,
)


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
    """Return path to bundled application icon (.ico preferred on Windows, .png fallback)."""
    icons_dir = get_resource_root() / "icons"
    if sys.platform == "win32":
        ico_path = icons_dir / "SubtitleOCR.ico"
        if ico_path.is_file():
            return ico_path
    icon_path = icons_dir / "SubtitleOCR.png"
    return icon_path if icon_path.is_file() else None


def normalize_video_roi_key(video_path: Path | str) -> str:
    """Normalize a video file path into a canonical lookup key."""
    p = Path(video_path).expanduser()
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    return str(resolved)


@dataclass
class AppConfig:
    """Persisted user application configuration."""

    config_version: int = 7
    custom_ffmpeg_path: str = ""
    theme_mode: str = "dark"  # "system" | "dark" | "light"
    last_video_dir: str = ""
    auto_check_updates: bool = True
    ignored_update_version: str = ""
    last_update_check_ts: float = 0.0
    update_check_etag: str = ""
    cached_latest_release: dict[str, Any] | None = None
    ocr_settings: OcrSettings = field(default_factory=OcrSettings)
    video_rois: dict[str, dict[RoiRole, NormalizedRect]] = field(default_factory=dict)

    def get_video_rois(
        self, video_path: Path | str, *, touch: bool = True
    ) -> dict[RoiRole, NormalizedRect] | None:
        key = normalize_video_roi_key(video_path)
        entry = self.video_rois.get(key)
        if entry is None:
            return None
        if touch:
            self.video_rois.pop(key)
            self.video_rois[key] = entry
        return clone_rois(entry)

    def set_video_rois(
        self,
        video_path: Path | str,
        rois: dict[RoiRole, NormalizedRect],
        *,
        max_entries: int = MAX_REMEMBERED_VIDEO_ROIS,
    ) -> None:
        normalized = clone_rois(rois)
        if RoiRole.MAIN not in normalized:
            normalized[RoiRole.MAIN] = default_main_roi()
        key = normalize_video_roi_key(video_path)
        self.video_rois.pop(key, None)
        self.video_rois[key] = normalized
        limit = max(1, int(max_entries))
        while len(self.video_rois) > limit:
            self.video_rois.pop(next(iter(self.video_rois)))

    def clear_video_rois(self, video_path: Path | str) -> bool:
        key = normalize_video_roi_key(video_path)
        return self.video_rois.pop(key, None) is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_version": self.config_version,
            "custom_ffmpeg_path": self.custom_ffmpeg_path,
            "theme_mode": self.theme_mode,
            "last_video_dir": self.last_video_dir,
            "auto_check_updates": bool(self.auto_check_updates),
            "ignored_update_version": self.ignored_update_version,
            "last_update_check_ts": float(self.last_update_check_ts),
            "update_check_etag": self.update_check_etag,
            "cached_latest_release": self.cached_latest_release,
            "ocr_settings": self.ocr_settings.to_persisted_dict(),
            "video_rois": {
                path_key: {
                    (role.value if isinstance(role, RoiRole) else str(role)): rect.to_dict()
                    for role, rect in role_map.items()
                }
                for path_key, role_map in self.video_rois.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AppConfig":
        from .core.updater import ReleaseInfo, normalize_version

        if not data:
            return cls()
        theme_mode = str(data.get("theme_mode", "dark"))
        if theme_mode not in {"system", "dark", "light"}:
            theme_mode = "dark"

        raw_video_rois = data.get("video_rois")
        video_rois: dict[str, dict[RoiRole, NormalizedRect]] = {}
        if isinstance(raw_video_rois, dict):
            for raw_path, raw_roles in raw_video_rois.items():
                if not isinstance(raw_path, str) or not raw_path.strip() or not isinstance(raw_roles, dict):
                    continue
                parsed_roles: dict[RoiRole, NormalizedRect] = {}
                for role in RoiRole:
                    raw_rect = raw_roles.get(role.value)
                    if isinstance(raw_rect, dict):
                        try:
                            parsed_roles[role] = NormalizedRect.from_dict(raw_rect)
                        except (KeyError, TypeError, ValueError):
                            pass
                if not parsed_roles:
                    continue
                if RoiRole.MAIN not in parsed_roles:
                    parsed_roles[RoiRole.MAIN] = default_main_roi()
                video_rois[raw_path] = parsed_roles
            if len(video_rois) > MAX_REMEMBERED_VIDEO_ROIS:
                video_rois = dict(list(video_rois.items())[-MAX_REMEMBERED_VIDEO_ROIS:])

        try:
            raw_ver = int(data.get("config_version", 1) or 1)
        except (TypeError, ValueError, OverflowError):
            raw_ver = cls.config_version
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
        if raw_ver < 6:
            ocr_settings.sample_fps = normalize_stage1_sample_fps(ocr_settings.sample_fps)
        if raw_ver < 7 and ocr_settings.min_confidence > 0.90:
            ocr_settings.min_confidence = 0.90

        raw_auto = data.get("auto_check_updates")
        auto_check_updates = True if raw_auto is None else bool(raw_auto)
        ignored_update_version = normalize_version(str(data.get("ignored_update_version") or ""))
        try:
            last_update_check_ts = float(data.get("last_update_check_ts") or 0.0)
            if not math.isfinite(last_update_check_ts) or last_update_check_ts < 0.0:
                last_update_check_ts = 0.0
        except (TypeError, ValueError):
            last_update_check_ts = 0.0

        update_check_etag = str(data.get("update_check_etag") or "").strip()
        parsed_cached_release = ReleaseInfo.from_dict(data.get("cached_latest_release"))
        if parsed_cached_release is not None:
            cached_latest_release: dict[str, Any] | None = parsed_cached_release.to_dict()
        else:
            cached_latest_release = None
            update_check_etag = ""

        return cls(
            custom_ffmpeg_path=str(data.get("custom_ffmpeg_path", "") or ""),
            theme_mode=theme_mode,
            last_video_dir=str(data.get("last_video_dir", "") or ""),
            auto_check_updates=auto_check_updates,
            ignored_update_version=ignored_update_version,
            last_update_check_ts=last_update_check_ts,
            update_check_etag=update_check_etag,
            cached_latest_release=cached_latest_release,
            ocr_settings=ocr_settings,
            video_rois=video_rois,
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
    return write_text_atomic(cfg_path, json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n")
