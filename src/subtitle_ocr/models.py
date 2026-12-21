"""Core data structures for ROI regions, OCR configuration, subtitles, and batch queue."""

from __future__ import annotations

import math
import os
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .constants import (
    DEFAULT_MAIN_ROI,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_OCR_MODEL_VARIANT,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_STAGE1_SAMPLE_FPS,
    OCR_MODEL_VARIANTS,
    ROLE_BADGE_LABELS,
    ROLE_COLORS,
    ROLE_LABELS,
)


def normalize_stage1_sample_fps(value: Any) -> float:
    """Snap persisted or UI Stage-1 sample rate to a supported preset (5.0 or 10.0 fps)."""
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_STAGE1_SAMPLE_FPS
    if not math.isfinite(val) or val <= 0.0:
        return DEFAULT_STAGE1_SAMPLE_FPS
    return 10.0 if val >= 7.5 else 5.0


class RoiRole(str, Enum):
    """Preset subtitle ROI roles."""

    MAIN = "main"
    TOP_NOTE = "top_note"

    @property
    def label(self) -> str:
        return ROLE_LABELS[self.value]

    @property
    def badge_label(self) -> str:
        return ROLE_BADGE_LABELS[self.value]

    @property
    def color_hex(self) -> str:
        return ROLE_COLORS[self.value]


@dataclass(slots=True)
class NormalizedRect:
    """Rectangle in normalized frame coordinates (0.0 .. 1.0)."""

    x: float
    y: float
    w: float
    h: float

    def clamped(self, min_size: float = 0.01) -> "NormalizedRect":
        w = max(min_size, min(1.0, float(self.w)))
        h = max(min_size, min(1.0, float(self.h)))
        x = max(0.0, min(1.0 - w, float(self.x)))
        y = max(0.0, min(1.0 - h, float(self.y)))
        return NormalizedRect(x=x, y=y, w=w, h=h)

    def is_valid(self) -> bool:
        return self.w > 0.0 and self.h > 0.0 and 0.0 <= self.x < 1.0 and 0.0 <= self.y < 1.0

    def to_pixel_rect(self, frame_width: int, frame_height: int, min_px: int = 8) -> tuple[int, int, int, int]:
        """Convert normalized coordinates to clamped (x, y, w, h) integer pixels."""
        fw = max(min_px, int(frame_width))
        fh = max(min_px, int(frame_height))
        norm = self.clamped(min_size=min_px / float(max(fw, fh)))

        x = int(round(norm.x * fw))
        y = int(round(norm.y * fh))
        w = int(round(norm.w * fw))
        h = int(round(norm.h * fh))

        w = max(min_px, min(fw, w))
        h = max(min_px, min(fh, h))
        x = max(0, min(fw - w, x))
        y = max(0, min(fh - h, y))
        return x, y, w, h

    @classmethod
    def from_pixel_rect(
        cls,
        x: float,
        y: float,
        w: float,
        h: float,
        frame_width: int,
        frame_height: int,
    ) -> "NormalizedRect":
        fw = max(1, int(frame_width))
        fh = max(1, int(frame_height))
        return cls(x=x / fw, y=y / fh, w=w / fw, h=h / fh).clamped()

    def to_dict(self) -> dict[str, float]:
        return {
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "w": round(self.w, 6),
            "h": round(self.h, 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NormalizedRect":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            w=float(data["w"]),
            h=float(data["h"]),
        ).clamped()


@dataclass(slots=True)
class RoiConfig:
    """Named ROI configuration."""

    role: RoiRole
    rect: NormalizedRect
    enabled: bool = True


@dataclass(slots=True)
class VideoMeta:
    """Probed video stream metadata (effective display dimensions after rotation)."""

    path: Path
    width: int
    height: int
    fps: float
    duration_sec: float
    pix_fmt: str = ""
    color_transfer: str = ""
    color_primaries: str = ""
    is_hdr: bool = False


@dataclass(slots=True)
class OcrSettings:
    """Configurable OCR & pipeline settings."""

    sample_fps: float = DEFAULT_STAGE1_SAMPLE_FPS
    enable_boundary_refine: bool = True
    use_gpu: bool = True
    gpu_device_id: int = -1
    model_variant: str = DEFAULT_OCR_MODEL_VARIANT
    cpu_threads: int = 0
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    min_duration_sec: float = 0.10
    static_diff_threshold: float = 4.0
    heartbeat_sec: float = 0.8
    filter_background_text: bool = True
    start_sec: float = 0.0
    end_sec: float | None = None

    def to_persisted_dict(self) -> dict[str, Any]:
        """Serialize persistent defaults (excluding per-video start/end range)."""
        data = asdict(self)
        data.pop("start_sec", None)
        data.pop("end_sec", None)
        return data

    @classmethod
    def from_persisted_dict(cls, data: dict[str, Any] | None) -> "OcrSettings":
        defaults = cls()
        if not isinstance(data, dict):
            return defaults

        def number(name: str) -> float:
            fallback = getattr(defaults, name)
            try:
                value = float(data.get(name, fallback))
            except (ValueError, TypeError, OverflowError):
                return fallback
            return value if math.isfinite(value) else fallback

        def flag(name: str) -> bool:
            value = data.get(name)
            return value if isinstance(value, bool) else getattr(defaults, name)

        raw_gpu_id = data.get("gpu_device_id", defaults.gpu_device_id)
        try:
            gpu_device_id = int(raw_gpu_id)
            if gpu_device_id < -1 or gpu_device_id > 31:
                gpu_device_id = defaults.gpu_device_id
        except (ValueError, TypeError, OverflowError):
            gpu_device_id = defaults.gpu_device_id

        variant = str(data.get("model_variant", "")).lower()
        return cls(
            sample_fps=normalize_stage1_sample_fps(data.get("sample_fps")),
            enable_boundary_refine=flag("enable_boundary_refine"),
            use_gpu=flag("use_gpu"),
            gpu_device_id=gpu_device_id,
            model_variant=variant if variant in OCR_MODEL_VARIANTS else defaults.model_variant,
            cpu_threads=max(0, min(32, int(number("cpu_threads")))),
            min_confidence=max(0.0, min(1.0, number("min_confidence"))),
            similarity_threshold=max(0.0, min(1.0, number("similarity_threshold"))),
            min_duration_sec=max(0.0, number("min_duration_sec")),
            static_diff_threshold=number("static_diff_threshold"),
            heartbeat_sec=number("heartbeat_sec"),
            filter_background_text=flag("filter_background_text"),
        )


@dataclass(slots=True)
class SubtitleEntry:
    """Single recognized or imported subtitle cue."""

    role: RoiRole
    start_sec: float
    end_sec: float
    text: str
    confidence: float | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    review_note: str = ""
    # Keep the original gate when reopening a batch or restoring a candidate.
    min_confidence: float = DEFAULT_MIN_CONFIDENCE

    @property
    def below_threshold(self) -> bool:
        return self.confidence is not None and self.confidence < self.min_confidence


class BatchItemStatus(str, Enum):
    """Execution status of a batch queue item."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def label(self) -> str:
        return {
            BatchItemStatus.PENDING: "等待中",
            BatchItemStatus.RUNNING: "识别中",
            BatchItemStatus.DONE: "已完成",
            BatchItemStatus.FAILED: "失败",
            BatchItemStatus.CANCELLED: "已取消",
        }[self]


@dataclass(slots=True)
class BatchItem:
    """One video task in the batch queue."""

    video_path: Path
    output_srt_path: Path
    status: BatchItemStatus = BatchItemStatus.PENDING
    progress: float = 0.0
    error_message: str = ""
    custom_rois: dict[RoiRole, NormalizedRect] | None = None
    entries: list[SubtitleEntry] = field(default_factory=list)
    result_rois: dict[RoiRole, NormalizedRect] | None = None


def resolve_cpu_threads(cpu_threads: int) -> int:
    """Resolve effective CPU intra-op thread count (0 = auto-cap to half cores, max 4)."""
    if cpu_threads > 0:
        return max(1, min(32, int(cpu_threads)))
    cores = os.cpu_count() or 4
    return min(4, max(1, cores // 2))


def default_main_roi() -> NormalizedRect:
    return NormalizedRect(*DEFAULT_MAIN_ROI)


def default_rois() -> dict[RoiRole, NormalizedRect]:
    return {RoiRole.MAIN: default_main_roi()}


def clone_rois(rois: dict[RoiRole, NormalizedRect]) -> dict[RoiRole, NormalizedRect]:
    """Return a defensive copy of ROI mappings with RoiRole keys and clamped rects."""
    return {
        (role if isinstance(role, RoiRole) else RoiRole(role)): NormalizedRect(
            rect.x, rect.y, rect.w, rect.h
        ).clamped()
        for role, rect in rois.items()
    }


def is_default_rois(rois: dict[RoiRole, NormalizedRect], tol: float = 1e-4) -> bool:
    """Return True if rois contains only MAIN matching default_main_roi within tol."""
    if set(rois.keys()) != {RoiRole.MAIN}:
        return False
    main_rect = rois[RoiRole.MAIN]
    default_rect = default_main_roi()
    return (
        abs(main_rect.x - default_rect.x) <= tol
        and abs(main_rect.y - default_rect.y) <= tol
        and abs(main_rect.w - default_rect.w) <= tol
        and abs(main_rect.h - default_rect.h) <= tol
    )
