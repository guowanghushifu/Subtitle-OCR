"""Adaptive observation-driven subtitle OCR pipeline."""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable
from pathlib import Path

from ..models import NormalizedRect, OcrSettings, RoiRole, SubtitleEntry
from . import adaptive, event_windows, progress, readout
from .ffmpeg import (
    build_hdr_to_sdr_lut,
    probe_video,
)
from .ocr_engine import OcrEngine
from .timeline import infer_events

ProgressCallback = Callable[[float, str], None]
LiveEntryCallback = Callable[[SubtitleEntry], None]


class SubtitleOcrPipeline:
    """Extracts timed subtitles for MAIN and optional TOP_NOTE ROIs."""

    version = "v4.3"
    progress_marks = (progress.SCAN_END, progress.STAGE2_START, progress.STAGE3_START, 1.0)

    def __init__(self, ocr_engine: OcrEngine, ffmpeg_path: Path) -> None:
        self.ocr_engine = ocr_engine
        self.ffmpeg_path = ffmpeg_path
        self.stats = adaptive.ScanStats()
        self.pending_review: list[SubtitleEntry] = []

    def run(
        self,
        video_path: Path,
        rois: dict[RoiRole, NormalizedRect],
        settings: OcrSettings,
        cancel_event: threading.Event | None = None,
        on_progress: ProgressCallback | None = None,
        on_live_entry: LiveEntryCallback | None = None,
        *,
        diagnostic: Callable[..., None] | None = None,
    ) -> list[SubtitleEntry]:
        self.stats = adaptive.ScanStats()
        self.pending_review = []
        if RoiRole.MAIN not in rois:
            raise ValueError("必须设置主字幕框（MAIN ROI）")

        if on_progress:
            on_progress(0.0, "正在读取视频信息…")
        meta = probe_video(video_path, self.ffmpeg_path)
        pixel_rects: dict[RoiRole, tuple[int, int, int, int]] = {
            role: rect.to_pixel_rect(meta.width, meta.height) for role, rect in rois.items()
        }

        safe_start = max(0.0, float(settings.start_sec))
        safe_end = meta.duration_sec if meta.duration_sec > 0 else None
        if safe_end is not None and safe_start >= safe_end:
            if on_progress:
                on_progress(1.0, "识别时段超出视频范围")
            return []
        if settings.end_sec is not None and settings.end_sec > safe_start:
            safe_end = min(safe_end, settings.end_sec) if safe_end else settings.end_sec

        hdr_lut = build_hdr_to_sdr_lut(meta.color_transfer) if meta.is_hdr else None

        def cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        estimates = adaptive.scan_video(
            self.ocr_engine,
            self.ffmpeg_path,
            video_path,
            meta,
            pixel_rects,
            settings,
            safe_start,
            safe_end,
            hdr_lut,
            cancel_event,
            on_progress,
            self.stats,
            diagnostic,
        )
        if estimates is None or cancelled():
            return []
        if on_progress:
            on_progress(progress.SUPPLEMENT_END, "阶段 1/3：确定字幕片段与初始时间轴")
        events_by_role = {}
        for role in list(estimates):
            estimate = estimates.pop(role)
            if cancelled():
                return []
            samples = estimate.samples
            end = safe_end
            if end is None:
                end = (
                    samples[-1].timestamp_sec + 0.5 / settings.sample_fps if samples else safe_start
                )
            cuts = None
            path = estimate.path.states
            if settings.enable_boundary_refine:
                from .revision import propose_cuts

                path, cuts = propose_cuts(samples, estimate.observations, path)
            events_by_role[role] = infer_events(
                role,
                samples,
                estimate.rows,
                settings.sample_fps,
                safe_start,
                end,
                observations=estimate.observations,
                path=path,
                cuts=cuts,
                low_rows=estimate.low_rows,
                profiles=estimate.profiles if role == RoiRole.MAIN else (),
            )
            if diagnostic:
                diagnostic(
                    "resolved",
                    role=role,
                    estimate=estimate,
                    cuts=sorted(cuts or ()),
                    changes=[
                        (i, state)
                        for i, state in enumerate(path)
                        if state != estimate.path.states[i]
                    ],
                )
            del estimate, samples

        if cancelled():
            return []
        if not any(events_by_role.values()):
            if on_progress:
                on_progress(1.0, progress.NO_SUBTITLES)
            return []

        # Stage 2: Coalesced Frame Pull + Changepoint Refinement + Aligned Views
        line_views_by_role, ambiguous_boundaries = event_windows.measure_events(
            self.ffmpeg_path,
            video_path=video_path,
            meta=meta,
            pixel_rects=pixel_rects,
            events_by_role=events_by_role,
            diagnostic=diagnostic,
            settings=settings,
            safe_start=safe_start,
            safe_end=safe_end,
            hdr_lut=hdr_lut,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        if cancel_event is not None and cancel_event.is_set():
            return []

        # Stage 3: Batched GPU Rec + Aligned CTC Fusion + Readout
        final_entries = readout.read_events(
            self.ocr_engine,
            meta=meta,
            events_by_role=events_by_role,
            line_views_by_role=line_views_by_role,
            ambiguous_boundaries=ambiguous_boundaries,
            diagnostic=diagnostic,
            pending=self.pending_review,
            counts=self.stats.decisions,
            settings=settings,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        events_by_role.clear()
        line_views_by_role.clear()
        ambiguous_boundaries.clear()
        gc.collect()
        if cancel_event is not None and cancel_event.is_set():
            return []

        if on_live_entry is not None:
            for entry in final_entries:
                on_live_entry(entry)

        if on_progress:
            on_progress(1.0, progress.result_summary(len(final_entries), len(self.pending_review)))

        return final_entries
