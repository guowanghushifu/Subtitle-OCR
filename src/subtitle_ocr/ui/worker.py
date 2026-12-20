"""Background QThread workers for single-video OCR, batch queue OCR, and frame testing."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6 import QtCore

from ..constants import DEFAULT_OCR_MODEL_VARIANT, MODEL_VARIANT_SHORT_LABELS
from ..core.ocr_engine import OcrEngine
from ..core.pipeline import SubtitleOcrPipeline
from ..core.roi_detector import AutoDetectRoiResult, detect_main_subtitle_roi
from ..core.srt import write_batch_srt
from ..models import BatchItem, NormalizedRect, OcrSettings, RoiRole, VideoMeta


def _release_idle_sessions(engine: object | None) -> None:
    if engine is None:
        return
    release_fn = getattr(engine, "release_cached_sessions", None)
    if callable(release_fn):
        release_fn(keep_rec=0, keep_det=0)


class SingleOcrWorker(QtCore.QThread):
    """Run a single video and keep rejected readings separate from export."""

    engineReady = QtCore.Signal(str, str)  # (model_display_name, active_backend)
    progressChanged = QtCore.Signal(float, str)
    finishedEntries = QtCore.Signal(list, str)  # (entries, active_backend)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(
        self,
        video_path: Path,
        rois: dict[RoiRole, NormalizedRect],
        settings: OcrSettings,
        ffmpeg_path: Path,
        engine_provider: Callable[[bool, str, int], OcrEngine],
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.rois = dict(rois)
        self.pending_review = []
        self.completion_message = ""
        self.settings = settings
        self.ffmpeg_path = ffmpeg_path
        self.engine_provider = engine_provider
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        engine: OcrEngine | None = None
        sessions_released = False
        try:
            model_name = MODEL_VARIANT_SHORT_LABELS.get(
                self.settings.model_variant, self.settings.model_variant
            )
            self.progressChanged.emit(0.0, f"正在准备 {model_name} 模型…")
            engine = self.engine_provider(
                self.settings.use_gpu,
                self.settings.model_variant,
                self.settings.cpu_threads,
            )
            self.engineReady.emit(engine.model_display_name, engine.active_backend)
            if self.cancel_event.is_set():
                _release_idle_sessions(engine)
                sessions_released = True
                self.cancelled.emit()
                return

            pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=self.ffmpeg_path)

            def report(pct: float, message: str) -> None:
                if pct >= 1.0:
                    self.completion_message = message
                else:
                    self.progressChanged.emit(pct, message)

            entries = pipeline.run(
                video_path=self.video_path,
                rois=self.rois,
                settings=self.settings,
                cancel_event=self.cancel_event,
                on_progress=report,
            )
            if self.cancel_event.is_set():
                _release_idle_sessions(engine)
                sessions_released = True
                self.cancelled.emit()
                return
            active_backend = engine.active_backend
            _release_idle_sessions(engine)
            sessions_released = True
            self.pending_review = getattr(pipeline, "pending_review", [])
            self.finishedEntries.emit(entries, active_backend)
        except Exception as exc:
            _release_idle_sessions(engine)
            sessions_released = True
            if self.cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
        finally:
            if not sessions_released:
                _release_idle_sessions(engine)


class BatchOcrWorker(QtCore.QThread):
    """Sequentially executes OCR and auto-writes SRT files for a batch queue."""

    engineReady = QtCore.Signal(str, str)  # (model_display_name, active_backend)
    itemStarted = QtCore.Signal(int)
    itemProgress = QtCore.Signal(int, float, str)
    itemFinished = QtCore.Signal(int, list, object, object)  # entries, path, effective ROIs
    itemFailed = QtCore.Signal(int, str)
    itemCancelled = QtCore.Signal(int)
    batchFinished = QtCore.Signal(str)  # active_backend

    def __init__(
        self,
        items: list[tuple[int, BatchItem]],
        shared_rois: dict[RoiRole, NormalizedRect],
        use_shared_rois: bool,
        settings: OcrSettings,
        ffmpeg_path: Path,
        engine_provider: Callable[[bool, str, int], OcrEngine],
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.items = items
        self.shared_rois = dict(shared_rois)
        self.use_shared_rois = use_shared_rois
        self.settings = settings
        self.ffmpeg_path = ffmpeg_path
        self.engine_provider = engine_provider
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        active_backend = ""
        engine: OcrEngine | None = None
        try:
            engine = self.engine_provider(
                self.settings.use_gpu,
                self.settings.model_variant,
                self.settings.cpu_threads,
            )
            active_backend = engine.active_backend
            self.engineReady.emit(engine.model_display_name, active_backend)
        except Exception as exc:
            for idx, _ in self.items:
                self.itemFailed.emit(idx, f"OCR 引擎初始化失败：{exc}")
            self.batchFinished.emit(active_backend)
            return

        sessions_released = False
        try:
            pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=self.ffmpeg_path)
            for idx, item in self.items:
                if self.cancel_event.is_set():
                    self.itemCancelled.emit(idx)
                    continue

                self.itemStarted.emit(idx)
                try:
                    rois = self.shared_rois if self.use_shared_rois else item.custom_rois
                    if not rois or RoiRole.MAIN not in rois:
                        result = detect_main_subtitle_roi(
                            video_path=item.video_path,
                            ffmpeg_path=self.ffmpeg_path,
                            ocr_engine=engine,
                            cancel_event=self.cancel_event,
                            on_progress=lambda pct, msg, row=idx: self.itemProgress.emit(
                                row, 0.1 * pct, msg
                            ),
                        )
                        if self.cancel_event.is_set():
                            self.itemCancelled.emit(idx)
                            continue
                        if not result.detected or result.rect is None:
                            raise ValueError(
                                f"未检测到主字幕，已跳过本片。{result.reason}"
                                "若画面中有硬字幕，可指定独立框后重试。"
                            )
                        rois = {RoiRole.MAIN: result.rect}
                        offset = 0.1
                    else:
                        offset = 0.0
                    # OCR completion is not publication. Keep the final percent
                    # for writing the result, including when using automatic ROI.
                    def report(pct: float, message: str) -> None:
                        if pct < 1.0:
                            value = min(0.99, offset + (1.0 - offset) * pct)
                            self.itemProgress.emit(idx, value, message)

                    entries = pipeline.run(
                        video_path=item.video_path,
                        rois=rois,
                        settings=self.settings,
                        cancel_event=self.cancel_event,
                        on_progress=report,
                    )
                    if self.cancel_event.is_set():
                        self.itemCancelled.emit(idx)
                        continue
                    self.itemProgress.emit(idx, 0.99, "正在保存 SRT 字幕文件…")
                    output = write_batch_srt(entries, item.output_srt_path)
                    self.itemFinished.emit(idx, entries, output, rois)
                except Exception as exc:
                    if self.cancel_event.is_set():
                        self.itemCancelled.emit(idx)
                    else:
                        self.itemFailed.emit(idx, str(exc))
            _release_idle_sessions(engine)
            sessions_released = True
            self.batchFinished.emit(active_backend)
        finally:
            if not sessions_released:
                _release_idle_sessions(engine)


class FrameTestWorker(QtCore.QThread):
    """Runs single-frame OCR preview off the UI thread."""

    engineReady = QtCore.Signal(str, str)  # (model_display_name, active_backend)
    completed = QtCore.Signal(object, str)  # ({RoiRole: (text, conf)}, active_backend)
    failed = QtCore.Signal(str)

    def __init__(
        self,
        frame_bgr: np.ndarray,
        rois: dict[RoiRole, NormalizedRect],
        min_confidence: float,
        use_gpu: bool,
        model_variant: str = DEFAULT_OCR_MODEL_VARIANT,
        cpu_threads: int = 0,
        engine_provider: Callable[[bool, str, int], OcrEngine] | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.frame_bgr: np.ndarray | None = frame_bgr
        self.rois = dict(rois)
        self.min_confidence = min_confidence
        self.use_gpu = use_gpu
        self.model_variant = model_variant
        self.cpu_threads = cpu_threads
        self.engine_provider = engine_provider

    def run(self) -> None:
        try:
            frame_bgr = self.frame_bgr
            if frame_bgr is None:
                self.failed.emit("无可用视频帧")
                return
            assert self.engine_provider is not None
            engine = self.engine_provider(self.use_gpu, self.model_variant, self.cpu_threads)
            self.engineReady.emit(engine.model_display_name, engine.active_backend)
            h, w = frame_bgr.shape[:2]
            results: dict[RoiRole, tuple[str, float]] = {}
            for role, norm_rect in self.rois.items():
                px, py, pw, ph = norm_rect.to_pixel_rect(w, h)
                crop = frame_bgr[py : py + ph, px : px + pw]
                text, conf = engine.recognize(crop, min_confidence=self.min_confidence)
                results[role] = (text, conf)
            self.completed.emit(results, engine.active_backend)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.frame_bgr = None


class AutoDetectRoiWorker(QtCore.QThread):
    """Runs periodic multi-frame primary subtitle ROI detection off the UI thread."""

    engineReady = QtCore.Signal(str, str)  # (model_display_name, active_backend)
    progressChanged = QtCore.Signal(float, str)
    completed = QtCore.Signal(object, str, str)  # (AutoDetectRoiResult, video_path_str, active_backend)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(
        self,
        video_meta: VideoMeta,
        ffmpeg_path: Path,
        use_gpu: bool,
        model_variant: str = DEFAULT_OCR_MODEL_VARIANT,
        cpu_threads: int = 0,
        engine_provider: Callable[[bool, str, int], OcrEngine] | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.video_meta = video_meta
        self.ffmpeg_path = ffmpeg_path
        self.use_gpu = use_gpu
        self.model_variant = model_variant
        self.cpu_threads = cpu_threads
        self.engine_provider = engine_provider
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            assert self.engine_provider is not None
            model_name = MODEL_VARIANT_SHORT_LABELS.get(
                self.model_variant, self.model_variant
            )
            self.progressChanged.emit(0.0, f"正在准备 {model_name} 模型…")
            engine = self.engine_provider(self.use_gpu, self.model_variant, self.cpu_threads)
            self.engineReady.emit(engine.model_display_name, engine.active_backend)
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return

            result: AutoDetectRoiResult = detect_main_subtitle_roi(
                video_path=self.video_meta.path,
                ffmpeg_path=self.ffmpeg_path,
                ocr_engine=engine,
                meta=self.video_meta,
                cancel_event=self.cancel_event,
                on_progress=lambda pct, msg: self.progressChanged.emit(pct, msg),
            )
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            self.completed.emit(result, str(self.video_meta.path), engine.active_backend)
        except Exception as exc:
            if self.cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
