"""Main application window coordinating player, ROI overlays, OCR workers, proofreading, and batch queue."""

from __future__ import annotations

import copy
import gc
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..config import AppConfig, load_config, save_config
from ..constants import (
    APP_NAME,
    APP_VERSION,
    DEFAULT_OCR_MODEL_VARIANT,
    MODEL_VARIANT_SHORT_LABELS,
    UPDATE_CHECK_STARTUP_DELAY_MS,
    VIDEO_EXTENSIONS,
)
from ..core.coreml_static import is_metal_gpu_available
from ..core.ffmpeg import find_ffmpeg, probe_video
from ..core.ocr_engine import OcrEngine
from ..core.progress import result_summary
from ..core.roi_detector import AutoDetectRoiResult
from ..core.srt import read_srt, write_srt
from ..core.updater import ReleaseInfo, UpdateCheckResult, UpdateStatus, normalize_version
from ..core.win_gpu import get_preferred_windows_gpu
from ..models import (
    BatchItemStatus,
    NormalizedRect,
    RoiRole,
    SubtitleEntry,
    VideoMeta,
    clone_rois,
    default_rois,
    is_default_rois,
    resolve_cpu_threads,
)
from .batch_panel import BatchQueuePanel
from .settings_dialog import SettingsDialog
from .subtitle_table import SubtitleTableWidget
from .theme import apply_theme, is_dark_theme_active
from .update_dialog import UpdateCheckController, UpdateDialog
from .video_player import VideoPlayerWidget
from .worker import AutoDetectRoiWorker, BatchOcrWorker, FrameTestWorker, SingleOcrWorker


def get_default_downloads_dir() -> Path:
    """Return the OS Downloads directory, falling back to ~/Downloads or home."""
    qt_dir = QtCore.QStandardPaths.writableLocation(
        QtCore.QStandardPaths.StandardLocation.DownloadLocation
    )
    if qt_dir:
        candidate = Path(qt_dir)
        if candidate.is_dir():
            return candidate
    fallback = Path.home() / "Downloads"
    if fallback.is_dir():
        return fallback
    return Path.home()


def format_ocr_elapsed(seconds: float) -> str:
    """Format elapsed OCR duration as 'M 分 S 秒' (clamped >= 0, rounded to nearest second)."""
    total_sec = max(0, int(round(float(seconds))))
    minutes, secs = divmod(total_sec, 60)
    return f"{minutes} 分 {secs} 秒"


def _append_elapsed_text(base_msg: str, started_at: float | None) -> str:
    """Append '，用时 M 分 S 秒' when ``started_at`` holds a monotonic timestamp."""
    if started_at is None:
        return base_msg
    elapsed_sec = time.monotonic() - started_at
    return f"{base_msg}，用时 {format_ocr_elapsed(elapsed_sec)}"


class DurationTimeEdit(QtWidgets.QTimeEdit):
    """HH:MM:SS duration editor supporting rollover stepping across time sections."""

    MAX_SECONDS = 86399  # 23:59:59

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(QtCore.QTime(0, 0, 0), parent)
        self._max_seconds = self.MAX_SECONDS
        self.setDisplayFormat("HH:mm:ss")
        self.setTimeRange(QtCore.QTime(0, 0, 0), QtCore.QTime(23, 59, 59))
        self.setFixedWidth(118)
        self.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))

    def seconds(self) -> int:
        return QtCore.QTime(0, 0, 0).secsTo(self.time())

    def max_seconds(self) -> int:
        return self._max_seconds

    def set_max_seconds(self, max_sec: float) -> None:
        clamped = max(0, min(self.MAX_SECONDS, int(max_sec)))
        self._max_seconds = clamped
        self.setMaximumTime(QtCore.QTime(0, 0, 0).addSecs(clamped))

    def set_seconds(self, sec: float) -> None:
        clamped = max(0, min(self._max_seconds, int(round(sec))))
        self.setTime(QtCore.QTime(0, 0, 0).addSecs(clamped))

    def stepEnabled(self) -> QtWidgets.QAbstractSpinBox.StepEnabledFlag:
        if self.isReadOnly() or self._max_seconds <= 0:
            return QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepNone
        flags = QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepNone
        cur = self.seconds()
        if cur < self._max_seconds:
            flags |= QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
        if cur > 0:
            flags |= QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        return flags

    def stepBy(self, steps: int) -> None:
        section = self.currentSection()
        unit = 1
        if section == QtWidgets.QDateTimeEdit.Section.HourSection:
            unit = 3600
        elif section == QtWidgets.QDateTimeEdit.Section.MinuteSection:
            unit = 60
        target = max(0, min(self._max_seconds, self.seconds() + steps * unit))
        self.setTime(QtCore.QTime(0, 0, 0).addSecs(target))
        if section != QtWidgets.QDateTimeEdit.Section.NoSection:
            self.setCurrentSection(section)


class _CleanSplitterHandle(QtWidgets.QSplitterHandle):
    """Frameless splitter handle rendering only a centered minimal grip pill."""

    def __init__(
        self,
        orientation: QtCore.Qt.Orientation,
        parent: QtWidgets.QSplitter,
    ) -> None:
        super().__init__(orientation, parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)
        self._hovered = False
        self._pressed = False

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._pressed = False
            self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        rect = self.rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return

        dark = is_dark_theme_active()
        if self._pressed:
            color = QtGui.QColor("#60A5FA" if dark else "#2563EB")
        elif self._hovered:
            color = QtGui.QColor("#3B82F6")
        else:
            color = QtGui.QColor("#373D4A" if dark else "#CBD5E1")

        active = self._hovered or self._pressed
        if self.orientation() == QtCore.Qt.Orientation.Horizontal:
            pill_w = 2.0
            pill_h = min(float(rect.height()), 44.0 if active else 32.0)
        else:
            pill_w = min(float(rect.width()), 44.0 if active else 32.0)
            pill_h = 2.0

        pill_rect = QtCore.QRectF(
            (rect.width() - pill_w) * 0.5,
            (rect.height() - pill_h) * 0.5,
            pill_w,
            pill_h,
        )

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(pill_rect, 1.0, 1.0)


class _CleanSplitter(QtWidgets.QSplitter):
    """Horizontal/vertical splitter using _CleanSplitterHandle."""

    def createHandle(self) -> QtWidgets.QSplitterHandle:
        return _CleanSplitterHandle(self.orientation(), self)


class MainWindow(QtWidgets.QMainWindow):
    """SubtitleOCR desktop main window."""

    def __init__(
        self,
        check_ffmpeg_on_start: bool = True,
        check_updates_on_start: bool = False,
    ) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1340, 840)
        self.setAcceptDrops(True)

        self.config: AppConfig = load_config()
        self._ocr_engine: OcrEngine | None = None
        self._engine_lock = threading.Lock()
        self._single_worker: SingleOcrWorker | None = None
        self._batch_worker: BatchOcrWorker | None = None
        self._single_ocr_started_at: float | None = None
        self._batch_ocr_started_at: float | None = None
        self._test_worker: FrameTestWorker | None = None
        self._test_frame_active: bool = False
        self._detect_roi_worker: AutoDetectRoiWorker | None = None
        self._current_meta: VideoMeta | None = None
        self._closing = False
        self._last_imported_srt_path: Path | None = None
        self._rois_dirty: bool = False
        self._syncing_quick_ocr = False
        self._available_update: ReleaseInfo | None = None
        self._update_controller = UpdateCheckController(parent=self)
        self._update_controller.checkCompleted.connect(self._on_update_check_completed)

        self._build_ui()
        self._connect_signals()
        self._restore_initial_state()

        if check_ffmpeg_on_start:
            QtCore.QTimer.singleShot(150, self._check_ffmpeg_startup)
        if check_updates_on_start and self.config.auto_check_updates:
            QtCore.QTimer.singleShot(
                UPDATE_CHECK_STARTUP_DELAY_MS,
                self._start_silent_update_check,
            )

    def _build_ui(self) -> None:
        # Top toolbar
        tb = QtWidgets.QToolBar("主工具栏")
        tb.setMovable(False)
        self.addToolBar(tb)
        self.toolbar = tb

        self.act_open = QtGui.QAction("打开视频", self)
        self.act_batch_add = QtGui.QAction("批量添加", self)
        self.act_import = QtGui.QAction("导入 SRT", self)
        self.act_export = QtGui.QAction("导出 SRT", self)
        self.act_export.setEnabled(False)
        self.act_settings = QtGui.QAction("设置", self)

        tb.addAction(self.act_open)
        tb.addAction(self.act_batch_add)
        tb.addSeparator()
        tb.addAction(self.act_import)
        tb.addAction(self.act_export)
        tb.addSeparator()

        quick_ocr_widget = QtWidgets.QWidget(tb)
        quick_ocr_widget.setObjectName("toolbarQuickOcr")
        quick_layout = QtWidgets.QHBoxLayout(quick_ocr_widget)
        quick_layout.setContentsMargins(4, 0, 4, 0)
        quick_layout.setSpacing(6)
        quick_layout.addWidget(QtWidgets.QLabel("OCR 模型:"))

        self.combo_quick_model = QtWidgets.QComboBox()
        self.combo_quick_model.addItem("PP-OCRv6 medium（高精度）", "medium")
        self.combo_quick_model.addItem("PP-OCRv6 small（更快）", "small")
        self.combo_quick_model.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.combo_quick_model.setMinimumWidth(185)
        quick_layout.addWidget(self.combo_quick_model)

        quick_layout.addSpacing(10)
        quick_layout.addWidget(QtWidgets.QLabel("置信度≥"))
        self.spin_quick_conf = QtWidgets.QSpinBox()
        self.spin_quick_conf.setRange(0, 100)
        self.spin_quick_conf.setSingleStep(1)
        self.spin_quick_conf.setSuffix("%")
        self.spin_quick_conf.setFixedWidth(84)
        self.spin_quick_conf.setToolTip("低于该阈值的结果默认不导出")
        quick_layout.addWidget(self.spin_quick_conf)
        self.act_quick_ocr = tb.addWidget(quick_ocr_widget)

        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)

        self.btn_update_available = QtWidgets.QPushButton()
        self.btn_update_available.setObjectName("updateBadgeBtn")
        self.btn_update_available.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.btn_update_available.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
        self.btn_update_available.setToolTip("点击查看新版本更新内容与下载方式")
        self.btn_update_available.clicked.connect(lambda: self.open_update_dialog())
        self.act_update_available = tb.addWidget(self.btn_update_available)
        self.act_update_available.setVisible(False)
        self.btn_update_available.setVisible(False)

        tb.addAction(self.act_settings)

        # Central 2-pane splitter
        central = QtWidgets.QWidget()
        central.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(8)

        splitter = _CleanSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        self.main_splitter = splitter
        outer.addWidget(splitter, stretch=1)

        # Left pane: video preview + OCR execution bar
        left_pane = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        self.player_widget = VideoPlayerWidget(left_pane)
        left_layout.addWidget(self.player_widget, stretch=1)

        # OCR action card
        action_card = QtWidgets.QFrame()
        action_card.setObjectName("panelCard")
        self.action_card = action_card
        action_layout = QtWidgets.QVBoxLayout(action_card)
        action_layout.setContentsMargins(12, 10, 12, 10)
        action_layout.setSpacing(8)

        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        ctrl_row.setSpacing(8)
        ctrl_row.addWidget(QtWidgets.QLabel("识别时段:"))
        self.spin_range_start = DurationTimeEdit()
        self.spin_range_start.setToolTip("识别开始时间（HH:MM:SS）")

        self.spin_range_end = DurationTimeEdit()
        self.spin_range_end.setToolTip(
            "识别结束时间（HH:MM:SS；默认至视频末尾，设为 00:00:00 也表示识别至结尾）"
        )

        ctrl_row.addWidget(self.spin_range_start)
        ctrl_row.addWidget(QtWidgets.QLabel("—"))
        ctrl_row.addWidget(self.spin_range_end)
        ctrl_row.addStretch(1)

        self.btn_cancel_ocr = QtWidgets.QPushButton("取消")
        self.btn_cancel_ocr.setObjectName("dangerBtn")
        self.btn_cancel_ocr.setMinimumWidth(72)
        self.btn_cancel_ocr.setEnabled(False)
        self.btn_start_ocr = QtWidgets.QPushButton("开始识别")
        self.btn_start_ocr.setObjectName("primaryBtn")
        self.btn_start_ocr.setMinimumWidth(92)
        self.btn_start_ocr.setEnabled(False)

        ctrl_row.addWidget(self.btn_cancel_ocr)
        ctrl_row.addWidget(self.btn_start_ocr)
        action_layout.addLayout(ctrl_row)

        divider = QtWidgets.QFrame(action_card)
        divider.setObjectName("cardDivider")
        divider.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        divider.setFixedHeight(1)
        action_layout.addWidget(divider)

        prog_block = QtWidgets.QVBoxLayout()
        prog_block.setContentsMargins(0, 0, 0, 0)
        prog_block.setSpacing(5)

        prog_header = QtWidgets.QHBoxLayout()
        prog_header.setContentsMargins(0, 0, 0, 0)
        prog_header.setSpacing(8)

        self.lbl_stage = QtWidgets.QLabel("就绪")
        self.lbl_stage.setObjectName("stageLabel")
        self.lbl_stage.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        self.lbl_stage.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )

        self.lbl_progress_pct = QtWidgets.QLabel("0%")
        self.lbl_progress_pct.setObjectName("progressPctLabel")
        self.lbl_progress_pct.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        prog_header.addWidget(self.lbl_stage, stretch=1)
        prog_header.addWidget(self.lbl_progress_pct)
        prog_block.addLayout(prog_header)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setObjectName("ocrProgressBar")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.valueChanged.connect(lambda v: self.lbl_progress_pct.setText(f"{v}%"))
        prog_block.addWidget(self.progress_bar)

        action_layout.addLayout(prog_block)

        left_layout.addWidget(action_card)
        splitter.addWidget(left_pane)

        # Right pane: Results table & Batch queue tabs
        self.right_tabs = QtWidgets.QTabWidget()
        self.subtitle_table = SubtitleTableWidget()
        self.batch_panel = BatchQueuePanel()
        self.right_tabs.addTab(self.subtitle_table, "识别结果 (0)")
        self.right_tabs.addTab(self.batch_panel, "批量队列 (0)")
        splitter.addWidget(self.right_tabs)

        splitter.setStretchFactor(0, 62)
        splitter.setStretchFactor(1, 38)
        splitter.setSizes([820, 500])

        # Status bar
        self.lbl_backend_badge = QtWidgets.QLabel()
        self.lbl_ffmpeg_badge = QtWidgets.QLabel()
        self.lbl_ffmpeg_badge.setObjectName("ffmpegAlertBadge")
        self.statusBar().addPermanentWidget(self.lbl_ffmpeg_badge)
        self.lbl_ffmpeg_badge.hide()
        self.statusBar().addPermanentWidget(self.lbl_backend_badge)
        self.statusBar().showMessage("拖入视频或点击「打开视频」开始")

        # Space shortcut for Play/Pause when not typing into input widgets
        space_sc = QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Space), self)
        space_sc.activated.connect(self._on_space_shortcut)

    def _connect_signals(self) -> None:
        self.act_open.triggered.connect(self._on_open_video_dialog)
        self.act_batch_add.triggered.connect(self._on_batch_add_dialog)
        self.act_import.triggered.connect(self.import_srt_dialog)
        self.act_export.triggered.connect(self.export_current_srt)
        self.act_settings.triggered.connect(self.open_settings_dialog)

        self.player_widget.roisChanged.connect(self._on_rois_changed)
        self.player_widget.testCurrentFrameRequested.connect(self.test_current_frame)
        self.player_widget.autoDetectMainRoiRequested.connect(self.auto_detect_main_roi)
        self.player_widget.activeSubtitlesChanged.connect(self._on_active_subtitles_changed)
        self.combo_quick_model.currentIndexChanged.connect(self._on_quick_model_changed)
        self.spin_quick_conf.valueChanged.connect(self._on_quick_conf_changed)
        self.btn_start_ocr.clicked.connect(self.start_single_ocr)
        self.btn_cancel_ocr.clicked.connect(self.cancel_active_ocr)

        self.subtitle_table.seekRequested.connect(
            lambda sec: self.player_widget.seek_to_sec(sec, pause=True, sync_scroll=False)
        )
        self.subtitle_table.importRequested.connect(self.import_srt_dialog)
        self.subtitle_table.exportRequested.connect(self.export_current_srt)
        self.subtitle_table.entriesChanged.connect(self._on_entries_count_changed)
        self.subtitle_table.entryEdited.connect(self._on_subtitle_entry_edited)
        self.subtitle_table.candidatesRestored.connect(self._on_candidates_restored)

        self.batch_panel.set_initial_dir_provider(self._video_dialog_initial_dir)
        self.batch_panel.directorySelected.connect(lambda d: self._remember_video_dir(Path(d)))
        self.batch_panel.startBatchRequested.connect(self.start_batch_ocr)
        self.batch_panel.cancelBatchRequested.connect(self.cancel_active_ocr)
        self.batch_panel.openItemRequested.connect(self._on_open_batch_item)
        self.batch_panel.assignCurrentRoiRequested.connect(self._on_assign_roi_to_batch_item)
        self.batch_panel.queueCountChanged.connect(
            lambda n: self.right_tabs.setTabText(1, f"批量队列 ({n})")
        )

    def _current_model_label(self) -> str:
        variant = self.config.ocr_settings.model_variant
        return MODEL_VARIANT_SHORT_LABELS.get(variant, MODEL_VARIANT_SHORT_LABELS[DEFAULT_OCR_MODEL_VARIANT])

    def _sync_quick_ocr_controls(self) -> None:
        self._syncing_quick_ocr = True
        try:
            idx = self.combo_quick_model.findData(self.config.ocr_settings.model_variant)
            if idx >= 0:
                self.combo_quick_model.setCurrentIndex(idx)
            self.spin_quick_conf.setValue(
                max(0, min(100, int(round(self.config.ocr_settings.min_confidence * 100))))
            )
        finally:
            self._syncing_quick_ocr = False

    def _is_loaded_engine_current(self) -> bool:
        eng = self._ocr_engine
        s = self.config.ocr_settings
        return (
            eng is not None
            and eng.requested_gpu == bool(s.use_gpu)
            and int(getattr(eng, "requested_gpu_device_id", -1)) == int(s.gpu_device_id)
            and eng.model_variant == s.model_variant
            and eng.requested_cpu_threads == int(s.cpu_threads)
        )

    def _expected_backend_text(self) -> str:
        s = self.config.ocr_settings
        threads = resolve_cpu_threads(s.cpu_threads)
        if s.use_gpu and sys.platform == "darwin":
            if is_metal_gpu_available():
                return "CoreML MLProgram (Apple GPU，待加载)"
            return f"CPU ({threads}线程，GPU不可用)"
        if s.use_gpu and sys.platform == "win32":
            preferred = get_preferred_windows_gpu(s.gpu_device_id)
            if preferred is not None:
                return f"DirectML ({preferred.name}，待加载)"
            return f"CPU ({threads}线程，GPU不可用)"
        return f"CPU ({threads}线程，待加载)"

    def _current_backend_status_text(self) -> str:
        if self._is_loaded_engine_current():
            assert self._ocr_engine is not None
            return self._ocr_engine.active_backend
        return self._expected_backend_text()

    def _refresh_backend_badge(self, initializing: bool = False) -> None:
        if initializing:
            self.lbl_backend_badge.setText(f"模型：{self._current_model_label()} | 后端：初始化中...")
            self.lbl_backend_badge.setToolTip("正在加载并预热 OCR 引擎，请稍候...")
            return

        backend_text = self._current_backend_status_text()
        self.lbl_backend_badge.setText(f"模型：{self._current_model_label()} | 后端：{backend_text}")
        eng = self._ocr_engine
        if self._is_loaded_engine_current() and eng is not None and eng.fallback_reason:
            self.lbl_backend_badge.setToolTip(f"GPU 回退原因：{eng.fallback_reason}")
        elif "Apple GPU" in backend_text:
            self.lbl_backend_badge.setToolTip("CoreML MLProgram 双 Worker 并发静态分桶推理（Apple GPU）")
        elif "DirectML" in backend_text:
            self.lbl_backend_badge.setToolTip("DirectML 批量分桶 GPU 推理 + FFmpeg D3D11VA 硬件解码（Windows GPU）")
        else:
            self.lbl_backend_badge.setToolTip(backend_text)

    def _on_engine_ready(self, model_label: str, active_backend: str) -> None:
        self.lbl_backend_badge.setText(f"模型：{model_label} | 后端：{active_backend}")
        eng = self._ocr_engine
        if eng is not None and eng.fallback_reason:
            self.lbl_backend_badge.setToolTip(f"GPU 回退原因：{eng.fallback_reason}")
        elif "Apple GPU" in active_backend:
            self.lbl_backend_badge.setToolTip("CoreML MLProgram 双 Worker 并发静态分桶推理（Apple GPU）")
        elif "DirectML" in active_backend:
            self.lbl_backend_badge.setToolTip("DirectML 批量分桶 GPU 推理 + FFmpeg D3D11VA 硬件解码（Windows GPU）")
        else:
            self.lbl_backend_badge.setToolTip(active_backend)

    def _save_config_quietly(self) -> None:
        try:
            save_config(self.config)
            self._rois_dirty = False
        except OSError:
            pass

    def _restore_initial_state(self) -> None:
        self.player_widget.reset_rois_to_default(emit_signal=False)
        self._sync_quick_ocr_controls()
        self._refresh_ffmpeg_badge()
        self._refresh_backend_badge()
        central = self.centralWidget()
        if central is not None:
            central.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def _get_or_init_engine(
        self,
        use_gpu: bool,
        model_variant: str,
        cpu_threads: int = 0,
        gpu_device_id: int | None = None,
    ) -> OcrEngine:
        resolved_gpu_id = (
            int(self.config.ocr_settings.gpu_device_id)
            if gpu_device_id is None
            else int(gpu_device_id)
        )
        with self._engine_lock:
            if (
                self._ocr_engine is not None
                and self._ocr_engine.requested_gpu == use_gpu
                and self._ocr_engine.requested_gpu_device_id == resolved_gpu_id
                and self._ocr_engine.model_variant == model_variant
                and self._ocr_engine.requested_cpu_threads == cpu_threads
            ):
                return self._ocr_engine
            self._ocr_engine = OcrEngine(
                use_gpu=use_gpu,
                model_variant=model_variant,
                cpu_threads=cpu_threads,
                gpu_device_id=resolved_gpu_id,
            )
            return self._ocr_engine

    def _cleanup_worker_ref(self, attr_name: str, worker: QtCore.QThread) -> None:
        if getattr(self, attr_name, None) is worker:
            setattr(self, attr_name, None)
        worker.deleteLater()

    def _drop_ocr_engine(self) -> None:
        if not self._is_any_ocr_task_running():
            with self._engine_lock:
                old_engine = self._ocr_engine
                self._ocr_engine = None
            if old_engine is not None:
                release_fn = getattr(old_engine, "release_cached_sessions", None)
                if callable(release_fn):
                    release_fn(keep_rec=0, keep_det=0)
                gc.collect()
        else:
            self._ocr_engine = None

    def _on_quick_model_changed(self) -> None:
        if self._syncing_quick_ocr:
            return
        variant = str(self.combo_quick_model.currentData() or DEFAULT_OCR_MODEL_VARIANT)
        if variant == self.config.ocr_settings.model_variant:
            return
        self.config.ocr_settings.model_variant = variant
        self._drop_ocr_engine()
        self._refresh_backend_badge()
        self._save_config_quietly()

    def _on_quick_conf_changed(self, value: int) -> None:
        if self._syncing_quick_ocr:
            return
        self.config.ocr_settings.min_confidence = round(int(value) / 100.0, 2)
        self._save_config_quietly()

    def _refresh_ffmpeg_badge(self) -> Path | None:
        ff = find_ffmpeg(self.config.custom_ffmpeg_path)
        self.player_widget.set_ffmpeg_path(ff)
        if ff is not None:
            self.lbl_ffmpeg_badge.clear()
            self.lbl_ffmpeg_badge.setToolTip("")
            self.lbl_ffmpeg_badge.hide()
        else:
            self.lbl_ffmpeg_badge.setText("FFmpeg：未找到")
            self.lbl_ffmpeg_badge.setToolTip("未检测到外部 FFmpeg，请在设置中指定路径或安装 FFmpeg")
            self.lbl_ffmpeg_badge.show()
        return ff

    def _check_ffmpeg_startup(self) -> None:
        if self._refresh_ffmpeg_badge() is None:
            self._show_missing_ffmpeg_dialog()

    def _show_missing_ffmpeg_dialog(self) -> None:
        msg = QtWidgets.QMessageBox(self)
        msg.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg.setWindowTitle("未检测到 FFmpeg")
        if sys.platform == "darwin":
            guide = (
                "SubtitleOCR 需要依赖外部 FFmpeg 工具解码视频画面。\n\n"
                "未在应用同目录、系统 PATH 或 Homebrew 路径中检测到 ffmpeg，请选择以下任一方式安装：\n"
                "1. 在终端运行：brew install ffmpeg\n"
                "2. 将 ffmpeg 可执行文件放到 SubtitleOCR.app 所在同一目录下\n"
                "3. 点击「打开设置」手动选择本机的 ffmpeg 路径"
            )
        else:
            guide = (
                "SubtitleOCR 需要依赖外部 FFmpeg 工具解码视频画面。\n\n"
                "未在程序同目录、系统 PATH 或常见安装路径中检测到 ffmpeg.exe，请选择以下任一方式安装：\n"
                "1. 在终端运行：winget install Gyan.FFmpeg（安装后重新打开程序）\n"
                "2. 将 ffmpeg.exe（与 ffprobe.exe）放到 SubtitleOCR.exe 同一目录下\n"
                "3. 点击「打开设置」手动选择本机的 ffmpeg.exe 路径"
            )
        msg.setText(guide)
        btn_settings = msg.addButton("打开设置", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("稍后处理", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() == btn_settings:
            self.open_settings_dialog()

    def _require_ffmpeg(self) -> Path | None:
        ff = self._refresh_ffmpeg_badge()
        if ff is None:
            self._show_missing_ffmpeg_dialog()
            ff = self._refresh_ffmpeg_badge()
        return ff

    def _on_space_shortcut(self) -> None:
        if self._is_any_ocr_task_running():
            return
        focus = QtWidgets.QApplication.focusWidget()
        if isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox)):
            return
        if self.subtitle_table.table.state() == QtWidgets.QAbstractItemView.State.EditingState:
            return
        self.player_widget.toggle_play()

    def _video_dialog_initial_dir(self) -> str:
        saved = self.config.last_video_dir.strip()
        if saved:
            candidate = Path(saved)
            if candidate.is_dir():
                return str(candidate)
        return str(get_default_downloads_dir())

    def _remember_video_dir(self, directory: Path) -> None:
        if not directory.is_dir():
            return
        self.config.last_video_dir = str(directory)
        self._save_config_quietly()

    def _on_open_video_dialog(self) -> None:
        exts = " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "打开视频文件",
            self._video_dialog_initial_dir(),
            f"视频文件 ({exts});;所有文件 (*)",
        )
        if file_path:
            chosen = Path(file_path)
            self._remember_video_dir(chosen.parent)
            self.load_video_file(chosen)

    def _on_batch_add_dialog(self) -> None:
        exts = " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "批量添加视频",
            self._video_dialog_initial_dir(),
            f"视频文件 ({exts});;所有文件 (*)",
        )
        if files:
            chosen = [Path(f) for f in files]
            self._remember_video_dir(chosen[0].parent)
            added = self.batch_panel.add_videos(chosen)
            if added > 0:
                self.right_tabs.setCurrentIndex(1)

    def load_video_file(
        self,
        video_path: Path,
        override_rois: dict[RoiRole, NormalizedRect] | None = None,
        entries: list[SubtitleEntry] | None = None,
    ) -> bool:
        ff = self._require_ffmpeg()
        if ff is None:
            return False

        try:
            meta = probe_video(video_path, ff)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "打开视频失败", str(exc))
            return False

        if self._rois_dirty:
            self._save_config_quietly()

        self._current_meta = meta
        self._last_imported_srt_path = None
        if override_rois is not None:
            rois = clone_rois(override_rois)
            roi_source = "独立字幕框"
        else:
            remembered = self.config.get_video_rois(video_path, touch=True)
            if remembered is not None:
                rois = remembered
                self._rois_dirty = True
                roi_source = "已恢复上次字幕框"
            else:
                rois = default_rois()
                roi_source = "默认字幕框"
        self.player_widget.load_video(meta, rois=rois)
        if meta.duration_sec > 0:
            dur_sec = min(
                DurationTimeEdit.MAX_SECONDS,
                max(0, int(round(meta.duration_sec * 1000.0)) // 1000),
            )
            self.spin_range_start.set_max_seconds(dur_sec)
            self.spin_range_end.set_max_seconds(dur_sec)
            self.spin_range_start.set_seconds(0)
            self.spin_range_end.set_seconds(dur_sec)
        else:
            self.spin_range_start.set_max_seconds(DurationTimeEdit.MAX_SECONDS)
            self.spin_range_end.set_max_seconds(DurationTimeEdit.MAX_SECONDS)
            self.spin_range_start.set_seconds(0)
            self.spin_range_end.set_seconds(0)

        self.subtitle_table.set_entries(entries or [])
        if entries:
            self.player_widget.set_completed_subtitles(entries)
        else:
            self.player_widget.clear_subtitles()
        locked = self._is_any_ocr_task_running()
        self.btn_start_ocr.setEnabled(not locked)
        self.player_widget.set_auto_detect_running(False, video_loaded=not locked)
        self.player_widget.btn_test_frame.setEnabled(not locked)
        self.player_widget.set_playback_controls_enabled(not locked)
        self.player_widget.set_roi_editing_enabled(not locked)
        self.progress_bar.setValue(0)
        self.lbl_stage.setText("就绪")
        self.statusBar().showMessage(
            f"已加载：{video_path.name} ({meta.width}x{meta.height}, {meta.fps:.2f} fps, {meta.duration_sec:.1f}s) · {roi_source}"
        )
        return True

    def _is_test_frame_running(self) -> bool:
        return self._test_frame_active or (
            self._test_worker is not None and self._test_worker.isRunning()
        )

    def _is_any_ocr_task_running(self) -> bool:
        return self._is_busy() or self._is_test_frame_running()

    def _is_busy(self) -> bool:
        return (
            (self._single_worker is not None and self._single_worker.isRunning())
            or (self._batch_worker is not None and self._batch_worker.isRunning())
            or (self._detect_roi_worker is not None and self._detect_roi_worker.isRunning())
        )

    def _set_busy_ui(self, busy: bool) -> None:
        has_video = self._current_meta is not None
        locked = busy or self._test_frame_active
        self.btn_start_ocr.setEnabled(not locked and has_video)
        self.btn_cancel_ocr.setEnabled(busy)
        self.player_widget.btn_test_frame.setEnabled(not locked and has_video)
        self.player_widget.set_playback_controls_enabled(not locked)
        self.player_widget.set_roi_editing_enabled(not locked)
        if locked:
            self.player_widget.set_auto_detect_running(False, video_loaded=False)
        else:
            self.player_widget.set_auto_detect_running(False, video_loaded=has_video)
        self.combo_quick_model.setEnabled(not locked)
        self.spin_quick_conf.setEnabled(not locked)
        self.spin_range_start.setEnabled(not locked)
        self.spin_range_end.setEnabled(not locked)
        self.act_open.setEnabled(not locked)
        self.act_batch_add.setEnabled(not locked)
        self.act_import.setEnabled(not locked)
        self.act_settings.setEnabled(not locked)
        self.subtitle_table.setEnabled(not locked)
        self.subtitle_table.set_import_enabled(not locked)
        self.batch_panel.set_running(locked)

    def _on_rois_changed(self, rois: dict[RoiRole, NormalizedRect]) -> None:
        if self._current_meta is None:
            return
        if is_default_rois(rois):
            if self.config.clear_video_rois(self._current_meta.path):
                self._save_config_quietly()
            return
        self.config.set_video_rois(self._current_meta.path, rois)
        self._rois_dirty = True

    def _on_entries_count_changed(self, count: int) -> None:
        self.right_tabs.setTabText(0, f"识别结果 ({count})")
        self.act_export.setEnabled(count > 0)
        self._sync_player_subtitles()

    def _on_candidates_restored(self) -> None:
        if not self.player_widget.has_completed_subtitles():
            self.player_widget.set_completed_subtitles(self.subtitle_table.entries())

    def _on_subtitle_entry_edited(self, row: int) -> None:
        del row
        self._sync_player_subtitles()

    def _sync_player_subtitles(self) -> None:
        if self.player_widget.has_completed_subtitles():
            self.player_widget.update_subtitles(self.subtitle_table.entries())

    def _on_active_subtitles_changed(
        self,
        active_rows: tuple[int, ...],
        scroll_row: int | None,
    ) -> None:
        self.subtitle_table.set_active_playback_rows(active_rows, scroll_to_row=scroll_row)

    def test_current_frame(self) -> None:
        if self._current_meta is None or self._is_any_ocr_task_running():
            return

        bgr = self.player_widget.grab_current_frame_bgr()
        if bgr is None:
            QtWidgets.QMessageBox.warning(self, "试识别失败", "无法获取当前视频帧，请先播放或检查 FFmpeg。")
            return

        self._test_frame_active = True
        self._set_busy_ui(False)
        self.lbl_stage.setText("正在试识别当前帧…")
        if not self._is_loaded_engine_current():
            self._refresh_backend_badge(initializing=True)
        self._test_worker = FrameTestWorker(
            frame_bgr=bgr,
            rois=self.player_widget.rois(),
            min_confidence=self.config.ocr_settings.min_confidence,
            use_gpu=self.config.ocr_settings.use_gpu,
            model_variant=self.config.ocr_settings.model_variant,
            cpu_threads=self.config.ocr_settings.cpu_threads,
            engine_provider=self._get_or_init_engine,
            parent=self,
        )
        self._test_worker.engineReady.connect(self._on_engine_ready)
        self._test_worker.completed.connect(self._on_test_frame_completed)
        self._test_worker.failed.connect(self._on_test_frame_failed)
        test_worker = self._test_worker
        test_worker.finished.connect(
            lambda worker=test_worker: self._cleanup_worker_ref("_test_worker", worker)
        )
        self._test_worker.start()

    def _on_test_frame_completed(self, results: dict, active_backend: str) -> None:
        self._test_frame_active = False
        if self._closing:
            return
        self._set_busy_ui(False)
        self.lbl_stage.setText("试识别完成")
        self._on_engine_ready(self._current_model_label(), active_backend)

        min_conf = self.config.ocr_settings.min_confidence
        lines: list[str] = []
        for role in (RoiRole.MAIN, RoiRole.TOP_NOTE):
            if role in results:
                txt, conf = results[role]
                if txt:
                    lines.append(f"【{role.label}】(置信度 {conf * 100:.1f}%):\n{txt}")
                else:
                    lines.append(
                        f"【{role.label}】: （未检测到文本或低于置信度阈值 {int(round(min_conf * 100))}%）"
                    )

        QtWidgets.QMessageBox.information(self, "当前帧试识别结果", "\n\n".join(lines))

    def _on_test_frame_failed(self, err: str) -> None:
        self._test_frame_active = False
        if self._closing:
            return
        self._set_busy_ui(False)
        self.lbl_stage.setText("试识别失败")
        self._refresh_backend_badge()
        QtWidgets.QMessageBox.critical(self, "试识别失败", err)

    def auto_detect_main_roi(self) -> None:
        if self._current_meta is None or self._is_any_ocr_task_running():
            return
        ff = self._require_ffmpeg()
        if ff is None:
            return

        self.progress_bar.setValue(0)
        self.lbl_stage.setText("正在准备主字幕定位…")
        if not self._is_loaded_engine_current():
            self._refresh_backend_badge(initializing=True)
        self._set_busy_ui(True)
        self.player_widget.set_auto_detect_running(True, video_loaded=True)

        self._detect_roi_worker = AutoDetectRoiWorker(
            video_meta=copy.deepcopy(self._current_meta),
            ffmpeg_path=ff,
            use_gpu=self.config.ocr_settings.use_gpu,
            model_variant=self.config.ocr_settings.model_variant,
            cpu_threads=self.config.ocr_settings.cpu_threads,
            engine_provider=self._get_or_init_engine,
            parent=self,
        )
        self._detect_roi_worker.engineReady.connect(self._on_engine_ready)
        self._detect_roi_worker.progressChanged.connect(self._on_auto_detect_progress)
        self._detect_roi_worker.completed.connect(self._on_auto_detect_completed)
        self._detect_roi_worker.failed.connect(self._on_auto_detect_failed)
        self._detect_roi_worker.cancelled.connect(self._on_auto_detect_cancelled)
        detect_worker = self._detect_roi_worker
        detect_worker.finished.connect(
            lambda worker=detect_worker: self._cleanup_worker_ref(
                "_detect_roi_worker", worker
            )
        )
        self._detect_roi_worker.start()

    def _on_auto_detect_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(int(round(pct * 100)))
        self.lbl_stage.setText(msg)

    def _on_auto_detect_completed(
        self,
        result: AutoDetectRoiResult,
        video_path_str: str,
        active_backend: str,
    ) -> None:
        self._set_busy_ui(False)
        self._on_engine_ready(self._current_model_label(), active_backend)
        if self._current_meta is None or str(self._current_meta.path) != video_path_str:
            return

        if result.detected and result.rect is not None:
            updated = self.player_widget.rois()
            updated[RoiRole.MAIN] = result.rect
            self.player_widget.set_rois(updated, emit_signal=True)
            self.player_widget.canvas.set_active_role(RoiRole.MAIN)
            px, py, pw, ph = result.rect.to_pixel_rect(
                self._current_meta.width, self._current_meta.height
            )
            self.progress_bar.setValue(100)
            self.lbl_stage.setText(
                f"已定位主字幕区域（抽查 {result.sampled_frames} 帧）"
            )
            self.statusBar().showMessage(
                f"已调整主字幕框（X={px}, Y={py}, W={pw}, H={ph}）"
            )
        else:
            self.progress_bar.setValue(0)
            self.lbl_stage.setText("未检测到稳定的主字幕区域")
            self.statusBar().showMessage("未检测到稳定的主字幕区域，已保留原字幕框")
            reason = result.reason or "未在画面中检测到稳定出现的主字幕。"
            QtWidgets.QMessageBox.information(
                self,
                "未检测到主字幕",
                f"{reason}\n\n已保留原字幕框。请先确认原画面中有硬字幕。"
                "如果只有可关闭的软字幕，可以直接提取字幕轨。"
                "\n如需继续，请手动调整字幕框后再开始识别。",
            )

    def _on_auto_detect_failed(self, err: str) -> None:
        self._set_busy_ui(False)
        self.progress_bar.setValue(0)
        self.lbl_stage.setText("自动检测出错")
        self._refresh_backend_badge()
        QtWidgets.QMessageBox.critical(self, "自动检测主字幕失败", err)

    def _on_auto_detect_cancelled(self) -> None:
        self._set_busy_ui(False)
        self.progress_bar.setValue(0)
        self.lbl_stage.setText("已取消")
        self._refresh_backend_badge()
        self.statusBar().showMessage("自动检测已取消")

    def _resolve_ocr_range_seconds(self) -> tuple[float, float | None]:
        start_sec = float(self.spin_range_start.seconds())
        end_val = self.spin_range_end.seconds()
        max_end_sec = self.spin_range_end.max_seconds()
        at_video_end = (
            self._current_meta is not None
            and self._current_meta.duration_sec > 0
            and max_end_sec > 0
            and end_val >= max_end_sec
        )
        end_sec = None if (end_val <= start_sec or at_video_end) else float(end_val)
        return start_sec, end_sec

    def start_single_ocr(self) -> None:
        if self._current_meta is None or self._is_any_ocr_task_running():
            return
        ff = self._require_ffmpeg()
        if ff is None:
            return

        rois = self.player_widget.rois()
        if RoiRole.MAIN not in rois:
            QtWidgets.QMessageBox.warning(self, "缺少框选区域", "请先在画面上框选主字幕区域。")
            return
        if self._rois_dirty:
            self._save_config_quietly()

        settings = copy.deepcopy(self.config.ocr_settings)
        settings.start_sec, settings.end_sec = self._resolve_ocr_range_seconds()

        # Preserve the current proofreading session until a result is ready.
        self.right_tabs.setCurrentIndex(0)
        self.progress_bar.setValue(0)
        self.lbl_stage.setText("正在准备字幕识别…")
        if not self._is_loaded_engine_current():
            self._refresh_backend_badge(initializing=True)
        self._set_busy_ui(True)

        self._single_worker = SingleOcrWorker(
            video_path=self._current_meta.path,
            rois=rois,
            settings=settings,
            ffmpeg_path=ff,
            engine_provider=self._get_or_init_engine,
            parent=self,
        )
        self._single_worker.engineReady.connect(self._on_engine_ready)
        self._single_worker.progressChanged.connect(self._on_single_progress)
        self._single_worker.finishedEntries.connect(self._on_single_finished)
        self._single_worker.failed.connect(self._on_single_failed)
        self._single_worker.cancelled.connect(self._on_single_cancelled)
        single_worker = self._single_worker
        single_worker.finished.connect(
            lambda worker=single_worker: self._cleanup_worker_ref(
                "_single_worker", worker
            )
        )
        self._single_ocr_started_at = time.monotonic()
        self._single_worker.start()

    def _on_single_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(int(round(pct * 100)))
        self.lbl_stage.setText(msg)

    def _on_single_finished(self, entries: list[SubtitleEntry], active_backend: str) -> None:
        started_at = self._single_ocr_started_at
        self._single_ocr_started_at = None
        self._set_busy_ui(False)
        worker = self.sender()
        pending = getattr(worker, "pending_review", ())
        summary = getattr(worker, "completion_message", "") or result_summary(len(entries), len(pending))
        self._on_engine_ready(self._current_model_label(), active_backend)
        self._last_imported_srt_path = None
        self.subtitle_table.set_entries(entries)
        self.subtitle_table.set_pending_review(pending)
        self.player_widget.set_completed_subtitles(entries)
        self.progress_bar.setValue(100)
        self.lbl_stage.setText(summary)
        self.statusBar().showMessage(_append_elapsed_text(summary, started_at))

    def _on_single_failed(self, err: str) -> None:
        self._single_ocr_started_at = None
        self._set_busy_ui(False)
        self.lbl_stage.setText("识别出错")
        self._refresh_backend_badge()
        QtWidgets.QMessageBox.critical(self, "OCR 识别失败", err)

    def _on_single_cancelled(self) -> None:
        self._single_ocr_started_at = None
        self._set_busy_ui(False)
        self.lbl_stage.setText("已取消")
        self._refresh_backend_badge()
        self.statusBar().showMessage("识别已取消")

    def start_batch_ocr(self) -> None:
        if self._is_any_ocr_task_running():
            return
        ff = self._require_ffmpeg()
        if ff is None:
            return

        items = self.batch_panel.items()
        if not items:
            return

        shared_rois = self.player_widget.rois()
        if self.batch_panel.use_shared_rois() and RoiRole.MAIN not in shared_rois:
            QtWidgets.QMessageBox.warning(self, "缺少框选区域", "请先在预览画面中设置主字幕框。")
            return

        pending = [
            (idx, it)
            for idx, it in enumerate(items)
            if it.status in {BatchItemStatus.PENDING, BatchItemStatus.FAILED, BatchItemStatus.CANCELLED}
        ]
        if not pending:
            pending = list(enumerate(items))
        if self._rois_dirty:
            self._save_config_quietly()

        for idx, _ in pending:
            self.batch_panel.update_item_state(idx, BatchItemStatus.PENDING, 0.0)

        self._set_busy_ui(True)
        self.lbl_stage.setText(f"正在准备 {self._current_model_label()} 模型…")
        self.progress_bar.setValue(0)
        if not self._is_loaded_engine_current():
            self._refresh_backend_badge(initializing=True)

        settings = copy.deepcopy(self.config.ocr_settings)
        self._batch_worker = BatchOcrWorker(
            items=[
                (
                    idx,
                    replace(
                        item,
                        output_srt_path=item.video_path.with_suffix(".srt"),
                        custom_rois=item.custom_rois
                        or self.config.get_video_rois(item.video_path, touch=False),
                    ),
                )
                for idx, item in pending
            ],
            shared_rois=shared_rois,
            use_shared_rois=self.batch_panel.use_shared_rois(),
            settings=settings,
            ffmpeg_path=ff,
            engine_provider=self._get_or_init_engine,
            parent=self,
        )
        self._batch_worker.engineReady.connect(self._on_engine_ready)
        self._batch_worker.itemStarted.connect(self._on_batch_item_started)
        self._batch_worker.itemProgress.connect(self._on_batch_item_progress)
        self._batch_worker.itemFinished.connect(self._on_batch_item_finished)
        self._batch_worker.itemFailed.connect(
            lambda idx, err: self.batch_panel.update_item_state(idx, BatchItemStatus.FAILED, 0.0, err)
        )
        self._batch_worker.itemCancelled.connect(
            lambda idx: self.batch_panel.update_item_state(idx, BatchItemStatus.CANCELLED, 0.0)
        )
        self._batch_worker.batchFinished.connect(self._on_batch_finished)
        batch_worker = self._batch_worker
        batch_worker.finished.connect(
            lambda worker=batch_worker: self._cleanup_worker_ref("_batch_worker", worker)
        )
        self._batch_ocr_started_at = time.monotonic()
        self._batch_worker.start()

    def _on_batch_item_started(self, idx: int) -> None:
        self._on_batch_item_progress(idx, 0.0, "正在准备字幕识别…")

    def _on_batch_item_progress(self, idx: int, pct: float, msg: str) -> None:
        self.batch_panel.update_item_state(idx, BatchItemStatus.RUNNING, pct)
        self.progress_bar.setValue(int(round(pct * 100)))
        self.lbl_stage.setText(f"[队列 #{idx + 1}] {msg}")

    def _on_batch_item_finished(
        self, idx: int, entries: list[SubtitleEntry], output: Path, rois: dict[RoiRole, NormalizedRect]
    ) -> None:
        item = self.batch_panel.item_at(idx)
        if item is not None:
            item.entries = entries
            item.output_srt_path = output
            item.result_rois = clone_rois(rois)
        self.batch_panel.update_item_state(idx, BatchItemStatus.DONE, 1.0)
        self.progress_bar.setValue(100)
        self.lbl_stage.setText(f"[队列 #{idx + 1}] 已保存 {len(entries)} 条字幕")

    def _on_batch_finished(self, active_backend: str) -> None:
        started_at = self._batch_ocr_started_at
        self._batch_ocr_started_at = None
        self._set_busy_ui(False)
        if active_backend:
            self._on_engine_ready(self._current_model_label(), active_backend)
        else:
            self._refresh_backend_badge()
        # Retries only include the rows scheduled for this run.
        items = self.batch_panel.items()
        if self._batch_worker is not None:
            items = [items[idx] for idx, _ in self._batch_worker.items]
        statuses = [item.status for item in items]
        done = statuses.count(BatchItemStatus.DONE)
        failed = statuses.count(BatchItemStatus.FAILED)
        cancelled = statuses.count(BatchItemStatus.CANCELLED)
        if cancelled:
            summary = f"批量识别已取消（完成 {done} 个，失败 {failed} 个，取消 {cancelled} 个）"
        else:
            summary = f"批量识别完成（成功 {done} 个，失败 {failed} 个）"
        if statuses and statuses[-1] != BatchItemStatus.DONE:
            self.progress_bar.setValue(0)
        self.lbl_stage.setText(summary)
        self.statusBar().showMessage(_append_elapsed_text(summary, started_at))

    def _on_open_batch_item(self, idx: int) -> None:
        if self._is_any_ocr_task_running():
            return
        item = self.batch_panel.item_at(idx)
        if item is None:
            return
        rois = item.result_rois or (None if self.batch_panel.use_shared_rois() else item.custom_rois)
        if self.load_video_file(item.video_path, override_rois=rois, entries=item.entries):
            if item.entries:
                self.right_tabs.setCurrentIndex(0)

    def _on_assign_roi_to_batch_item(self, idx: int) -> None:
        item = self.batch_panel.item_at(idx)
        if item is None:
            return
        item.custom_rois = clone_rois(self.player_widget.rois())
        self.batch_panel.refresh_row_labels()
        self.statusBar().showMessage(f"已将当前框选比例保存给：{item.video_path.name}")

    def cancel_active_ocr(self) -> None:
        if self._single_worker is not None and self._single_worker.isRunning():
            self._single_worker.cancel()
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.cancel()
        if self._detect_roi_worker is not None and self._detect_roi_worker.isRunning():
            self._detect_roi_worker.cancel()
        self.lbl_stage.setText("正在取消…")

    def _srt_dialog_initial_dir(self) -> str:
        if self._current_meta is not None and self._current_meta.path.parent.is_dir():
            return str(self._current_meta.path.parent)
        if self._last_imported_srt_path is not None and self._last_imported_srt_path.parent.is_dir():
            return str(self._last_imported_srt_path.parent)
        return self._video_dialog_initial_dir()

    def import_srt_dialog(self) -> bool:
        if self._is_any_ocr_task_running():
            return False
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "导入 SRT 字幕",
            self._srt_dialog_initial_dir(),
            "SRT 字幕 (*.srt);;所有文件 (*)",
        )
        if not file_path:
            return False
        return self.import_srt_file(Path(file_path))

    def import_srt_file(self, srt_path: Path) -> bool:
        if self._is_any_ocr_task_running():
            return False
        try:
            entries = read_srt(srt_path)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "导入 SRT 失败", str(exc))
            return False

        if not entries:
            QtWidgets.QMessageBox.warning(
                self,
                "未检测到有效字幕",
                f"在 {srt_path.name} 中未解析到任何有效字幕条目。",
            )
            return False

        self._last_imported_srt_path = srt_path
        self.subtitle_table.set_entries(entries)
        self.right_tabs.setCurrentIndex(0)
        if self._current_meta is not None:
            self.player_widget.set_completed_subtitles(entries)
        else:
            self.player_widget.clear_subtitles()

        top_count = sum(1 for entry in entries if entry.role == RoiRole.TOP_NOTE)
        main_count = len(entries) - top_count
        if top_count > 0:
            summary = f"共 {len(entries)} 条：主字幕 {main_count} 条，注释字幕 {top_count} 条"
        else:
            summary = f"共 {len(entries)} 条主字幕"
        self.statusBar().showMessage(f"已导入 SRT：{srt_path.name}（{summary}）")
        return True

    def export_current_srt(self) -> None:
        entries = self.subtitle_table.entries()
        if not entries:
            QtWidgets.QMessageBox.information(self, "暂无字幕", "当前没有可导出的字幕内容。")
            return

        if self._current_meta is not None:
            default_path = self._current_meta.path.with_suffix(".srt")
        elif self._last_imported_srt_path is not None:
            default_path = self._last_imported_srt_path
        else:
            default_path = Path("subtitles.srt")
        out_file, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "导出标准 UTF-8 SRT 字幕", str(default_path), "SRT 字幕 (*.srt)"
        )
        if not out_file:
            return
        out_path = Path(out_file)
        if out_path.suffix.lower() != ".srt":
            out_path = out_path.with_suffix(".srt")
        try:
            write_srt(entries, out_path)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "导出 SRT 失败", str(exc))
            return
        self.statusBar().showMessage(f"已导出 SRT：{out_path}")

    def _start_silent_update_check(self) -> None:
        if not self.config.auto_check_updates:
            return
        self._update_controller.start_check(
            current_version=APP_VERSION,
            etag=self.config.update_check_etag,
            cached_release=self.config.cached_latest_release,
            manual=False,
        )

    def _set_available_update(self, release: ReleaseInfo | None) -> None:
        self._available_update = release
        if release is None:
            self.btn_update_available.clearFocus()
            self.act_update_available.setVisible(False)
            self.btn_update_available.setVisible(False)
            self.btn_update_available.setText("")
            return
        self.btn_update_available.setText(f"发现新版本 v{release.version}")
        self.act_update_available.setVisible(True)
        self.btn_update_available.setVisible(True)

    def _on_update_version_ignored(self, version: str) -> None:
        self.config.ignored_update_version = normalize_version(version)
        self._set_available_update(None)
        self._save_config_quietly()

    def _apply_update_result(self, result: UpdateCheckResult, *, is_manual: bool) -> None:
        if result.checked_at > 0:
            self.config.last_update_check_ts = result.checked_at

        if result.status == UpdateStatus.ERROR:
            if result.checked_at > 0:
                self._save_config_quietly()
            return

        if not result.from_cache:
            self.config.update_check_etag = result.etag
            if result.release is not None:
                self.config.cached_latest_release = result.release.to_dict()
            elif not result.etag:
                self.config.cached_latest_release = None
        elif result.etag:
            self.config.update_check_etag = result.etag

        if result.status == UpdateStatus.UPDATE_AVAILABLE and result.release is not None:
            ignored = normalize_version(self.config.ignored_update_version)
            if not is_manual and ignored == result.release.version:
                self._set_available_update(None)
            else:
                self._set_available_update(result.release)
                if not is_manual and not self._is_busy():
                    self.statusBar().showMessage(
                        f"发现新版本 v{result.release.version}，点击右上角查看详情",
                        8000,
                    )
        else:
            self._set_available_update(None)

        self._save_config_quietly()

    @QtCore.Slot(object, bool)
    def _on_update_check_completed(self, result: UpdateCheckResult, is_manual: bool) -> None:
        self._apply_update_result(result, is_manual=is_manual)

    def open_update_dialog(self, release: ReleaseInfo | None = None) -> None:
        target = release or self._available_update
        if target is None:
            return
        dlg = UpdateDialog(target, current_version=APP_VERSION, parent=self)
        dlg.exec()
        if dlg.ignored_requested:
            self._on_update_version_ignored(target.version)

    def open_settings_dialog(self) -> None:
        backend = self._current_backend_status_text()
        dlg = SettingsDialog(self.config, active_backend=backend, parent=self)
        dlg.updateCheckFinished.connect(
            lambda res: self._apply_update_result(res, is_manual=True)
        )
        dlg.updateVersionIgnored.connect(self._on_update_version_ignored)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            old_gpu = self.config.ocr_settings.use_gpu
            old_gpu_device_id = self.config.ocr_settings.gpu_device_id
            old_variant = self.config.ocr_settings.model_variant
            old_threads = self.config.ocr_settings.cpu_threads
            old_theme = self.config.theme_mode
            self.config = dlg.result_config()
            self._sync_quick_ocr_controls()
            self._save_config_quietly()
            self._refresh_ffmpeg_badge()

            if self.config.theme_mode != old_theme:
                app = QtWidgets.QApplication.instance()
                if isinstance(app, QtWidgets.QApplication):
                    apply_theme(app, self.config.theme_mode)

            if (
                self.config.ocr_settings.use_gpu != old_gpu
                or self.config.ocr_settings.gpu_device_id != old_gpu_device_id
                or self.config.ocr_settings.model_variant != old_variant
                or self.config.ocr_settings.cpu_threads != old_threads
            ):
                self._drop_ocr_engine()
            self._refresh_backend_badge()

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if self._is_any_ocr_task_running():
            return
        local_paths = [
            Path(url.toLocalFile())
            for url in event.mimeData().urls()
            if url.isLocalFile()
        ]
        video_files = [p for p in local_paths if p.suffix.lower() in VIDEO_EXTENSIONS]
        srt_files = [p for p in local_paths if p.suffix.lower() == ".srt"]
        if not video_files and not srt_files:
            return
        if len(video_files) == 1:
            if self.load_video_file(video_files[0]) and srt_files:
                self.import_srt_file(srt_files[0])
        elif len(video_files) > 1:
            self.batch_panel.add_videos(video_files)
            self.right_tabs.setCurrentIndex(1)
            self.load_video_file(video_files[0])
        elif srt_files:
            self.import_srt_file(srt_files[0])
        event.acceptProposedAction()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if not self._closing:
            self._closing = True
            self.setEnabled(False)
            self._update_controller.cancel()
            self.player_widget.stop_playback()
            self.cancel_active_ocr()
        if self._is_any_ocr_task_running():
            event.ignore()
            QtCore.QTimer.singleShot(100, self.close)
            return
        self._save_config_quietly()
        super().closeEvent(event)
