"""Application settings modal dialog."""

from __future__ import annotations

import html
import sys
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime

from PySide6 import QtCore, QtGui, QtWidgets

from ..config import AppConfig
from ..constants import (
    APP_VERSION,
    DEFAULT_OCR_MODEL_VARIANT,
    GITHUB_RELEASES_URL,
    MODEL_VARIANT_LABELS,
    STAGE1_SAMPLE_FPS_LABELS,
    STAGE1_SAMPLE_FPS_OPTIONS,
)
from ..models import normalize_stage1_sample_fps
from ..core.ffmpeg import find_ffmpeg
from ..core.updater import (
    ReleaseInfo,
    UpdateCheckResult,
    UpdateStatus,
    is_newer_version,
    is_release_eligible,
    normalize_version,
)
from ..core.win_gpu import GPU_DEVICE_AUTO, enumerate_windows_gpus
from .update_dialog import UpdateCheckController, UpdateDialog


class SettingsDialog(QtWidgets.QDialog):
    """Configures FFmpeg path, GPU acceleration, OCR parameters, UI theme, and updates."""

    updateCheckFinished = QtCore.Signal(object)  # UpdateCheckResult
    updateVersionIgnored = QtCore.Signal(str)    # normalized version string

    def __init__(
        self,
        config: AppConfig,
        active_backend: str = "未初始化",
        parent: QtWidgets.QWidget | None = None,
        update_check_fn: Callable[..., UpdateCheckResult] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("设置")
        self.setMinimumWidth(520)
        self._config = deepcopy(config)
        self._active_backend = active_backend
        self._update_controller = UpdateCheckController(check_fn=update_check_fn, parent=self)
        self._update_controller.checkCompleted.connect(self._on_manual_update_completed)
        self._build_ui()
        self._load_values()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(12)

        # FFmpeg group
        ff_group = QtWidgets.QGroupBox("FFmpeg 配置（外置依赖，优先检测自定义路径与应用同目录）")
        ff_layout = QtWidgets.QVBoxLayout(ff_group)

        path_row = QtWidgets.QHBoxLayout()
        self.edit_ffmpeg = QtWidgets.QLineEdit()
        self.edit_ffmpeg.setPlaceholderText("留空则自动从应用同目录与系统 PATH 检测")
        self.btn_detect_ffmpeg = QtWidgets.QPushButton("自动检测")
        self.btn_browse_ffmpeg = QtWidgets.QPushButton("浏览...")
        path_row.addWidget(self.edit_ffmpeg, stretch=1)
        path_row.addWidget(self.btn_detect_ffmpeg)
        path_row.addWidget(self.btn_browse_ffmpeg)
        ff_layout.addLayout(path_row)

        self.lbl_ffmpeg_status = QtWidgets.QLabel()
        self.lbl_ffmpeg_status.setWordWrap(True)
        ff_layout.addWidget(self.lbl_ffmpeg_status)
        root.addWidget(ff_group)

        # OCR group
        ocr_group = QtWidgets.QGroupBox("字幕识别（内置离线 PP-OCRv6，支持中/英/日与双语）")
        form = QtWidgets.QFormLayout(ocr_group)
        form.setSpacing(8)

        self.combo_model = QtWidgets.QComboBox()
        for variant in ("medium", "small"):
            self.combo_model.addItem(MODEL_VARIANT_LABELS[variant], variant)
        form.addRow("OCR 模型规格：", self.combo_model)

        gpu_desc = (
            "启用 Apple GPU 加速 (CoreML MLProgram 双 Worker 并发)，不可用时自动回退 CPU"
            if sys.platform == "darwin"
            else (
                "启用 GPU 加速（DirectML + FFmpeg 硬件解码，支持核显/独显），不可用时自动回退 CPU"
                if sys.platform == "win32"
                else "启用 GPU 加速，不可用时自动回退 CPU"
            )
        )
        self.chk_gpu = QtWidgets.QCheckBox(gpu_desc)
        self.lbl_backend = QtWidgets.QLabel(f"当前运行后端：{self._active_backend}")
        self.lbl_backend.setStyleSheet("color: #9CA3AF;")
        form.addRow(self.chk_gpu)

        self.combo_gpu_device: QtWidgets.QComboBox | None = None
        if sys.platform == "win32":
            self.combo_gpu_device = QtWidgets.QComboBox()
            adapters = enumerate_windows_gpus(include_software=False)
            if adapters:
                self.combo_gpu_device.addItem("自动选择（优先独立显卡，支持集成显卡）", GPU_DEVICE_AUTO)
                for adapter in adapters:
                    self.combo_gpu_device.addItem(adapter.display_label(), adapter.device_id)
            else:
                self.combo_gpu_device.addItem("自动选择（未检测到硬件 GPU，将回退 CPU）", GPU_DEVICE_AUTO)
            self.combo_gpu_device.setToolTip(
                "同时应用于 RapidOCR DirectML 推理与 FFmpeg D3D11VA 硬件解码。"
                "双显卡机型默认优先使用独立显卡，无独显时自动使用集成显卡。"
            )
            self.chk_gpu.toggled.connect(self.combo_gpu_device.setEnabled)
            form.addRow("GPU 加速设备：", self.combo_gpu_device)

        form.addRow(self.lbl_backend)

        self.spin_threads = QtWidgets.QSpinBox()
        self.spin_threads.setRange(0, 16)
        self.spin_threads.setSpecialValueText("自动")
        self.spin_threads.setSuffix(" 线程")
        self.spin_threads.setToolTip(
            "仅在关闭 GPU 加速或 GPU 不可用回退至 CPU 推理时生效（0=自动限制为半核上限 4 线程）"
        )
        self.chk_gpu.toggled.connect(lambda checked: self.spin_threads.setEnabled(not checked))
        form.addRow("CPU 回退线程数限制：", self.spin_threads)

        self.combo_fps = QtWidgets.QComboBox()
        for fps_opt in STAGE1_SAMPLE_FPS_OPTIONS:
            self.combo_fps.addItem(STAGE1_SAMPLE_FPS_LABELS[fps_opt], fps_opt)
        self.combo_fps.setToolTip(
            "阶段 1 在字幕框内扫描文字。默认 5 fps，每 200 毫秒采样一次，"
            "遇到短暂变化或疑难片段时可补到 10 fps。"
            "选择 10 fps 后，每 100 毫秒采样一次，源帧率足够时可补到 20 fps。"
        )
        form.addRow("字幕扫描帧率：", self.combo_fps)

        self.chk_refine = QtWidgets.QCheckBox("启用字幕时间轴精修")
        self.chk_refine.setToolTip(
            "阶段 2 在字幕出现、换句和消失时提高采样频率，最高 25 fps。"
            "阶段 3 结合识别文字复核分句与起止时间。"
        )
        form.addRow(self.chk_refine)

        self.chk_filter_bg = QtWidgets.QCheckBox(
            "启用背景文字过滤（移动文字、常驻水印和片头片尾名单）"
        )
        self.chk_filter_bg.setToolTip(
            "根据文字轨迹、对齐方式、字高和对比度判断是否属于台词。"
            "如需保留画面中的其他文字，可关闭此项。"
        )
        form.addRow(self.chk_filter_bg)

        self.spin_conf = QtWidgets.QSpinBox()
        self.spin_conf.setRange(0, 100)
        self.spin_conf.setSingleStep(1)
        self.spin_conf.setSuffix("%")
        self.spin_conf.setToolTip(
            "根据多帧识别结果确定台词，低于该阈值的条目默认不导出。"
        )
        form.addRow("字幕置信度阈值：", self.spin_conf)

        self.spin_min_dur = QtWidgets.QDoubleSpinBox()
        self.spin_min_dur.setRange(0.10, 2.00)
        self.spin_min_dur.setSingleStep(0.05)
        self.spin_min_dur.setDecimals(2)
        self.spin_min_dur.setSuffix(" 秒")
        form.addRow("最短字幕时长：", self.spin_min_dur)

        root.addWidget(ocr_group)

        # Appearance group
        ui_group = QtWidgets.QGroupBox("外观与主题")
        ui_form = QtWidgets.QFormLayout(ui_group)
        self.combo_theme = QtWidgets.QComboBox()
        self.combo_theme.addItem("深色模式（视频剪辑风格）", "dark")
        self.combo_theme.addItem("浅色模式", "light")
        self.combo_theme.addItem("跟随系统", "system")
        ui_form.addRow("界面主题：", self.combo_theme)
        root.addWidget(ui_group)

        # Software update group
        update_group = QtWidgets.QGroupBox("软件更新")
        update_layout = QtWidgets.QVBoxLayout(update_group)
        update_layout.setSpacing(8)

        update_top = QtWidgets.QHBoxLayout()
        self.lbl_current_version = QtWidgets.QLabel(f"当前版本：v{APP_VERSION}")
        self.btn_check_update = QtWidgets.QPushButton("立即检查更新")
        self.btn_check_update.clicked.connect(self._on_check_update_clicked)
        update_top.addWidget(self.lbl_current_version)
        update_top.addStretch(1)
        update_top.addWidget(self.btn_check_update)
        update_layout.addLayout(update_top)

        self.chk_auto_update = QtWidgets.QCheckBox("启动时在后台自动检查更新（GitHub Releases）")
        update_layout.addWidget(self.chk_auto_update)

        self.lbl_update_status = QtWidgets.QLabel()
        self.lbl_update_status.setWordWrap(True)
        self.lbl_update_status.setOpenExternalLinks(True)
        update_layout.addWidget(self.lbl_update_status)

        root.addWidget(update_group)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("保存")
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.btn_detect_ffmpeg.clicked.connect(self._on_auto_detect)
        self.btn_browse_ffmpeg.clicked.connect(self._on_browse_ffmpeg)
        self.edit_ffmpeg.textChanged.connect(self._refresh_ffmpeg_status)

    def _load_values(self) -> None:
        self.edit_ffmpeg.setText(self._config.custom_ffmpeg_path)
        s = self._config.ocr_settings
        model_idx = self.combo_model.findData(s.model_variant)
        if model_idx >= 0:
            self.combo_model.setCurrentIndex(model_idx)
        self.chk_gpu.setChecked(s.use_gpu)
        if self.combo_gpu_device is not None:
            gpu_idx = self.combo_gpu_device.findData(int(s.gpu_device_id))
            self.combo_gpu_device.setCurrentIndex(gpu_idx if gpu_idx >= 0 else 0)
            self.combo_gpu_device.setEnabled(s.use_gpu)
        self.spin_threads.setValue(s.cpu_threads)
        self.spin_threads.setEnabled(not s.use_gpu)
        fps_idx = self.combo_fps.findData(normalize_stage1_sample_fps(s.sample_fps))
        self.combo_fps.setCurrentIndex(fps_idx if fps_idx >= 0 else 0)
        self.chk_refine.setChecked(s.enable_boundary_refine)
        self.chk_filter_bg.setChecked(s.filter_background_text)
        self.spin_conf.setValue(max(0, min(100, int(round(s.min_confidence * 100)))))
        self.spin_min_dur.setValue(s.min_duration_sec)
        idx = self.combo_theme.findData(self._config.theme_mode)
        if idx >= 0:
            self.combo_theme.setCurrentIndex(idx)
        self.chk_auto_update.setChecked(bool(self._config.auto_check_updates))
        self._refresh_initial_update_status()
        self._refresh_ffmpeg_status()

    def _refresh_initial_update_status(self) -> None:
        ts = float(self._config.last_update_check_ts or 0.0)
        if ts <= 0:
            self.lbl_update_status.setStyleSheet("color: #9CA3AF;")
            self.lbl_update_status.setText("尚未检查更新")
            return

        try:
            ts_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
        except (OSError, OverflowError, ValueError):
            ts_str = ""

        prefix = f"最近检查：{ts_str}" if ts_str else "已检查更新"
        cached = ReleaseInfo.from_dict(self._config.cached_latest_release)
        if (
            cached is not None
            and is_release_eligible(cached, APP_VERSION)
            and is_newer_version(cached.version, APP_VERSION)
        ):
            ignored = normalize_version(self._config.ignored_update_version)
            if ignored == cached.version:
                self.lbl_update_status.setStyleSheet("color: #9CA3AF;")
                self.lbl_update_status.setText(f"{prefix}（已忽略 v{cached.version}）")
            else:
                self.lbl_update_status.setStyleSheet("color: #10B981;")
                self.lbl_update_status.setText(f"{prefix} · 发现新版本 v{cached.version}")
        else:
            self.lbl_update_status.setStyleSheet("color: #9CA3AF;")
            self.lbl_update_status.setText(prefix)

    def _on_check_update_clicked(self) -> None:
        if self._update_controller.is_checking():
            return
        self.btn_check_update.setEnabled(False)
        self.btn_check_update.setText("正在检查...")
        self.lbl_update_status.setStyleSheet("color: #9CA3AF;")
        self.lbl_update_status.setText("正在连接 GitHub Releases 检查最新版本...")
        self._update_controller.start_check(current_version=APP_VERSION, manual=True)

    @QtCore.Slot(object, bool)
    def _on_manual_update_completed(self, result: UpdateCheckResult, is_manual: bool) -> None:
        del is_manual
        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText("立即检查更新")

        if result.checked_at > 0:
            self._config.last_update_check_ts = result.checked_at
        if result.status != UpdateStatus.ERROR:
            if not result.from_cache:
                self._config.update_check_etag = result.etag
                if result.release is not None:
                    self._config.cached_latest_release = result.release.to_dict()
                elif not result.etag:
                    self._config.cached_latest_release = None
            elif result.etag:
                self._config.update_check_etag = result.etag

        self.updateCheckFinished.emit(result)

        if result.status == UpdateStatus.UPDATE_AVAILABLE and result.release is not None:
            self.lbl_update_status.setStyleSheet("color: #10B981;")
            self.lbl_update_status.setText(f"发现新版本 v{result.release.version}")
            dlg = UpdateDialog(result.release, current_version=APP_VERSION, parent=self)
            dlg.exec()
            if dlg.ignored_requested:
                self._config.ignored_update_version = result.release.version
                self.lbl_update_status.setStyleSheet("color: #9CA3AF;")
                self.lbl_update_status.setText(f"已忽略版本 v{result.release.version}")
                self.updateVersionIgnored.emit(result.release.version)
        elif result.status == UpdateStatus.UP_TO_DATE:
            self.lbl_update_status.setStyleSheet("color: #10B981;")
            self.lbl_update_status.setText(f"当前已是最新版本（v{APP_VERSION}）")
        else:
            err = html.escape(result.error_message or "检查更新失败")
            self.lbl_update_status.setStyleSheet("color: #EF4444;")
            self.lbl_update_status.setText(
                f'{err} · <a href="{GITHUB_RELEASES_URL}">前往 Releases 页面查看</a>'
            )

    def _refresh_ffmpeg_status(self) -> None:
        found = find_ffmpeg(self.edit_ffmpeg.text().strip())
        if found is not None:
            self.lbl_ffmpeg_status.setText(f"状态：已就绪 -> {found}")
            self.lbl_ffmpeg_status.setStyleSheet("color: #10B981;")
        else:
            if sys.platform == "win32":
                missing_msg = (
                    "状态：未找到 FFmpeg。可运行 winget install Gyan.FFmpeg 安装、"
                    "将 ffmpeg.exe 放到程序同目录，或手动选择可执行文件。"
                )
            else:
                missing_msg = (
                    "状态：未找到 FFmpeg。请安装 FFmpeg（如 brew install ffmpeg）、"
                    "放入应用同目录，或手动选择可执行文件。"
                )
            self.lbl_ffmpeg_status.setText(missing_msg)
            self.lbl_ffmpeg_status.setStyleSheet("color: #EF4444;")

    def _on_auto_detect(self) -> None:
        self.edit_ffmpeg.clear()
        found = find_ffmpeg(None)
        if found is not None:
            self.edit_ffmpeg.setText(str(found))
        self._refresh_ffmpeg_status()

    def _on_browse_ffmpeg(self) -> None:
        file_filter = "FFmpeg (ffmpeg.exe);;可执行文件 (*)" if sys.platform == "win32" else "所有文件 (*)"
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择 FFmpeg 可执行文件", "", file_filter
        )
        if selected:
            self.edit_ffmpeg.setText(selected)

    def result_config(self) -> AppConfig:
        cfg = deepcopy(self._config)
        cfg.custom_ffmpeg_path = self.edit_ffmpeg.text().strip()
        cfg.theme_mode = str(self.combo_theme.currentData() or "dark")
        cfg.auto_check_updates = self.chk_auto_update.isChecked()
        cfg.ocr_settings.model_variant = str(
            self.combo_model.currentData() or DEFAULT_OCR_MODEL_VARIANT
        )
        cfg.ocr_settings.use_gpu = self.chk_gpu.isChecked()
        if self.combo_gpu_device is not None:
            raw_gpu = self.combo_gpu_device.currentData()
            cfg.ocr_settings.gpu_device_id = int(raw_gpu) if raw_gpu is not None else GPU_DEVICE_AUTO
        cfg.ocr_settings.cpu_threads = int(self.spin_threads.value())
        cfg.ocr_settings.sample_fps = normalize_stage1_sample_fps(self.combo_fps.currentData())
        cfg.ocr_settings.enable_boundary_refine = self.chk_refine.isChecked()
        cfg.ocr_settings.filter_background_text = self.chk_filter_bg.isChecked()
        cfg.ocr_settings.min_confidence = round(int(self.spin_conf.value()) / 100.0, 2)
        cfg.ocr_settings.min_duration_sec = float(self.spin_min_dur.value())
        return cfg

    def done(self, result: int) -> None:
        self._update_controller.cancel()
        super().done(result)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._update_controller.cancel()
        super().closeEvent(event)
