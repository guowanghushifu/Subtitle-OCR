"""Application settings modal dialog."""

from __future__ import annotations

import sys
from copy import deepcopy

from PySide6 import QtWidgets

from ..config import AppConfig
from ..constants import (
    DEFAULT_OCR_MODEL_VARIANT,
    MODEL_VARIANT_LABELS,
)
from ..core.ffmpeg import find_ffmpeg


class SettingsDialog(QtWidgets.QDialog):
    """Configures FFmpeg path, GPU acceleration, OCR parameters, and UI theme."""

    def __init__(
        self,
        config: AppConfig,
        active_backend: str = "未初始化",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("设置")
        self.setMinimumWidth(520)
        self._config = deepcopy(config)
        self._active_backend = active_backend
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
        ocr_group = QtWidgets.QGroupBox("OCR 引擎与识别管线（内置离线 PP-OCRv6）")
        form = QtWidgets.QFormLayout(ocr_group)
        form.setSpacing(8)

        self.combo_model = QtWidgets.QComboBox()
        for variant in ("medium", "small"):
            self.combo_model.addItem(MODEL_VARIANT_LABELS[variant], variant)
        form.addRow("OCR 模型规格：", self.combo_model)

        gpu_desc = (
            "启用 Apple GPU 加速 (CoreML MLProgram 静态分桶)，不可用时自动回退 CPU"
            if sys.platform == "darwin"
            else (
                "启用 GPU 加速 (DirectML)，不可用时自动回退 CPU"
                if sys.platform == "win32"
                else "启用 GPU 加速，不可用时自动回退 CPU"
            )
        )
        self.chk_gpu = QtWidgets.QCheckBox(gpu_desc)
        self.lbl_backend = QtWidgets.QLabel(f"当前运行后端：{self._active_backend}")
        self.lbl_backend.setStyleSheet("color: #9CA3AF;")
        form.addRow(self.chk_gpu)
        form.addRow(self.lbl_backend)

        self.spin_threads = QtWidgets.QSpinBox()
        self.spin_threads.setRange(0, 16)
        self.spin_threads.setSpecialValueText("自动")
        self.spin_threads.setSuffix(" 线程")
        self.spin_threads.setToolTip(
            "限制 CPU 推理线程数（0=自动限制为半核上限4线程），避免占满全部 CPU 核心；"
            "启用 Apple GPU 加速时仅用于少量后处理或回退路径"
        )
        form.addRow("CPU 线程数限制：", self.spin_threads)

        self.spin_fps = QtWidgets.QDoubleSpinBox()
        self.spin_fps.setRange(0.5, 15.0)
        self.spin_fps.setSingleStep(0.5)
        self.spin_fps.setDecimals(1)
        self.spin_fps.setSuffix(" fps")
        self.spin_fps.setToolTip(
            "默认 5.0 fps（每 200ms 采样 1 帧），兼顾短字幕防漏字与 GPU 批量吞吐"
        )
        form.addRow("字幕识别采样帧率：", self.spin_fps)

        self.chk_refine = QtWidgets.QCheckBox("启用时间轴精准校准（阶段2/2，回查原帧率至 ~50ms 精度）")
        form.addRow(self.chk_refine)

        self.chk_filter_bg = QtWidgets.QCheckBox(
            "智能过滤背景非台词文字（自动按字幕位置、字高与画面特征剔除场景杂字）"
        )
        self.chk_filter_bg.setToolTip(
            "按每条字幕带独立学习垂直位置、字高、居中/左/右对齐、清晰度与前景颜色（支持白字中文+黄字英文等双色双语），"
            "自动剔除招牌、水印与物品标签等背景杂字，并适度放宽匹配字幕带的短台词置信度门槛"
        )
        form.addRow(self.chk_filter_bg)

        self.spin_conf = QtWidgets.QDoubleSpinBox()
        self.spin_conf.setRange(0.00, 1.00)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setDecimals(2)
        self.spin_conf.setToolTip("识别置信度低于该阈值的结果将被直接丢弃，不进入字幕列表和导出文件")
        form.addRow("置信度阈值（低于丢弃）：", self.spin_conf)

        self.spin_sim = QtWidgets.QDoubleSpinBox()
        self.spin_sim.setRange(0.50, 0.98)
        self.spin_sim.setSingleStep(0.02)
        self.spin_sim.setDecimals(2)
        form.addRow("文本合并相似度：", self.spin_sim)

        self.spin_min_dur = QtWidgets.QDoubleSpinBox()
        self.spin_min_dur.setRange(0.10, 2.00)
        self.spin_min_dur.setSingleStep(0.05)
        self.spin_min_dur.setDecimals(2)
        self.spin_min_dur.setSuffix(" 秒")
        form.addRow("最短字幕时长过滤：", self.spin_min_dur)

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
        self.spin_threads.setValue(s.cpu_threads)
        self.spin_fps.setValue(s.sample_fps)
        self.chk_refine.setChecked(s.enable_boundary_refine)
        self.chk_filter_bg.setChecked(s.filter_background_text)
        self.spin_conf.setValue(s.min_confidence)
        self.spin_sim.setValue(s.similarity_threshold)
        self.spin_min_dur.setValue(s.min_duration_sec)
        idx = self.combo_theme.findData(self._config.theme_mode)
        if idx >= 0:
            self.combo_theme.setCurrentIndex(idx)
        self._refresh_ffmpeg_status()

    def _refresh_ffmpeg_status(self) -> None:
        found = find_ffmpeg(self.edit_ffmpeg.text().strip())
        if found is not None:
            self.lbl_ffmpeg_status.setText(f"状态：已就绪 -> {found}")
            self.lbl_ffmpeg_status.setStyleSheet("color: #10B981;")
        else:
            self.lbl_ffmpeg_status.setText(
                "状态：未找到 FFmpeg。请安装 FFmpeg（如 brew install ffmpeg）、放入应用同目录，或手动选择可执行文件。"
            )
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
        cfg.ocr_settings.model_variant = str(
            self.combo_model.currentData() or DEFAULT_OCR_MODEL_VARIANT
        )
        cfg.ocr_settings.use_gpu = self.chk_gpu.isChecked()
        cfg.ocr_settings.cpu_threads = int(self.spin_threads.value())
        cfg.ocr_settings.sample_fps = float(self.spin_fps.value())
        cfg.ocr_settings.enable_boundary_refine = self.chk_refine.isChecked()
        cfg.ocr_settings.filter_background_text = self.chk_filter_bg.isChecked()
        cfg.ocr_settings.min_confidence = float(self.spin_conf.value())
        cfg.ocr_settings.similarity_threshold = float(self.spin_sim.value())
        cfg.ocr_settings.min_duration_sec = float(self.spin_min_dur.value())
        return cfg
