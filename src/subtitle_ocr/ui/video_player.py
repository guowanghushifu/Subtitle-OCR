"""Full audio/video preview player with interactive QGraphicsVideoItem ROI overlays."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtMultimedia, QtMultimediaWidgets, QtWidgets

from ..constants import DEFAULT_TOP_NOTE_ROI
from ..core.ffmpeg import build_hdr_to_sdr_lut, extract_single_frame
from ..core.power_sleep import DisplaySleepInhibitor
from ..core.srt import format_srt_timestamp
from ..models import (
    NormalizedRect,
    RoiRole,
    SubtitleEntry,
    VideoMeta,
    default_main_roi,
    default_rois,
    is_default_rois,
)
from .hdr_tonemap import (
    convert_hdr_video_frame_to_rgb,
    is_hdr_video_frame,
    presentation_size_for_frame,
    rgb_to_qimage,
)
from .roi_overlay import RoiOverlayItem
from .subtitle_overlay import (
    DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE,
    SUBTITLE_OVERLAY_FONT_SIZES,
    SubtitleOverlayItem,
)


def _format_tc_dot(seconds: float) -> str:
    return format_srt_timestamp(seconds).replace(",", ".")


def _qimage_to_bgr(image: QtGui.QImage) -> np.ndarray | None:
    if image.isNull():
        return None
    converted = image.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    width = converted.width()
    height = converted.height()
    if width <= 0 or height <= 0:
        return None
    ptr = converted.bits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((height, converted.bytesPerLine() // 4, 4))
    rgba = arr[:, :width, :]
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


class _SdrFrameItem(QtWidgets.QGraphicsItem):
    """Graphics item rendering tone-mapped SDR QImage frames inside VideoCanvasView."""

    def __init__(self, parent: QtWidgets.QGraphicsItem | None = None) -> None:
        super().__init__(parent)
        self._size = QtCore.QSizeF(1280.0, 720.0)
        self._image = QtGui.QImage()
        self.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)

    def set_size(self, size: QtCore.QSizeF) -> None:
        self.prepareGeometryChange()
        self._size = QtCore.QSizeF(size)
        self.update()

    def set_image(self, image: QtGui.QImage) -> None:
        self._image = image
        self.update()

    def clear(self) -> None:
        self._image = QtGui.QImage()
        self.update()

    def boundingRect(self) -> QtCore.QRectF:
        return QtCore.QRectF(0.0, 0.0, self._size.width(), self._size.height())

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionGraphicsItem,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        del option, widget
        if self._image.isNull():
            return
        rect = self.boundingRect()
        img_size = QtCore.QSizeF(self._image.size())
        if img_size.isEmpty() or rect.isEmpty():
            return
        scaled = img_size.scaled(rect.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        target = QtCore.QRectF(0.0, 0.0, scaled.width(), scaled.height())
        target.moveCenter(rect.center())
        painter.drawImage(target, self._image)


class VideoCanvasView(QtWidgets.QGraphicsView):
    """Graphics view rendering QGraphicsVideoItem and mouse-drawable ROI overlays."""

    roisChanged = QtCore.Signal(object)          # dict[RoiRole, NormalizedRect]
    selectedRoleChanged = QtCore.Signal(object)
    drawModeFinished = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setRenderHints(
            QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)

        self._video_size = QtCore.QSizeF(1280.0, 720.0)
        self._scene.setSceneRect(QtCore.QRectF(0.0, 0.0, 1280.0, 720.0))

        self.video_item = QtMultimediaWidgets.QGraphicsVideoItem()
        self.video_item.setSize(self._video_size)
        self.video_item.setZValue(0.0)
        self._scene.addItem(self.video_item)

        self._sdr_frame_item = _SdrFrameItem()
        self._sdr_frame_item.set_size(self._video_size)
        self._sdr_frame_item.setZValue(0.0)
        self._sdr_frame_item.setVisible(False)
        self._scene.addItem(self._sdr_frame_item)

        self._placeholder = QtWidgets.QGraphicsSimpleTextItem("拖入视频文件或点击「打开视频」开始")
        font = QtGui.QFont()
        font.setPointSize(16)
        self._placeholder.setFont(font)
        self._placeholder.setBrush(QtGui.QColor("#6B7280"))
        self._placeholder.setZValue(1.0)
        self._scene.addItem(self._placeholder)
        self._center_placeholder()

        self._roi_items: dict[RoiRole, RoiOverlayItem] = {}
        self._subtitle_items: dict[RoiRole, SubtitleOverlayItem] = {}
        for role in (RoiRole.MAIN, RoiRole.TOP_NOTE):
            ov = SubtitleOverlayItem(
                role=role,
                scene_size=self._video_size,
                anchor_rect=self._anchor_rect_for_role(role),
            )
            self._scene.addItem(ov)
            self._subtitle_items[role] = ov
        self._active_role: RoiRole = RoiRole.MAIN
        self._draw_armed: bool = False
        self._drawing = False
        self._draw_origin = QtCore.QPointF()
        self._preview_rect_item: QtWidgets.QGraphicsRectItem | None = None

        self.set_rois({RoiRole.MAIN: default_main_roi()}, emit_signal=False)

    def _center_placeholder(self) -> None:
        br = self._placeholder.boundingRect()
        self._placeholder.setPos(
            (self._video_size.width() - br.width()) * 0.5,
            (self._video_size.height() - br.height()) * 0.5,
        )

    def set_placeholder_visible(self, visible: bool) -> None:
        self._placeholder.setVisible(visible)

    def set_sdr_preview_image(self, image: QtGui.QImage) -> None:
        self._sdr_frame_item.set_image(image)
        if not self._sdr_frame_item.isVisible():
            self._sdr_frame_item.setVisible(True)
        if self.video_item.isVisible():
            self.video_item.setVisible(False)

    def clear_sdr_preview_image(self) -> None:
        self._sdr_frame_item.clear()
        if self._sdr_frame_item.isVisible():
            self._sdr_frame_item.setVisible(False)
        if not self.video_item.isVisible():
            self.video_item.setVisible(True)

    def is_sdr_preview_active(self) -> bool:
        return self._sdr_frame_item.isVisible()

    def set_video_dimensions(self, width: int, height: int) -> None:
        w = float(max(16, width))
        h = float(max(16, height))
        self._video_size = QtCore.QSizeF(w, h)
        self._scene.setSceneRect(QtCore.QRectF(0.0, 0.0, w, h))
        self.video_item.setSize(self._video_size)
        self._sdr_frame_item.set_size(self._video_size)
        for item in self._roi_items.values():
            item.set_scene_size(self._video_size)
        self._sync_subtitle_anchors()
        self._center_placeholder()
        self._fit_scene()

    def _anchor_rect_for_role(self, role: RoiRole) -> QtCore.QRectF:
        if role in self._roi_items:
            return self._roi_items[role].scene_rect()
        norm = (
            default_main_roi()
            if role == RoiRole.MAIN
            else NormalizedRect(*DEFAULT_TOP_NOTE_ROI)
        )
        sw = max(1.0, self._video_size.width())
        sh = max(1.0, self._video_size.height())
        return QtCore.QRectF(norm.x * sw, norm.y * sh, norm.w * sw, norm.h * sh)

    def _sync_subtitle_anchors(self) -> None:
        for role, item in self._subtitle_items.items():
            item.set_anchor_rect(self._anchor_rect_for_role(role), self._video_size)

    def subtitle_overlay_item(self, role: RoiRole) -> SubtitleOverlayItem:
        return self._subtitle_items[role]

    def set_subtitle_texts(self, texts: dict[RoiRole, str]) -> None:
        for role, item in self._subtitle_items.items():
            item.set_text(texts.get(role, ""))

    def subtitle_texts(self) -> dict[RoiRole, str]:
        return {role: item.text() for role, item in self._subtitle_items.items()}

    def set_subtitle_font_size(self, size_px: int) -> None:
        for item in self._subtitle_items.values():
            item.set_font_size(size_px)

    def subtitle_font_size(self) -> int:
        return self._subtitle_items[RoiRole.MAIN].font_size()

    def set_draw_armed(self, armed: bool, role: RoiRole | None = None) -> None:
        if role is not None:
            self.set_active_role(role)
        self._draw_armed = armed
        self.viewport().setCursor(
            QtCore.Qt.CursorShape.CrossCursor if armed else QtCore.Qt.CursorShape.ArrowCursor
        )

    def set_active_role(self, role: RoiRole) -> None:
        self._active_role = role
        for r, item in self._roi_items.items():
            item.set_active(r == role)
        self.selectedRoleChanged.emit(role)

    def active_role(self) -> RoiRole:
        return self._active_role

    def rois(self) -> dict[RoiRole, NormalizedRect]:
        return {role: item.normalized_rect() for role, item in self._roi_items.items()}

    def roi_item(self, role: RoiRole) -> RoiOverlayItem | None:
        return self._roi_items.get(role)

    def set_rois(
        self,
        rois: dict[RoiRole, NormalizedRect],
        emit_signal: bool = True,
    ) -> None:
        # Remove roles not present in new mapping
        for existing_role in list(self._roi_items.keys()):
            if existing_role not in rois:
                item = self._roi_items.pop(existing_role)
                self._scene.removeItem(item)

        for role, rect in rois.items():
            if role in self._roi_items:
                self._roi_items[role].set_normalized_rect(rect, emit_signal=False)
            else:
                item = RoiOverlayItem(role, self._video_size, rect)
                item.geometryChanged.connect(self._on_item_geometry_changed)
                item.activated.connect(self._on_item_activated)
                self._scene.addItem(item)
                self._roi_items[role] = item

        if self._active_role not in self._roi_items and RoiRole.MAIN in self._roi_items:
            self._active_role = RoiRole.MAIN
        for r, item in self._roi_items.items():
            item.set_active(r == self._active_role)

        self._sync_subtitle_anchors()
        if emit_signal:
            self.roisChanged.emit(self.rois())

    def remove_top_note(self) -> None:
        if RoiRole.TOP_NOTE in self._roi_items:
            item = self._roi_items.pop(RoiRole.TOP_NOTE)
            self._scene.removeItem(item)
            self.set_active_role(RoiRole.MAIN)
            self._sync_subtitle_anchors()
            self.roisChanged.emit(self.rois())

    def _on_item_geometry_changed(self, role: RoiRole, rect: NormalizedRect) -> None:
        del role, rect
        self._sync_subtitle_anchors()
        self.roisChanged.emit(self.rois())

    def _on_item_activated(self, role: RoiRole) -> None:
        self.set_active_role(role)

    def _fit_scene(self) -> None:
        rect = self._scene.sceneRect()
        if rect.width() > 0 and rect.height() > 0:
            self.fitInView(rect, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
            for item in self._subtitle_items.values():
                item.refresh_layout()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_scene()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._fit_scene()

    def _clamp_scene_pt(self, pt: QtCore.QPointF) -> QtCore.QPointF:
        return QtCore.QPointF(
            max(0.0, min(self._video_size.width(), pt.x())),
            max(0.0, min(self._video_size.height(), pt.y())),
        )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            scene_pt = self._clamp_scene_pt(self.mapToScene(event.position().toPoint()))
            # If draw is armed, start drawing directly even over existing boxes
            if self._draw_armed:
                self._start_draw(scene_pt)
                event.accept()
                return

            # Otherwise let existing ROI handle clicks inside/on handles
            item_at_pos = self.itemAt(event.position().toPoint())
            if isinstance(item_at_pos, RoiOverlayItem):
                super().mousePressEvent(event)
                return

            # Clicking empty video canvas draws the active role box
            self._start_draw(scene_pt)
            event.accept()
            return
        super().mousePressEvent(event)

    def _start_draw(self, scene_pt: QtCore.QPointF) -> None:
        self._drawing = True
        self._draw_origin = scene_pt
        color = QtGui.QColor(self._active_role.color_hex)
        pen = QtGui.QPen(color, 2.0, QtCore.Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        fill = QtGui.QColor(color)
        fill.setAlpha(45)
        self._preview_rect_item = self._scene.addRect(
            QtCore.QRectF(scene_pt, scene_pt), pen, fill
        )
        self._preview_rect_item.setZValue(20.0)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drawing and self._preview_rect_item is not None:
            cur = self._clamp_scene_pt(self.mapToScene(event.position().toPoint()))
            rect = QtCore.QRectF(self._draw_origin, cur).normalized()
            self._preview_rect_item.setRect(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drawing and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drawing = False
            cur = self._clamp_scene_pt(self.mapToScene(event.position().toPoint()))
            rect = QtCore.QRectF(self._draw_origin, cur).normalized()
            if self._preview_rect_item is not None:
                self._scene.removeItem(self._preview_rect_item)
                self._preview_rect_item = None

            if rect.width() >= 12.0 and rect.height() >= 12.0:
                norm = NormalizedRect.from_pixel_rect(
                    rect.x(),
                    rect.y(),
                    rect.width(),
                    rect.height(),
                    int(round(self._video_size.width())),
                    int(round(self._video_size.height())),
                )
                updated = self.rois()
                updated[self._active_role] = norm
                self.set_rois(updated, emit_signal=True)

            if self._draw_armed:
                self.set_draw_armed(False)
                self.drawModeFinished.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class VideoPlayerWidget(QtWidgets.QWidget):
    """Complete video preview widget with transport controls and ROI toolbar."""

    roisChanged = QtCore.Signal(object)
    testCurrentFrameRequested = QtCore.Signal()
    autoDetectMainRoiRequested = QtCore.Signal()
    activeSubtitlesChanged = QtCore.Signal(object, object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._video_meta: VideoMeta | None = None
        self._ffmpeg_path: Path | None = None
        self._playback_locked: bool = False
        self._roi_locked: bool = False
        self._slider_dragging = False
        self._syncing_spinboxes = False
        self._duration_ms = 0
        self._last_nonzero_volume: int = 80
        self._syncing_volume: bool = False
        self._subtitle_cues: dict[RoiRole, list[tuple[int, int, str, int]]] = {
            RoiRole.MAIN: [],
            RoiRole.TOP_NOTE: [],
        }
        self._has_completed_subtitles: bool = False
        self._overlay_loaded_for_ocr: bool = False
        self._overlay_enabled: bool = False
        self._active_subtitle_rows: tuple[int, ...] = ()
        self._suppress_position_scroll: bool = False
        self._last_pos_ms: int = 0
        self._subtitle_timer = QtCore.QTimer(self)
        self._subtitle_timer.setInterval(33)
        self._subtitle_timer.timeout.connect(self._on_subtitle_poll_tick)

        self.player = QtMultimedia.QMediaPlayer(self)
        self._media_devices = QtMultimedia.QMediaDevices(self)
        self._sleep_inhibitor = DisplaySleepInhibitor(reason="SubtitleOCR video playback")
        self.audio_output = QtMultimedia.QAudioOutput(self)
        self.audio_output.setVolume(0.8)
        self.player.setAudioOutput(self.audio_output)

        self.canvas = VideoCanvasView(self)
        self._video_sink = QtMultimedia.QVideoSink(self)
        self._last_hdr_frame: QtMultimedia.QVideoFrame | None = None
        self._last_hdr_size = QtCore.QSizeF()
        self.player.setVideoSink(self._video_sink)

        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # ROI toolbar
        roi_toolbar = QtWidgets.QWidget(self)
        roi_toolbar.setObjectName("roiToolbar")
        roi_bar = QtWidgets.QHBoxLayout(roi_toolbar)
        roi_bar.setContentsMargins(0, 0, 0, 0)
        roi_bar.setSpacing(5)

        self.btn_draw_main = QtWidgets.QPushButton("框选主字幕")
        self.btn_draw_main.setObjectName("mainRoiBtn")
        self.btn_draw_main.setCheckable(True)
        self.btn_draw_main.setChecked(True)
        self.btn_draw_main.setToolTip("选中主字幕框，或在画面上直接拖拽重画主字幕范围")

        self.btn_draw_top = QtWidgets.QPushButton("框选顶部注释")
        self.btn_draw_top.setObjectName("topRoiBtn")
        self.btn_draw_top.setCheckable(True)
        self.btn_draw_top.setToolTip("在画面顶部框选/调整可选的顶部注释区域")

        self.btn_clear_top = QtWidgets.QPushButton("清除注释框")
        self.btn_clear_top.setEnabled(False)

        self.btn_reset_roi = QtWidgets.QPushButton("重置默认")
        self.btn_reset_roi.setEnabled(False)
        self.btn_reset_roi.setToolTip("恢复默认主字幕框位置并清除顶部注释框")

        self.spin_x = QtWidgets.QSpinBox()
        self.spin_y = QtWidgets.QSpinBox()
        self.spin_w = QtWidgets.QSpinBox()
        self.spin_h = QtWidgets.QSpinBox()
        for sp in (self.spin_x, self.spin_y, self.spin_w, self.spin_h):
            sp.setRange(0, 9999)
            sp.setFixedWidth(60)

        self.btn_test_frame = QtWidgets.QPushButton("试识别当前帧")
        self.btn_test_frame.setEnabled(False)
        self.btn_test_frame.setToolTip("对当前帧框选区域立即运行一次 OCR 验证识别效果")

        roi_bar.addWidget(self.btn_draw_main)
        roi_bar.addWidget(self.btn_draw_top)
        roi_bar.addWidget(self.btn_clear_top)
        roi_bar.addWidget(self.btn_reset_roi)
        roi_bar.addSpacing(4)
        roi_bar.addWidget(QtWidgets.QLabel("X:"))
        roi_bar.addWidget(self.spin_x)
        roi_bar.addWidget(QtWidgets.QLabel("Y:"))
        roi_bar.addWidget(self.spin_y)
        roi_bar.addWidget(QtWidgets.QLabel("W:"))
        roi_bar.addWidget(self.spin_w)
        roi_bar.addWidget(QtWidgets.QLabel("H:"))
        roi_bar.addWidget(self.spin_h)
        roi_bar.addStretch(1)
        roi_bar.addWidget(self.btn_test_frame)
        root.addWidget(roi_toolbar)

        # Video canvas
        self.canvas.setMinimumHeight(320)
        root.addWidget(self.canvas, stretch=1)

        # Seek slider + timecode
        seek_row = QtWidgets.QHBoxLayout()
        self.seek_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.setEnabled(False)
        self.lbl_time = QtWidgets.QLabel("00:00:00.000 / 00:00:00.000")
        self.lbl_time.setObjectName("timecodeLabel")
        mono_font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        self.lbl_time.setFont(mono_font)
        self.lbl_time.setMinimumWidth(224)
        self.lbl_time.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        seek_row.addWidget(self.seek_slider, stretch=1)
        seek_row.addWidget(self.lbl_time)
        root.addLayout(seek_row)

        # Transport controls
        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.setSpacing(6)

        self.btn_play = QtWidgets.QPushButton("播放")
        self.btn_play.setFixedWidth(74)
        self.btn_play.setEnabled(False)

        self.btn_back_5s = QtWidgets.QPushButton("-5秒")
        self.btn_prev_frame = QtWidgets.QPushButton("-1帧")
        self.btn_next_frame = QtWidgets.QPushButton("+1帧")
        self.btn_fwd_5s = QtWidgets.QPushButton("+5秒")
        for b in (self.btn_back_5s, self.btn_prev_frame, self.btn_next_frame, self.btn_fwd_5s):
            b.setEnabled(False)

        self.btn_mute = QtWidgets.QPushButton("静音")
        self.btn_mute.setObjectName("muteBtn")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setFixedWidth(68)
        self.btn_auto_detect_roi = QtWidgets.QPushButton("自动检测主字幕")
        self.btn_auto_detect_roi.setObjectName("autoDetectRoiBtn")
        self.btn_auto_detect_roi.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
        self.btn_auto_detect_roi.setProperty("detecting", False)
        self.btn_auto_detect_roi.setEnabled(False)
        self.btn_auto_detect_roi.setToolTip(
            "在全片抽帧查找稳定出现的硬字幕，未检测到时保留原字幕框"
        )
        self.btn_subtitle_overlay = QtWidgets.QPushButton("字幕对照")
        self.btn_subtitle_overlay.setObjectName("subtitleOverlayBtn")
        self.btn_subtitle_overlay.setCheckable(True)
        self.btn_subtitle_overlay.setEnabled(False)
        self.btn_subtitle_overlay.setToolTip(
            "完成 OCR 或导入 SRT 后点击播放将自动在画面叠加字幕（主字幕在主框上方，注释在注释框下方），并同步滚动右侧字幕列表"
        )
        self.combo_subtitle_font_size = QtWidgets.QComboBox()
        self.combo_subtitle_font_size.setObjectName("subtitleFontSizeCombo")
        for sz in SUBTITLE_OVERLAY_FONT_SIZES:
            self.combo_subtitle_font_size.addItem(f"{sz}px", sz)
        default_idx = self.combo_subtitle_font_size.findData(DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE)
        if default_idx >= 0:
            self.combo_subtitle_font_size.setCurrentIndex(default_idx)
        self.combo_subtitle_font_size.setFixedWidth(72)
        self.combo_subtitle_font_size.setToolTip("调整画面对照字幕字体大小")
        self.combo_subtitle_font_size.setVisible(False)
        self.vol_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(80)
        self.vol_slider.setFixedWidth(90)

        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(self.btn_back_5s)
        ctrl_row.addWidget(self.btn_prev_frame)
        ctrl_row.addWidget(self.btn_next_frame)
        ctrl_row.addWidget(self.btn_fwd_5s)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.btn_auto_detect_roi)
        ctrl_row.addWidget(self.btn_subtitle_overlay)
        ctrl_row.addWidget(self.combo_subtitle_font_size)
        ctrl_row.addWidget(self.btn_mute)
        ctrl_row.addWidget(self.vol_slider)
        root.addLayout(ctrl_row)

        self._sync_roi_toolbar_state()

    def _connect_signals(self) -> None:
        self.btn_draw_main.clicked.connect(lambda: self._activate_draw_role(RoiRole.MAIN))
        self.btn_draw_top.clicked.connect(lambda: self._activate_draw_role(RoiRole.TOP_NOTE))
        self.btn_clear_top.clicked.connect(self.canvas.remove_top_note)
        self.btn_reset_roi.clicked.connect(lambda: self.reset_rois_to_default(emit_signal=True))
        self.btn_test_frame.clicked.connect(self.testCurrentFrameRequested)
        self.btn_auto_detect_roi.clicked.connect(self.autoDetectMainRoiRequested)

        for sp in (self.spin_x, self.spin_y, self.spin_w, self.spin_h):
            sp.valueChanged.connect(self._on_spinbox_changed)

        self.canvas.roisChanged.connect(self._on_canvas_rois_changed)
        self.canvas.selectedRoleChanged.connect(self._on_selected_role_changed)
        self.canvas.drawModeFinished.connect(self._on_draw_finished)
        self.canvas.video_item.nativeSizeChanged.connect(self._on_native_size_changed)
        self._video_sink.videoFrameChanged.connect(self._on_video_frame_changed)

        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_back_5s.clicked.connect(lambda: self.seek_relative_ms(-5000))
        self.btn_fwd_5s.clicked.connect(lambda: self.seek_relative_ms(5000))
        self.btn_prev_frame.clicked.connect(lambda: self.step_frames(-1))
        self.btn_next_frame.clicked.connect(lambda: self.step_frames(1))

        self.seek_slider.sliderPressed.connect(self._on_slider_pressed)
        self.seek_slider.sliderReleased.connect(self._on_slider_released)
        self.seek_slider.sliderMoved.connect(self._on_slider_moved)

        self.btn_subtitle_overlay.toggled.connect(self.set_subtitle_overlay_enabled)
        self.combo_subtitle_font_size.currentIndexChanged.connect(self._on_subtitle_font_size_changed)
        self.btn_mute.toggled.connect(self._on_mute_toggled)
        self.vol_slider.valueChanged.connect(self._on_volume_changed)
        self._media_devices.audioOutputsChanged.connect(self._sync_default_audio_output)

        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.playbackStateChanged.connect(self._on_playback_state_changed)

        inhibitor = self._sleep_inhibitor
        self.destroyed.connect(inhibitor.release)

    def set_ffmpeg_path(self, ffmpeg_path: Path | None) -> None:
        self._ffmpeg_path = ffmpeg_path

    def load_video(self, meta: VideoMeta, rois: dict[RoiRole, NormalizedRect] | None = None) -> None:
        self._video_meta = meta
        self.canvas.set_placeholder_visible(False)
        self.canvas.set_video_dimensions(meta.width, meta.height)

        if rois is not None:
            self.canvas.set_rois(rois, emit_signal=False)

        self.player.stop()
        self._subtitle_timer.stop()
        self._last_pos_ms = 0
        self._last_hdr_frame = None
        self._last_hdr_size = QtCore.QSizeF()
        self.canvas.clear_sdr_preview_image()
        self.clear_subtitles()
        self._sync_default_audio_output()
        self.player.setSource(QtCore.QUrl.fromLocalFile(str(meta.path)))
        self._duration_ms = int(round(meta.duration_sec * 1000))
        self.seek_slider.setRange(0, max(0, self._duration_ms))
        self.seek_slider.setValue(0)
        self._update_time_label(0, self._duration_ms)

        controls_enabled = not self._playback_locked
        for w in (
            self.btn_play,
            self.btn_back_5s,
            self.btn_prev_frame,
            self.btn_next_frame,
            self.btn_fwd_5s,
            self.seek_slider,
            self.btn_test_frame,
            self.btn_auto_detect_roi,
        ):
            w.setEnabled(controls_enabled)

        # Render initial frame promptly
        self.player.pause()
        self._sync_roi_toolbar_state()

    def current_video_meta(self) -> VideoMeta | None:
        return self._video_meta

    def current_position_sec(self) -> float:
        return max(0.0, self.player.position() / 1000.0)

    def set_auto_detect_running(self, running: bool, *, video_loaded: bool) -> None:
        self.btn_auto_detect_roi.setText("检测中..." if running else "自动检测主字幕")
        self.btn_auto_detect_roi.setProperty("detecting", bool(running))
        style = self.btn_auto_detect_roi.style()
        if style is not None:
            style.unpolish(self.btn_auto_detect_roi)
            style.polish(self.btn_auto_detect_roi)
        self.btn_auto_detect_roi.setEnabled(not running and video_loaded)

    def pause_playback(self) -> None:
        if self.player.playbackState() == QtMultimedia.QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        self._subtitle_timer.stop()
        self._sleep_inhibitor.release()

    def set_playback_controls_enabled(self, enabled: bool) -> None:
        self._playback_locked = not bool(enabled)
        if self._playback_locked:
            self.pause_playback()
        can_use = bool(enabled) and self._video_meta is not None
        for w in (
            self.btn_play,
            self.btn_back_5s,
            self.btn_prev_frame,
            self.btn_next_frame,
            self.btn_fwd_5s,
            self.seek_slider,
        ):
            w.setEnabled(can_use)

    def set_roi_editing_enabled(self, enabled: bool) -> None:
        self._roi_locked = not bool(enabled)
        if self._roi_locked:
            self.canvas.set_draw_armed(False)
        self.canvas.setInteractive(bool(enabled))
        self._sync_roi_toolbar_state()

    def rois(self) -> dict[RoiRole, NormalizedRect]:
        return self.canvas.rois()

    def set_rois(self, rois: dict[RoiRole, NormalizedRect], emit_signal: bool = True) -> None:
        self.canvas.set_rois(rois, emit_signal=emit_signal)
        if not emit_signal:
            self._sync_roi_toolbar_state()

    def reset_rois_to_default(self, emit_signal: bool = True) -> None:
        self.canvas.set_draw_armed(False)
        self.canvas.set_rois(default_rois(), emit_signal=emit_signal)
        if not emit_signal:
            self._sync_roi_toolbar_state()

    def seek_to_sec(self, seconds: float, pause: bool = True, sync_scroll: bool = True) -> None:
        if self._video_meta is None or self._playback_locked:
            return
        self._suppress_position_scroll = not sync_scroll
        ms = max(0, int(round(seconds * 1000)))
        if self._duration_ms > 0:
            ms = min(self._duration_ms, ms)
        if pause:
            self.player.pause()
        self.player.setPosition(ms)
        self._update_time_label(ms, self._duration_ms)
        self._last_pos_ms = ms
        if self._overlay_enabled:
            self._update_subtitle_overlay(ms, allow_scroll=sync_scroll)

    def seek_relative_ms(self, delta_ms: int) -> None:
        if self._video_meta is None or self._playback_locked:
            return
        self._suppress_position_scroll = False
        target = max(0, self.player.position() + delta_ms)
        if self._duration_ms > 0:
            target = min(self._duration_ms, target)
        self.player.setPosition(target)
        self._last_pos_ms = target
        if self._overlay_enabled:
            self._update_subtitle_overlay(target, allow_scroll=True)

    def step_frames(self, count: int) -> None:
        if self._video_meta is None or self._playback_locked:
            return
        self.player.pause()
        fps = self._video_meta.fps if self._video_meta.fps > 0 else 25.0
        step_ms = max(1, int(round(1000.0 / fps)))
        self.seek_relative_ms(count * step_ms)

    def toggle_play(self) -> None:
        if self._video_meta is None or self._playback_locked:
            return
        if self.player.playbackState() == QtMultimedia.QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self._suppress_position_scroll = False
            self._sync_default_audio_output()
            self._activate_subtitles_for_playback(force_scroll=True)
            self.player.play()

    @staticmethod
    def _index_subtitle_entries(
        entries: Sequence[SubtitleEntry],
    ) -> dict[RoiRole, list[tuple[int, int, str, int]]]:
        indexed: dict[RoiRole, list[tuple[int, int, str, int]]] = {
            RoiRole.MAIN: [],
            RoiRole.TOP_NOTE: [],
        }
        for row_index, entry in enumerate(entries):
            text = entry.text.strip()
            if not text:
                continue
            start_ms = max(0, int(round(entry.start_sec * 1000.0)))
            end_ms = max(0, int(round(entry.end_sec * 1000.0)))
            if end_ms <= start_ms:
                continue
            indexed.setdefault(entry.role, []).append((start_ms, end_ms, text, row_index))
        for cue_list in indexed.values():
            cue_list.sort(key=lambda item: (item[0], item[1], item[3]))
        return indexed

    def _active_subtitle_state(
        self, pos_ms: int
    ) -> tuple[dict[RoiRole, str], list[tuple[int, int, RoiRole]]]:
        active: dict[RoiRole, str] = {}
        hits: list[tuple[int, int, RoiRole]] = []
        for role, cue_list in self._subtitle_cues.items():
            lines: list[str] = []
            for start_ms, end_ms, text, row_index in cue_list:
                if start_ms > pos_ms:
                    break
                if start_ms <= pos_ms < end_ms:
                    lines.append(text)
                    hits.append((row_index, start_ms, role))
            if lines:
                active[role] = "\n".join(lines)
        return active, hits

    @staticmethod
    def _pick_scroll_row(hits: Sequence[tuple[int, int, RoiRole]]) -> int | None:
        if not hits:
            return None
        return max(
            hits,
            key=lambda item: (item[1], 1 if item[2] == RoiRole.MAIN else 0, -item[0]),
        )[0]

    def _clear_active_subtitle_rows(self) -> None:
        if self._active_subtitle_rows:
            self._active_subtitle_rows = ()
            self.activeSubtitlesChanged.emit((), None)

    def active_subtitle_rows(self) -> tuple[int, ...]:
        return self._active_subtitle_rows

    def _update_subtitle_overlay(
        self,
        pos_ms: int,
        *,
        allow_scroll: bool = True,
        force_scroll: bool = False,
        force_emit: bool = False,
    ) -> None:
        if not self._overlay_enabled:
            self.canvas.set_subtitle_texts({})
            self._clear_active_subtitle_rows()
            return
        texts, hits = self._active_subtitle_state(pos_ms)
        self.canvas.set_subtitle_texts(texts)

        prev_rows = self._active_subtitle_rows
        active_rows = tuple(sorted({row_idx for row_idx, _, _ in hits}))
        self._active_subtitle_rows = active_rows

        scroll_row: int | None = None
        if allow_scroll and hits:
            prev_set = set(prev_rows)
            newly_hit = [h for h in hits if h[0] not in prev_set]
            if newly_hit:
                scroll_row = self._pick_scroll_row(newly_hit)
            elif force_scroll:
                scroll_row = self._pick_scroll_row(hits)

        if active_rows != prev_rows or scroll_row is not None or force_emit:
            self.activeSubtitlesChanged.emit(active_rows, scroll_row)

    def set_completed_subtitles(self, entries: Sequence[SubtitleEntry]) -> None:
        self._subtitle_cues = self._index_subtitle_entries(entries)
        has_any = any(self._subtitle_cues.values())
        self._has_completed_subtitles = has_any
        self._overlay_loaded_for_ocr = False
        self._overlay_enabled = False
        self._suppress_position_scroll = False
        self._subtitle_timer.stop()

        prev = self.btn_subtitle_overlay.blockSignals(True)
        try:
            self.btn_subtitle_overlay.setEnabled(has_any)
            self.btn_subtitle_overlay.setChecked(False)
        finally:
            self.btn_subtitle_overlay.blockSignals(prev)
        self.combo_subtitle_font_size.setVisible(False)
        self.canvas.set_subtitle_texts({})
        self._clear_active_subtitle_rows()

    def update_subtitles(self, entries: Sequence[SubtitleEntry]) -> None:
        if not self._has_completed_subtitles:
            return
        indexed = self._index_subtitle_entries(entries)
        if not any(indexed.values()):
            self.clear_subtitles()
            return
        self._subtitle_cues = indexed
        if self._overlay_enabled:
            self._update_subtitle_overlay(self._last_pos_ms, allow_scroll=False, force_emit=True)

    def clear_subtitles(self) -> None:
        self._subtitle_cues = {RoiRole.MAIN: [], RoiRole.TOP_NOTE: []}
        self._has_completed_subtitles = False
        self._overlay_loaded_for_ocr = False
        self._overlay_enabled = False
        self._suppress_position_scroll = False
        self._subtitle_timer.stop()

        prev = self.btn_subtitle_overlay.blockSignals(True)
        try:
            self.btn_subtitle_overlay.setEnabled(False)
            self.btn_subtitle_overlay.setChecked(False)
        finally:
            self.btn_subtitle_overlay.blockSignals(prev)
        self.combo_subtitle_font_size.setVisible(False)
        self.canvas.set_subtitle_texts({})
        self._clear_active_subtitle_rows()

    def subtitle_font_size(self) -> int:
        return self.canvas.subtitle_font_size()

    def set_subtitle_font_size(self, size_px: int) -> None:
        idx = self.combo_subtitle_font_size.findData(int(size_px))
        if idx >= 0:
            prev = self.combo_subtitle_font_size.blockSignals(True)
            try:
                self.combo_subtitle_font_size.setCurrentIndex(idx)
            finally:
                self.combo_subtitle_font_size.blockSignals(prev)
        self.canvas.set_subtitle_font_size(int(size_px))

    def _on_subtitle_font_size_changed(self) -> None:
        size_px = int(
            self.combo_subtitle_font_size.currentData() or DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE
        )
        self.canvas.set_subtitle_font_size(size_px)

    def has_completed_subtitles(self) -> bool:
        return self._has_completed_subtitles

    def is_subtitle_overlay_enabled(self) -> bool:
        return self._overlay_enabled

    def set_subtitle_overlay_enabled(self, enabled: bool) -> None:
        active = bool(enabled) and self._has_completed_subtitles
        self._overlay_enabled = active
        prev = self.btn_subtitle_overlay.blockSignals(True)
        try:
            self.btn_subtitle_overlay.setChecked(active)
        finally:
            self.btn_subtitle_overlay.blockSignals(prev)
        self.combo_subtitle_font_size.setVisible(active)

        if active:
            self._suppress_position_scroll = False
            self._update_subtitle_overlay(self._last_pos_ms, allow_scroll=True, force_scroll=True)
            if self.player.playbackState() == QtMultimedia.QMediaPlayer.PlaybackState.PlayingState:
                self._subtitle_timer.start()
        else:
            self._subtitle_timer.stop()
            self.canvas.set_subtitle_texts({})
            self._clear_active_subtitle_rows()

    def _activate_subtitles_for_playback(self, *, force_scroll: bool = False) -> None:
        if self._has_completed_subtitles and not self._overlay_loaded_for_ocr:
            self._overlay_loaded_for_ocr = True
            self.set_subtitle_overlay_enabled(True)
        elif self._overlay_enabled:
            self._update_subtitle_overlay(self._last_pos_ms, allow_scroll=True, force_scroll=force_scroll)

    def _on_subtitle_poll_tick(self) -> None:
        if not self._overlay_enabled or self._slider_dragging:
            return
        pos_ms = max(0, self.player.position())
        self._last_pos_ms = pos_ms
        self._update_subtitle_overlay(pos_ms, allow_scroll=True)

    def _hdr_fallback_transfer(self) -> str:
        if self._video_meta is not None and self._video_meta.is_hdr:
            return self._video_meta.color_transfer
        return ""

    def _on_video_frame_changed(self, frame: QtMultimedia.QVideoFrame) -> None:
        if not frame.isValid():
            self._last_hdr_frame = None
            self._last_hdr_size = QtCore.QSizeF()
            self.canvas.clear_sdr_preview_image()
            target_sink = self.canvas.video_item.videoSink()
            if target_sink is not None:
                target_sink.setVideoFrame(frame)
            return

        fallback_transfer = self._hdr_fallback_transfer()
        if is_hdr_video_frame(frame, fallback_transfer):
            rgb = convert_hdr_video_frame_to_rgb(
                frame,
                fallback_transfer=fallback_transfer,
                max_width=1280,
            )
            if rgb is not None:
                self._last_hdr_frame = frame
                pres_size = presentation_size_for_frame(frame)
                if (
                    pres_size.width() > 0
                    and pres_size.height() > 0
                    and pres_size != self._last_hdr_size
                ):
                    self._last_hdr_size = pres_size
                    self._on_native_size_changed(pres_size)
                self.canvas.set_sdr_preview_image(rgb_to_qimage(rgb))
                return

        self._last_hdr_frame = None
        self._last_hdr_size = QtCore.QSizeF()
        if self.canvas.is_sdr_preview_active():
            self.canvas.clear_sdr_preview_image()
        target_sink = self.canvas.video_item.videoSink()
        if target_sink is not None:
            target_sink.setVideoFrame(frame)

    def grab_current_frame_bgr(self) -> np.ndarray | None:
        """Capture current video frame via QVideoSink, falling back to FFmpeg if needed."""
        if self._last_hdr_frame is not None and self._last_hdr_frame.isValid():
            rgb = convert_hdr_video_frame_to_rgb(
                self._last_hdr_frame,
                fallback_transfer=self._hdr_fallback_transfer(),
                max_width=None,
            )
            if rgb is not None:
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        sink = self.canvas.video_item.videoSink()
        if sink is not None:
            vframe = sink.videoFrame()
            if vframe.isValid():
                qimg = vframe.toImage()
                bgr = _qimage_to_bgr(qimg)
                if bgr is not None:
                    return bgr

        if self._video_meta is not None and self._ffmpeg_path is not None:
            hdr_lut = (
                build_hdr_to_sdr_lut(self._video_meta.color_transfer)
                if self._video_meta.is_hdr
                else None
            )
            return extract_single_frame(
                video_path=self._video_meta.path,
                timestamp_sec=self.current_position_sec(),
                ffmpeg_path=self._ffmpeg_path,
                frame_size=(self._video_meta.width, self._video_meta.height),
                hdr_lut=hdr_lut,
            )
        return None

    def _activate_draw_role(self, role: RoiRole) -> None:
        if self._roi_locked:
            return
        self.btn_draw_main.setChecked(role == RoiRole.MAIN)
        self.btn_draw_top.setChecked(role == RoiRole.TOP_NOTE)
        self.canvas.set_draw_armed(True, role=role)
        self._refresh_spinboxes()

    def _on_draw_finished(self) -> None:
        role = self.canvas.active_role()
        self.btn_draw_main.setChecked(role == RoiRole.MAIN)
        self.btn_draw_top.setChecked(role == RoiRole.TOP_NOTE)

    def _on_selected_role_changed(self, role: RoiRole) -> None:
        self.btn_draw_main.setChecked(role == RoiRole.MAIN)
        self.btn_draw_top.setChecked(role == RoiRole.TOP_NOTE)
        self._refresh_spinboxes()

    def _sync_roi_toolbar_state(self, rois: dict[RoiRole, NormalizedRect] | None = None) -> None:
        current = rois if rois is not None else self.canvas.rois()
        active_role = self.canvas.active_role()
        self.btn_draw_main.setChecked(active_role == RoiRole.MAIN)
        self.btn_draw_top.setChecked(active_role == RoiRole.TOP_NOTE)
        editable = not self._roi_locked
        self.btn_draw_main.setEnabled(editable)
        self.btn_draw_top.setEnabled(editable)
        self.btn_clear_top.setEnabled(editable and (RoiRole.TOP_NOTE in current))
        self.btn_reset_roi.setEnabled(editable and (not is_default_rois(current)))
        self._refresh_spinboxes()

    def _on_canvas_rois_changed(self, rois: dict[RoiRole, NormalizedRect]) -> None:
        self._sync_roi_toolbar_state(rois)
        self.roisChanged.emit(rois)

    def _refresh_spinboxes(self) -> None:
        role = self.canvas.active_role()
        item = self.canvas.roi_item(role)
        w_dim = self._video_meta.width if self._video_meta else 1280
        h_dim = self._video_meta.height if self._video_meta else 720

        self._syncing_spinboxes = True
        try:
            for sp in (self.spin_x, self.spin_y, self.spin_w, self.spin_h):
                sp.setEnabled((not self._roi_locked) and (item is not None))
            if item is not None:
                px, py, pw, ph = item.normalized_rect().to_pixel_rect(w_dim, h_dim)
                self.spin_x.setMaximum(max(0, w_dim - 8))
                self.spin_y.setMaximum(max(0, h_dim - 8))
                self.spin_w.setMaximum(w_dim)
                self.spin_h.setMaximum(h_dim)
                self.spin_x.setValue(px)
                self.spin_y.setValue(py)
                self.spin_w.setValue(pw)
                self.spin_h.setValue(ph)
        finally:
            self._syncing_spinboxes = False

    def _on_spinbox_changed(self) -> None:
        if self._syncing_spinboxes or self._roi_locked:
            return
        role = self.canvas.active_role()
        item = self.canvas.roi_item(role)
        if item is None:
            return
        w_dim = self._video_meta.width if self._video_meta else 1280
        h_dim = self._video_meta.height if self._video_meta else 720
        norm = NormalizedRect.from_pixel_rect(
            self.spin_x.value(),
            self.spin_y.value(),
            max(8, self.spin_w.value()),
            max(8, self.spin_h.value()),
            w_dim,
            h_dim,
        )
        item.set_normalized_rect(norm, emit_signal=True)

    def _on_native_size_changed(self, size: QtCore.QSizeF) -> None:
        if size.width() > 0 and size.height() > 0:
            self.canvas.set_video_dimensions(int(round(size.width())), int(round(size.height())))
            if self._video_meta is not None:
                self._video_meta.width = int(round(size.width()))
                self._video_meta.height = int(round(size.height()))
            self._refresh_spinboxes()

    def _on_slider_pressed(self) -> None:
        self._slider_dragging = True
        self._suppress_position_scroll = False

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        self._suppress_position_scroll = False
        val = self.seek_slider.value()
        self._last_pos_ms = val
        self.player.setPosition(val)
        if self._overlay_enabled:
            self._update_subtitle_overlay(val, allow_scroll=True)

    def _on_slider_moved(self, value: int) -> None:
        self._suppress_position_scroll = False
        self._last_pos_ms = value
        self._update_time_label(value, self._duration_ms)
        if self._overlay_enabled:
            self._update_subtitle_overlay(value, allow_scroll=True)

    def _on_position_changed(self, pos_ms: int) -> None:
        if not self._slider_dragging:
            self._last_pos_ms = pos_ms
            self.seek_slider.setValue(pos_ms)
            self._update_time_label(pos_ms, self._duration_ms)
            if self._overlay_enabled:
                self._update_subtitle_overlay(pos_ms, allow_scroll=not self._suppress_position_scroll)

    def _on_duration_changed(self, dur_ms: int) -> None:
        if dur_ms > 0:
            self._duration_ms = dur_ms
            self.seek_slider.setRange(0, dur_ms)
            self._update_time_label(self.player.position(), dur_ms)

    def is_sleep_inhibited(self) -> bool:
        return self._sleep_inhibitor.is_active

    def stop_playback(self) -> None:
        self.player.stop()
        self._subtitle_timer.stop()
        self._last_hdr_frame = None
        self._last_hdr_size = QtCore.QSizeF()
        self.canvas.clear_sdr_preview_image()
        self._sleep_inhibitor.release()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.stop_playback()
        self.player.setSource(QtCore.QUrl())
        super().closeEvent(event)

    def _on_playback_state_changed(self, state: QtMultimedia.QMediaPlayer.PlaybackState) -> None:
        playing = state == QtMultimedia.QMediaPlayer.PlaybackState.PlayingState
        self.btn_play.setText("暂停" if playing else "播放")
        self._sleep_inhibitor.set_active(playing)
        if playing:
            self._suppress_position_scroll = False
            self._activate_subtitles_for_playback(force_scroll=False)
            if self._overlay_enabled:
                self._subtitle_timer.start()
        else:
            self._subtitle_timer.stop()

    def _update_time_label(self, pos_ms: int, dur_ms: int) -> None:
        self.lbl_time.setText(f"{_format_tc_dot(pos_ms / 1000.0)} / {_format_tc_dot(dur_ms / 1000.0)}")

    def _sync_default_audio_output(self) -> bool:
        """Route QAudioOutput to the current OS default audio output device."""
        default_dev = QtMultimedia.QMediaDevices.defaultAudioOutput()
        if default_dev.isNull():
            return False
        if self.audio_output.device() == default_dev:
            return False
        self.audio_output.setDevice(default_dev)
        if self.btn_mute.isChecked() or self.vol_slider.value() <= 0:
            self.audio_output.setMuted(True)
        else:
            self.audio_output.setVolume(self.vol_slider.value() / 100.0)
            self.audio_output.setMuted(False)
        return True

    def _on_mute_toggled(self, muted: bool) -> None:
        if self._syncing_volume:
            return
        self._syncing_volume = True
        try:
            if muted:
                if self.vol_slider.value() > 0:
                    self._last_nonzero_volume = self.vol_slider.value()
                self.audio_output.setMuted(True)
                self.vol_slider.setValue(0)
                self.btn_mute.setText("已静音")
            else:
                restored = self._last_nonzero_volume if self._last_nonzero_volume > 0 else 80
                self.vol_slider.setValue(restored)
                self.audio_output.setVolume(restored / 100.0)
                self.audio_output.setMuted(False)
                self.btn_mute.setText("静音")
        finally:
            self._syncing_volume = False

    def _on_volume_changed(self, value: int) -> None:
        if self._syncing_volume:
            return
        self._syncing_volume = True
        try:
            if value > 0:
                self._last_nonzero_volume = value
                self.audio_output.setVolume(value / 100.0)
                self.audio_output.setMuted(False)
                self.btn_mute.setChecked(False)
                self.btn_mute.setText("静音")
            else:
                self.audio_output.setVolume(0.0)
                self.audio_output.setMuted(True)
                self.btn_mute.setChecked(True)
                self.btn_mute.setText("已静音")
        finally:
            self._syncing_volume = False
