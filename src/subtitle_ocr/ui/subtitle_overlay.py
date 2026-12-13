"""Non-interactive QGraphicsItem for on-canvas OCR subtitle proofreading overlays."""

from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets

from ..models import RoiRole

SUBTITLE_OVERLAY_FONT_SIZES: tuple[int, ...] = (10, 11, 12, 14, 16, 18, 20, 24, 28)
DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE = 20
_SUBTITLE_FONT_FAMILIES: list[str] = [
    "PingFang SC",
    "Microsoft YaHei UI",
    "Hiragino Sans GB",
    "Helvetica Neue",
    "sans-serif",
]


class SubtitleOverlayItem(QtWidgets.QGraphicsItem):
    """Displays borderless, outlined subtitle text anchored relative to its ROI box."""

    def __init__(
        self,
        role: RoiRole,
        scene_size: QtCore.QSizeF,
        anchor_rect: QtCore.QRectF,
        parent: QtWidgets.QGraphicsItem | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self._scene_size = QtCore.QSizeF(max(1.0, scene_size.width()), max(1.0, scene_size.height()))
        self._anchor_rect = QtCore.QRectF(anchor_rect)
        self._text: str = ""
        self._font_px: int = DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE
        self._box_scene_rect = QtCore.QRectF()
        self._last_scale: float = 1.0
        self._box_screen_w: float = 0.0
        self._box_screen_h: float = 0.0
        self._stroke_w: float = 2.6
        self._shadow_dy: float = 1.2
        self._text_path = QtGui.QPainterPath()
        self._font = QtGui.QFont()

        self.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.setZValue(15.0 if role == RoiRole.MAIN else 15.5)
        self.setVisible(False)

    def shape(self) -> QtGui.QPainterPath:
        # Empty shape keeps mouse hit-testing transparent to underlying ROI boxes.
        return QtGui.QPainterPath()

    def text(self) -> str:
        return self._text

    def line_count(self) -> int:
        return len(self._text.split("\n")) if self._text else 0

    def font_size(self) -> int:
        return self._font_px

    def set_font_size(self, size_px: int) -> None:
        clamped = max(8, min(72, int(size_px)))
        if clamped == self._font_px:
            return
        self._font_px = clamped
        if self._text:
            self._relayout()
            self.update()

    def set_text(self, text: str) -> None:
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if cleaned == self._text:
            return
        self._text = cleaned
        self._relayout()
        self.setVisible(bool(self._text))
        self.update()

    def set_anchor_rect(self, anchor_rect: QtCore.QRectF, scene_size: QtCore.QSizeF) -> None:
        self._anchor_rect = QtCore.QRectF(anchor_rect)
        self._scene_size = QtCore.QSizeF(max(1.0, scene_size.width()), max(1.0, scene_size.height()))
        if self._text:
            self._relayout()
            self.update()

    def refresh_layout(self) -> None:
        if self._text:
            self._relayout()
            self.update()

    def overlay_scene_rect(self) -> QtCore.QRectF:
        return QtCore.QRectF(self._box_scene_rect)

    def _view_scale(self) -> float:
        scene = self.scene()
        if scene is not None:
            views = scene.views()
            if views:
                sx = abs(views[0].transform().m11())
                if sx > 1e-4:
                    return sx
        return 1.0

    def _relayout(self) -> None:
        self.prepareGeometryChange()
        if not self._text:
            self._box_scene_rect = QtCore.QRectF()
            self._text_path = QtGui.QPainterPath()
            return

        real_scale = self._view_scale()
        scene_w = max(1.0, self._scene_size.width())
        scene_h = max(1.0, self._scene_size.height())
        disp_h = scene_h * real_scale
        eff_scale = real_scale if disp_h >= 120.0 else (450.0 / scene_h)
        inv = 1.0 / eff_scale
        self._last_scale = eff_scale

        font = QtGui.QFont()
        font.setFamilies(_SUBTITLE_FONT_FAMILIES)
        font.setPixelSize(self._font_px)
        font.setWeight(QtGui.QFont.Weight.DemiBold)
        self._font = font

        fm = QtGui.QFontMetricsF(self._font)
        lines = self._text.split("\n")
        advances = [fm.horizontalAdvance(line) for line in lines]
        max_adv = max(advances, default=0.0)
        line_step = math.ceil(max(fm.lineSpacing(), fm.height()))

        raw_path = QtGui.QPainterPath()
        for idx, (line, lw) in enumerate(zip(lines, advances)):
            if not line:
                continue
            x = (max_adv - lw) * 0.5
            y = idx * line_step + fm.ascent()
            raw_path.addText(x, y, self._font, line)

        stroke_w = max(2.2, self._font_px * 0.22)
        shadow_dy = 1.2
        pad = math.ceil(stroke_w * 0.5) + 1.5
        path_br = raw_path.boundingRect()
        if raw_path.isEmpty() or path_br.isEmpty():
            actual_w = max(1.0, math.ceil(max_adv))
            actual_h = max(float(self._font_px), float(len(lines) * line_step))
            shifted_path = raw_path
        else:
            shifted_path = raw_path.translated(pad - path_br.left(), pad - path_br.top())
            actual_w = math.ceil(path_br.width())
            actual_h = math.ceil(path_br.height())

        box_w_scr = actual_w + 2.0 * pad
        box_h_scr = actual_h + 2.0 * pad + shadow_dy
        self._text_path = shifted_path
        self._stroke_w = stroke_w
        self._shadow_dy = shadow_dy
        self._box_screen_w = box_w_scr
        self._box_screen_h = box_h_scr

        margin_x = 10.0
        margin_y = 6.0
        disp_scene_w = scene_w * eff_scale
        max_box_w_scr = max(40.0, disp_scene_w - 2.0 * margin_x)
        fit_scale = min(1.0, max_box_w_scr / max(1.0, box_w_scr))

        box_w = min(scene_w, box_w_scr * fit_scale * inv)
        box_h = min(scene_h, box_h_scr * fit_scale * inv)
        margin_x_scene = min(scene_w * 0.05, margin_x * inv)
        margin_y_scene = min(scene_h * 0.05, margin_y * inv)

        min_x = min(margin_x_scene, max(0.0, scene_w - box_w))
        max_x = max(min_x, scene_w - margin_x_scene - box_w)
        desired_left = self._anchor_rect.center().x() - box_w * 0.5
        box_x = max(min_x, min(max_x, desired_left))

        min_y = min(margin_y_scene, max(0.0, scene_h - box_h))
        max_y = max(min_y, scene_h - margin_y_scene - box_h)
        if self.role == RoiRole.MAIN:
            gap_scene = min(scene_h * 0.012, 4.0 * inv)
            desired_top = self._anchor_rect.top() - gap_scene - box_h
        else:
            gap_scene = min(scene_h * 0.012, 4.0 * inv)
            desired_top = self._anchor_rect.bottom() + gap_scene
        box_y = max(min_y, min(max_y, desired_top))

        self._box_scene_rect = QtCore.QRectF(box_x, box_y, box_w, box_h)

    def boundingRect(self) -> QtCore.QRectF:
        if self._box_scene_rect.isEmpty():
            return QtCore.QRectF()
        pad = 4.0 / max(1e-4, self._last_scale)
        return self._box_scene_rect.adjusted(-pad, -pad, pad, pad)

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionGraphicsItem,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        del option, widget
        if not self._text or self._box_scene_rect.isEmpty() or self._text_path.isEmpty():
            return

        box = self._box_scene_rect
        bw = max(1.0, self._box_screen_w)
        bh = max(1.0, self._box_screen_h)

        painter.save()
        painter.setRenderHints(
            QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.TextAntialiasing
        )
        painter.translate(box.left(), box.top())
        painter.scale(box.width() / bw, box.height() / bh)

        painter.fillPath(
            self._text_path.translated(0.0, self._shadow_dy),
            QtGui.QColor(0, 0, 0, 150),
        )
        outline_pen = QtGui.QPen(
            QtGui.QColor(0, 0, 0, 235),
            self._stroke_w,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )
        painter.strokePath(self._text_path, outline_pen)
        fill_color = QtGui.QColor("#FFFFFF") if self.role == RoiRole.MAIN else QtGui.QColor("#FDE68A")
        painter.fillPath(self._text_path, fill_color)
        painter.restore()
