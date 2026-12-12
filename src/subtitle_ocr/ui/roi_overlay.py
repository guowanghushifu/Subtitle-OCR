"""Interactive QGraphicsObject ROI rectangle with move and 8-handle resize."""

from __future__ import annotations

from enum import Enum, auto

from PySide6 import QtCore, QtGui, QtWidgets

from ..models import NormalizedRect, RoiRole


class _HandlePos(Enum):
    NONE = auto()
    BODY = auto()
    TOP_LEFT = auto()
    TOP = auto()
    TOP_RIGHT = auto()
    RIGHT = auto()
    BOTTOM_RIGHT = auto()
    BOTTOM = auto()
    BOTTOM_LEFT = auto()
    LEFT = auto()


_CURSORS = {
    _HandlePos.TOP_LEFT: QtCore.Qt.CursorShape.SizeFDiagCursor,
    _HandlePos.BOTTOM_RIGHT: QtCore.Qt.CursorShape.SizeFDiagCursor,
    _HandlePos.TOP_RIGHT: QtCore.Qt.CursorShape.SizeBDiagCursor,
    _HandlePos.BOTTOM_LEFT: QtCore.Qt.CursorShape.SizeBDiagCursor,
    _HandlePos.TOP: QtCore.Qt.CursorShape.SizeVerCursor,
    _HandlePos.BOTTOM: QtCore.Qt.CursorShape.SizeVerCursor,
    _HandlePos.LEFT: QtCore.Qt.CursorShape.SizeHorCursor,
    _HandlePos.RIGHT: QtCore.Qt.CursorShape.SizeHorCursor,
    _HandlePos.BODY: QtCore.Qt.CursorShape.SizeAllCursor,
}


class RoiOverlayItem(QtWidgets.QGraphicsObject):
    """Draggable, 8-handle resizable ROI overlay anchored to video scene coordinates."""

    geometryChanged = QtCore.Signal(object, object)  # (RoiRole, NormalizedRect)
    activated = QtCore.Signal(object)                # (RoiRole,)

    MIN_PX = 16.0

    def __init__(
        self,
        role: RoiRole,
        scene_size: QtCore.QSizeF,
        norm_rect: NormalizedRect,
        parent: QtWidgets.QGraphicsItem | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self._scene_size = QtCore.QSizeF(max(1.0, scene_size.width()), max(1.0, scene_size.height()))
        self._rect = QtCore.QRectF()
        self._active = False
        self._hovered = False
        self._drag_mode = _HandlePos.NONE
        self._press_scene_pos = QtCore.QPointF()
        self._press_rect = QtCore.QRectF()

        self.setAcceptHoverEvents(True)
        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.setZValue(11.0 if role == RoiRole.TOP_NOTE else 10.0)
        self.set_normalized_rect(norm_rect, emit_signal=False)

    def set_scene_size(self, size: QtCore.QSizeF, norm_rect: NormalizedRect | None = None) -> None:
        target_norm = norm_rect if norm_rect is not None else self.normalized_rect()
        self.prepareGeometryChange()
        self._scene_size = QtCore.QSizeF(max(1.0, size.width()), max(1.0, size.height()))
        self._apply_norm(target_norm)
        self.update()

    def set_active(self, active: bool) -> None:
        self._active = active
        self.setZValue(12.0 if active else (11.0 if self.role == RoiRole.TOP_NOTE else 10.0))
        self.update()

    def _apply_norm(self, norm: NormalizedRect) -> None:
        c = norm.clamped()
        sw, sh = self._scene_size.width(), self._scene_size.height()
        x = c.x * sw
        y = c.y * sh
        w = max(min(sw, self.MIN_PX), c.w * sw)
        h = max(min(sh, self.MIN_PX), c.h * sh)
        x = max(0.0, min(sw - w, x))
        y = max(0.0, min(sh - h, y))
        self._rect = QtCore.QRectF(x, y, w, h)

    def set_normalized_rect(self, norm: NormalizedRect, emit_signal: bool = True) -> None:
        self.prepareGeometryChange()
        self._apply_norm(norm)
        self.update()
        if emit_signal:
            self.geometryChanged.emit(self.role, self.normalized_rect())

    def normalized_rect(self) -> NormalizedRect:
        sw = max(1.0, self._scene_size.width())
        sh = max(1.0, self._scene_size.height())
        return NormalizedRect(
            x=self._rect.x() / sw,
            y=self._rect.y() / sh,
            w=self._rect.width() / sw,
            h=self._rect.height() / sh,
        ).clamped()

    def pixel_rect(self) -> tuple[int, int, int, int]:
        return self.normalized_rect().to_pixel_rect(
            int(round(self._scene_size.width())),
            int(round(self._scene_size.height())),
        )

    def scene_rect(self) -> QtCore.QRectF:
        return QtCore.QRectF(self._rect)

    def _view_scale(self) -> float:
        scene = self.scene()
        if scene is not None:
            views = scene.views()
            if views:
                sx = abs(views[0].transform().m11())
                if sx > 1e-4:
                    return sx
        return 1.0

    def _handle_size_scene(self) -> float:
        return 9.0 / self._view_scale()

    def _handle_rects(self) -> dict[_HandlePos, QtCore.QRectF]:
        r = self._rect
        hs = self._handle_size_scene()
        half = hs * 0.5
        cx, cy = r.center().x(), r.center().y()
        return {
            _HandlePos.TOP_LEFT: QtCore.QRectF(r.left() - half, r.top() - half, hs, hs),
            _HandlePos.TOP: QtCore.QRectF(cx - half, r.top() - half, hs, hs),
            _HandlePos.TOP_RIGHT: QtCore.QRectF(r.right() - half, r.top() - half, hs, hs),
            _HandlePos.RIGHT: QtCore.QRectF(r.right() - half, cy - half, hs, hs),
            _HandlePos.BOTTOM_RIGHT: QtCore.QRectF(r.right() - half, r.bottom() - half, hs, hs),
            _HandlePos.BOTTOM: QtCore.QRectF(cx - half, r.bottom() - half, hs, hs),
            _HandlePos.BOTTOM_LEFT: QtCore.QRectF(r.left() - half, r.bottom() - half, hs, hs),
            _HandlePos.LEFT: QtCore.QRectF(r.left() - half, cy - half, hs, hs),
        }

    def _hit_test(self, pos: QtCore.QPointF) -> _HandlePos:
        pad = 4.0 / self._view_scale()
        for hpos, hrect in self._handle_rects().items():
            if hrect.adjusted(-pad, -pad, pad, pad).contains(pos):
                return hpos
        if self._rect.contains(pos):
            return _HandlePos.BODY
        return _HandlePos.NONE

    def boundingRect(self) -> QtCore.QRectF:
        pad = 24.0 / self._view_scale()
        return self._rect.adjusted(-pad, -pad, pad, pad)

    def shape(self) -> QtGui.QPainterPath:
        path = QtGui.QPainterPath()
        pad = 8.0 / self._view_scale()
        path.addRect(self._rect.adjusted(-pad, -pad, pad, pad))
        return path

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionGraphicsItem,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        del option, widget
        scale = self._view_scale()
        base_color = QtGui.QColor(self.role.color_hex)

        fill = QtGui.QColor(base_color)
        fill.setAlpha(18 if (self._active or self._hovered) else 10)
        pen = QtGui.QPen(base_color, 2.5 if self._active else 1.8)
        pen.setCosmetic(True)

        painter.save()
        painter.setPen(pen)
        painter.setBrush(fill)
        painter.drawRect(self._rect)

        # Draw 8 crisp resize handles
        handle_fill = QtGui.QColor("#FFFFFF")
        handle_pen = QtGui.QPen(base_color, 1.5)
        handle_pen.setCosmetic(True)
        painter.setPen(handle_pen)
        painter.setBrush(handle_fill)
        for hrect in self._handle_rects().values():
            painter.drawRect(hrect)

        # Corner label pill (scaled back to screen pixels)
        inv = 1.0 / scale
        painter.translate(self._rect.left(), max(0.0, self._rect.top() - 22.0 * inv))
        painter.scale(inv, inv)
        font = painter.font()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        label = self.role.label
        pill_w = fm.horizontalAdvance(label) + 12
        pill_h = 20
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(base_color)
        painter.drawRoundedRect(QtCore.QRectF(0, 0, pill_w, pill_h), 4, 4)
        painter.setPen(QtGui.QColor("#FFFFFF"))
        painter.drawText(QtCore.QRectF(6, 0, pill_w - 12, pill_h), QtCore.Qt.AlignmentFlag.AlignVCenter, label)
        painter.restore()

    def hoverMoveEvent(self, event: QtWidgets.QGraphicsSceneHoverEvent) -> None:
        self._hovered = True
        hit = self._hit_test(event.pos())
        if hit in _CURSORS:
            self.setCursor(_CURSORS[hit])
        else:
            self.unsetCursor()
        self.update()
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event: QtWidgets.QGraphicsSceneHoverEvent) -> None:
        self._hovered = False
        self.unsetCursor()
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.pos())
            if hit != _HandlePos.NONE:
                self._drag_mode = hit
                self._press_scene_pos = event.scenePos()
                self._press_rect = QtCore.QRectF(self._rect)
                self.activated.emit(self.role)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        if self._drag_mode == _HandlePos.NONE:
            super().mouseMoveEvent(event)
            return

        delta = event.scenePos() - self._press_scene_pos
        sw, sh = self._scene_size.width(), self._scene_size.height()
        min_w = min(sw, self.MIN_PX)
        min_h = min(sh, self.MIN_PX)
        r = QtCore.QRectF(self._press_rect)

        if self._drag_mode == _HandlePos.BODY:
            nx = max(0.0, min(sw - r.width(), r.left() + delta.x()))
            ny = max(0.0, min(sh - r.height(), r.top() + delta.y()))
            new_rect = QtCore.QRectF(nx, ny, r.width(), r.height())
        else:
            left, top, right, bottom = r.left(), r.top(), r.right(), r.bottom()
            if self._drag_mode in {_HandlePos.TOP_LEFT, _HandlePos.LEFT, _HandlePos.BOTTOM_LEFT}:
                left = max(0.0, min(right - min_w, left + delta.x()))
            if self._drag_mode in {_HandlePos.TOP_RIGHT, _HandlePos.RIGHT, _HandlePos.BOTTOM_RIGHT}:
                right = min(sw, max(left + min_w, right + delta.x()))
            if self._drag_mode in {_HandlePos.TOP_LEFT, _HandlePos.TOP, _HandlePos.TOP_RIGHT}:
                top = max(0.0, min(bottom - min_h, top + delta.y()))
            if self._drag_mode in {_HandlePos.BOTTOM_LEFT, _HandlePos.BOTTOM, _HandlePos.BOTTOM_RIGHT}:
                bottom = min(sh, max(top + min_h, bottom + delta.y()))
            new_rect = QtCore.QRectF(left, top, right - left, bottom - top)

        self.prepareGeometryChange()
        self._rect = new_rect
        self.update()
        self.geometryChanged.emit(self.role, self.normalized_rect())
        event.accept()

    def mouseReleaseEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        if self._drag_mode != _HandlePos.NONE:
            self._drag_mode = _HandlePos.NONE
            self.geometryChanged.emit(self.role, self.normalized_rect())
            event.accept()
            return
        super().mouseReleaseEvent(event)
