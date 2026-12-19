"""Lightweight proofreading subtitle table (jump to frame, edit text, delete)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from ..constants import LOW_CONFIDENCE_HIGHLIGHT_THRESHOLD
from ..core.srt import format_srt_timestamp
from ..models import RoiRole, SubtitleEntry
from .theme import is_dark_theme_active


def layout_two_line_text(
    text: str,
    font: QtGui.QFont,
    max_width: int,
) -> tuple[list[str], bool]:
    """Format subtitle text for 2-line display: wrap single-line text, elide each line if multi-line."""
    normalized = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
    )
    if not normalized:
        return [], False

    w = max(1, int(max_width))
    fm = QtGui.QFontMetrics(font)
    paragraphs = normalized.split("\n")

    def _elide(s: str, force_ellipsis: bool) -> tuple[str, bool]:
        if not force_ellipsis:
            if fm.horizontalAdvance(s) <= w:
                return s, False
            return fm.elidedText(s, QtCore.Qt.TextElideMode.ElideRight, w), True
        base = s.rstrip()
        cand = base if base.endswith("\u2026") else f"{base}\u2026"
        if fm.horizontalAdvance(cand) <= w:
            return cand, True
        return fm.elidedText(cand, QtCore.Qt.TextElideMode.ElideRight, w), True

    def _split_first_line(para: str) -> tuple[str, str]:
        if not para:
            return "", ""
        if fm.horizontalAdvance(para) <= w:
            return para, ""
        text_opt = QtGui.QTextOption()
        text_opt.setWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        tl = QtGui.QTextLayout(para, font)
        tl.setTextOption(text_opt)
        tl.beginLayout()
        line = tl.createLine()
        if line.isValid():
            line.setLineWidth(w)
        tl.endLayout()
        if not line.isValid():
            return para[:1], para[1:]
        start = line.textStart()
        length = line.textLength()
        if length <= 0:
            return para[:1], para[1:]
        end = start + length
        return para[start:end].rstrip(), para[end:].lstrip()

    if len(paragraphs) == 1:
        line1, rest0 = _split_first_line(paragraphs[0])
        if not rest0:
            return [line1], False
        line2, truncated = _elide(rest0, force_ellipsis=False)
        return [line1, line2], truncated

    line1, trunc1 = _elide(paragraphs[0], force_ellipsis=False)
    line2, trunc2 = _elide(paragraphs[1], force_ellipsis=(len(paragraphs) > 2))
    return [line1, line2], (trunc1 or trunc2)


class _RoleBadgeDelegate(QtWidgets.QStyledItemDelegate):
    """Paints compact rounded-square role badges ('主' / '注') centered in the cell."""

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        role = index.data(QtCore.Qt.ItemDataRole.UserRole)
        if not isinstance(role, RoiRole):
            role = RoiRole.MAIN if opt.text == "主" else RoiRole.TOP_NOTE
        badge_text = opt.text or role.badge_label
        opt.text = ""

        style = opt.widget.style() if opt.widget is not None else QtWidgets.QApplication.style()
        style.drawControl(QtWidgets.QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

        is_dark = is_dark_theme_active()
        selected = bool(opt.state & QtWidgets.QStyle.StateFlag.State_Selected)
        if role == RoiRole.MAIN:
            if is_dark:
                fill_color, border_color, text_color = (
                    (QtGui.QColor("#2563EB"), QtGui.QColor("#60A5FA"), QtGui.QColor("#FFFFFF"))
                    if selected
                    else (
                        QtGui.QColor(59, 130, 246, 56),
                        QtGui.QColor(59, 130, 246, 185),
                        QtGui.QColor("#93C5FD"),
                    )
                )
            else:
                fill_color, border_color, text_color = (
                    (QtGui.QColor("#2563EB"), QtGui.QColor("#1D4ED8"), QtGui.QColor("#FFFFFF"))
                    if selected
                    else (
                        QtGui.QColor("#DBEAFE"),
                        QtGui.QColor("#3B82F6"),
                        QtGui.QColor("#1D4ED8"),
                    )
                )
        else:
            if is_dark:
                fill_color, border_color, text_color = (
                    (QtGui.QColor("#D97706"), QtGui.QColor("#FBBF24"), QtGui.QColor("#FFFFFF"))
                    if selected
                    else (
                        QtGui.QColor(245, 158, 11, 56),
                        QtGui.QColor(245, 158, 11, 185),
                        QtGui.QColor("#FCD34D"),
                    )
                )
            else:
                fill_color, border_color, text_color = (
                    (QtGui.QColor("#D97706"), QtGui.QColor("#B45309"), QtGui.QColor("#FFFFFF"))
                    if selected
                    else (
                        QtGui.QColor("#FEF3C7"),
                        QtGui.QColor("#D97706"),
                        QtGui.QColor("#B45309"),
                    )
                )

        badge_font = QtGui.QFont(opt.font)
        badge_font.setPixelSize(11)
        badge_font.setWeight(QtGui.QFont.Weight.DemiBold)
        fm = QtGui.QFontMetrics(badge_font)

        badge_h = min(20, max(16, option.rect.height() - 6))
        badge_w = min(
            option.rect.width() - 4,
            max(badge_h, fm.horizontalAdvance(badge_text) + 8),
        )
        if badge_w <= 2 or badge_h <= 2:
            return

        x = option.rect.x() + (option.rect.width() - badge_w) * 0.5
        y = option.rect.y() + (option.rect.height() - badge_h) * 0.5
        badge_rect = QtCore.QRectF(x, y, float(badge_w), float(badge_h)).adjusted(
            0.5, 0.5, -0.5, -0.5
        )

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(fill_color)
        painter.setPen(QtGui.QPen(border_color, 1.0))
        painter.drawRoundedRect(badge_rect, 5.0, 5.0)
        painter.setFont(badge_font)
        painter.setPen(text_color)
        painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, badge_text)
        painter.restore()


class _TwoLineTextDelegate(QtWidgets.QStyledItemDelegate):
    """Paints subtitle text capped to at most 2 lines while preserving full text for editing."""

    H_PAD = 6
    V_PAD = 4

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        raw_data = index.data(QtCore.Qt.ItemDataRole.DisplayRole)
        text = raw_data if isinstance(raw_data, str) else opt.text
        opt.text = ""

        style = opt.widget.style() if opt.widget is not None else QtWidgets.QApplication.style()
        style.drawControl(QtWidgets.QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

        if not text:
            return

        text_rect = option.rect.adjusted(self.H_PAD, self.V_PAD, -self.H_PAD, -self.V_PAD)
        if text_rect.width() <= 0 or text_rect.height() <= 0:
            return

        lines, _ = layout_two_line_text(text, opt.font, text_rect.width())
        if not lines:
            return

        selected = bool(opt.state & QtWidgets.QStyle.StateFlag.State_Selected)
        if selected:
            text_color = QtGui.QColor("#FFFFFF" if is_dark_theme_active() else "#111827")
        else:
            fg = index.data(QtCore.Qt.ItemDataRole.ForegroundRole)
            if isinstance(fg, QtGui.QBrush):
                text_color = fg.color()
            elif isinstance(fg, QtGui.QColor):
                text_color = fg
            else:
                text_color = opt.palette.color(QtGui.QPalette.ColorRole.Text)

        fm = QtGui.QFontMetrics(opt.font)
        line_h = fm.lineSpacing()
        total_h = line_h * len(lines)
        top_y = text_rect.y() + max(0, (text_rect.height() - total_h) // 2)

        painter.save()
        painter.setClipRect(text_rect)
        painter.setFont(opt.font)
        painter.setPen(text_color)
        for i, line_str in enumerate(lines):
            line_rect = QtCore.QRect(
                text_rect.x(),
                top_y + i * line_h,
                text_rect.width(),
                line_h,
            )
            painter.drawText(
                line_rect,
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                line_str,
            )
        painter.restore()


class SubtitleTableWidget(QtWidgets.QWidget):
    """Displays extracted cues with click-to-seek, inline text edit, and delete."""

    seekRequested = QtCore.Signal(float)
    importRequested = QtCore.Signal()
    exportRequested = QtCore.Signal()
    entriesChanged = QtCore.Signal(int)
    entryEdited = QtCore.Signal(int)
    candidatesRestored = QtCore.Signal()

    COL_INDEX = 0
    COL_ROLE = 1
    COL_START = 2
    COL_END = 3
    COL_TEXT = 4
    COL_CONF = 5

    _RO_FLAGS = QtCore.Qt.ItemFlag.ItemIsSelectable | QtCore.Qt.ItemFlag.ItemIsEnabled
    _EDIT_FLAGS = _RO_FLAGS | QtCore.Qt.ItemFlag.ItemIsEditable
    _CENTER_ALIGN = QtCore.Qt.AlignmentFlag.AlignCenter

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._entries: list[SubtitleEntry] = []
        self._pending: list[SubtitleEntry] = []
        self._populating = False
        self._active_playback_rows: tuple[int, ...] = ()
        self._index_digits = 3
        self._meta_font = QtGui.QFont()
        self._low_conf_brush = QtGui.QBrush(QtGui.QColor(245, 158, 11, 36))
        self._relayout_timer = QtCore.QTimer(self)
        self._relayout_timer.setSingleShot(True)
        self._relayout_timer.setInterval(15)
        self._relayout_timer.timeout.connect(self._relayout_row_heights)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header = QtWidgets.QHBoxLayout()
        self.lbl_count = QtWidgets.QLabel("共 0 条（点击跳帧，双击改字）")
        self.lbl_count.setToolTip("共 0 条字幕（点击跳帧，双击字幕内容可改字）")
        self.lbl_count.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self.btn_delete = QtWidgets.QPushButton("删除选中")
        self.btn_delete.setEnabled(False)
        self.btn_import = QtWidgets.QPushButton("导入 SRT")
        self.btn_import.setToolTip("导入已有 SRT 字幕（含 {\\an8} 标记为注释字幕，其余为主字幕）")
        self.btn_export = QtWidgets.QPushButton("导出 SRT")
        self.btn_export.setObjectName("primaryBtn")
        self.btn_export.setEnabled(False)

        header.addWidget(self.lbl_count, stretch=1)
        self.btn_review = QtWidgets.QPushButton()
        self.btn_review.setToolTip("核对低分或字幕归属存疑的条目，勾选后可手动加入字幕")
        self.btn_review.hide()
        self.btn_review.clicked.connect(self._review_dialog)
        header.addWidget(self.btn_review)
        header.addWidget(self.btn_delete)
        header.addWidget(self.btn_import)
        header.addWidget(self.btn_export)
        layout.addLayout(header)

        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setObjectName("subtitleTable")
        self.table.setHorizontalHeaderLabels(["#", "角色", "开始时间", "结束时间", "字幕内容", "置信度"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
            | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(QtCore.Qt.TextElideMode.ElideNone)
        self.table.setItemDelegateForColumn(self.COL_ROLE, _RoleBadgeDelegate(self.table))
        self.table.setItemDelegateForColumn(self.COL_TEXT, _TwoLineTextDelegate(self.table))

        hdr = self.table.horizontalHeader()
        hdr.setMinimumSectionSize(24)
        for col in (self.COL_INDEX, self.COL_ROLE, self.COL_START, self.COL_END, self.COL_CONF):
            hdr.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(self.COL_TEXT, QtWidgets.QHeaderView.ResizeMode.Stretch)
        hdr.sectionResized.connect(self._on_section_resized)
        self._apply_column_widths()

        layout.addWidget(self.table, stretch=1)

        self.btn_delete.clicked.connect(self.delete_selected)
        self.btn_import.clicked.connect(self.importRequested)
        self.btn_export.clicked.connect(self.exportRequested)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.itemChanged.connect(self._on_item_changed)

        del_shortcut = QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Delete), self.table)
        del_shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        del_shortcut.activated.connect(self.delete_selected)
        bs_shortcut = QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Backspace), self.table)
        bs_shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        bs_shortcut.activated.connect(self.delete_selected)

    def _build_meta_font(self) -> QtGui.QFont:
        f = QtGui.QFont(self.table.font())
        f.setPixelSize(12)
        return f

    def _header_font_metrics(self) -> QtGui.QFontMetrics:
        f = QtGui.QFont(self.table.horizontalHeader().font())
        f.setPixelSize(12)
        f.setWeight(QtGui.QFont.Weight.DemiBold)
        return QtGui.QFontMetrics(f)

    def _base_row_height(self, fm: QtGui.QFontMetrics | None = None) -> int:
        metrics = fm or self.table.fontMetrics()
        return max(28, metrics.lineSpacing() + 10)

    def _two_line_row_height(self, fm: QtGui.QFontMetrics | None = None) -> int:
        metrics = fm or self.table.fontMetrics()
        base_h = self._base_row_height(metrics)
        return max(base_h, metrics.lineSpacing() * 2 + 12)

    def _apply_column_widths(self) -> None:
        self._meta_font = self._build_meta_font()
        mfm = QtGui.QFontMetrics(self._meta_font)
        hfm = self._header_font_metrics()
        fm = self.table.fontMetrics()

        hdr_pad = 10
        cell_pad = 10
        self._index_digits = max(3, len(str(max(1, len(self._entries)))))
        idx_w = max(
            28,
            hfm.horizontalAdvance("#") + hdr_pad,
            mfm.horizontalAdvance("9" * self._index_digits) + cell_pad,
        )
        role_w = max(32, hfm.horizontalAdvance("角色") + hdr_pad, 20 + cell_pad)
        ts_w = max(
            78,
            hfm.horizontalAdvance("开始时间") + hdr_pad,
            mfm.horizontalAdvance("00:00:00,000") + cell_pad,
        )
        conf_w = max(
            44,
            hfm.horizontalAdvance("置信度") + hdr_pad,
            mfm.horizontalAdvance("100%") + cell_pad,
        )

        self.table.setColumnWidth(self.COL_INDEX, idx_w)
        self.table.setColumnWidth(self.COL_ROLE, role_w)
        self.table.setColumnWidth(self.COL_START, ts_w)
        self.table.setColumnWidth(self.COL_END, ts_w)
        self.table.setColumnWidth(self.COL_CONF, conf_w)
        self.table.verticalHeader().setDefaultSectionSize(self._base_row_height(fm))

    def _update_index_column_width(self) -> None:
        digits = max(3, len(str(max(1, len(self._entries)))))
        if digits == self._index_digits:
            return
        self._index_digits = digits
        mfm = QtGui.QFontMetrics(self._meta_font)
        hfm = self._header_font_metrics()
        idx_w = max(
            28,
            hfm.horizontalAdvance("#") + 10,
            mfm.horizontalAdvance("9" * digits) + 10,
        )
        self.table.setColumnWidth(self.COL_INDEX, idx_w)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if hasattr(self, "table") and event.type() in (
            QtCore.QEvent.Type.FontChange,
            QtCore.QEvent.Type.StyleChange,
        ):
            self._apply_column_widths()
            if self._entries:
                self._relayout_row_heights()
            if self._active_playback_rows:
                active_brush = self._active_playback_brush()
                for row in self._active_playback_rows:
                    self._apply_row_background(row, active_brush)

    def _text_col_width(self) -> int:
        w = self.table.columnWidth(self.COL_TEXT)
        if w <= 80:
            vp_w = self.table.viewport().width()
            if vp_w > 0:
                fixed_sum = sum(
                    self.table.columnWidth(c)
                    for c in (
                        self.COL_INDEX,
                        self.COL_ROLE,
                        self.COL_START,
                        self.COL_END,
                        self.COL_CONF,
                    )
                )
                w = max(120, vp_w - fixed_sum)
            else:
                w = 240
        return max(80, w - 2 * _TwoLineTextDelegate.H_PAD)

    @staticmethod
    def _compute_row_height(
        text: str,
        fm: QtGui.QFontMetrics,
        base_h: int,
        two_line_h: int,
        cjk_w: int,
        text_col_w: int,
    ) -> int:
        normalized = (
            text.replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\u2028", "\n")
            .replace("\u2029", "\n")
        )
        if "\n" in normalized:
            return two_line_h
        if len(normalized) * cjk_w <= text_col_w:
            return base_h
        if fm.horizontalAdvance(normalized) <= text_col_w:
            return base_h
        return two_line_h

    def _on_section_resized(self, logical_index: int, old_size: int, new_size: int) -> None:
        if (
            logical_index == self.COL_TEXT
            and old_size != new_size
            and not self._populating
            and self._entries
        ):
            self._relayout_timer.start()

    def _relayout_row_heights(self) -> None:
        if self._populating or not self._entries:
            return
        fm = self.table.fontMetrics()
        base_h = self._base_row_height(fm)
        two_line_h = self._two_line_row_height(fm)
        cjk_w = max(1, fm.horizontalAdvance("汉"))
        text_col_w = self._text_col_width()

        self.table.verticalHeader().setDefaultSectionSize(base_h)
        row_count = min(len(self._entries), self.table.rowCount())
        for row in range(row_count):
            target_h = self._compute_row_height(
                self._entries[row].text,
                fm,
                base_h,
                two_line_h,
                cjk_w,
                text_col_w,
            )
            if self.table.rowHeight(row) != target_h:
                self.table.setRowHeight(row, target_h)

    def _populate_row_items(self, row: int, entry: SubtitleEntry) -> None:
        idx_item = QtWidgets.QTableWidgetItem(str(row + 1))
        idx_item.setFlags(self._RO_FLAGS)
        idx_item.setTextAlignment(self._CENTER_ALIGN)
        idx_item.setFont(self._meta_font)

        role_item = QtWidgets.QTableWidgetItem(entry.role.badge_label)
        role_item.setFlags(self._RO_FLAGS)
        role_item.setTextAlignment(self._CENTER_ALIGN)
        role_item.setData(QtCore.Qt.ItemDataRole.UserRole, entry.role)
        role_item.setToolTip(entry.role.label)

        start_item = QtWidgets.QTableWidgetItem(format_srt_timestamp(entry.start_sec))
        start_item.setFlags(self._RO_FLAGS)
        start_item.setTextAlignment(self._CENTER_ALIGN)
        start_item.setFont(self._meta_font)

        end_item = QtWidgets.QTableWidgetItem(format_srt_timestamp(entry.end_sec))
        end_item.setFlags(self._RO_FLAGS)
        end_item.setTextAlignment(self._CENTER_ALIGN)
        end_item.setFont(self._meta_font)

        text_item = QtWidgets.QTableWidgetItem(entry.text)
        text_item.setFlags(self._EDIT_FLAGS)
        text_item.setToolTip(entry.text)

        conf_text = "—" if entry.confidence is None else f"{entry.confidence * 100:.0f}%"
        conf_item = QtWidgets.QTableWidgetItem(conf_text)
        conf_item.setFlags(self._RO_FLAGS)
        conf_item.setTextAlignment(self._CENTER_ALIGN)
        conf_item.setFont(self._meta_font)

        row_items = (idx_item, role_item, start_item, end_item, text_item, conf_item)
        if entry.confidence is None:
            conf_item.setToolTip("导入字幕无置信度信息")
        elif entry.review_note or entry.confidence < LOW_CONFIDENCE_HIGHLIGHT_THRESHOLD:
            for it in row_items:
                it.setBackground(self._low_conf_brush)
            conf_item.setToolTip(entry.review_note or "低置信度条目，建议点击跳转核对")

        for col, it in enumerate(row_items):
            self.table.setItem(row, col, it)

    @staticmethod
    def _active_playback_brush() -> QtGui.QBrush:
        color = (
            QtGui.QColor(16, 185, 129, 52)
            if is_dark_theme_active()
            else QtGui.QColor(16, 185, 129, 44)
        )
        return QtGui.QBrush(color)

    def _default_row_brush(self, row: int) -> QtGui.QBrush:
        if 0 <= row < len(self._entries):
            conf = self._entries[row].confidence
            if self._entries[row].review_note or (
                conf is not None and conf < LOW_CONFIDENCE_HIGHLIGHT_THRESHOLD
            ):
                return self._low_conf_brush
        return QtGui.QBrush()

    def _apply_row_background(self, row: int, brush: QtGui.QBrush) -> None:
        if not (0 <= row < self.table.rowCount()):
            return
        editing_row = -1
        if self.table.state() == QtWidgets.QAbstractItemView.State.EditingState:
            cur = self.table.currentIndex()
            if cur.isValid():
                editing_row = cur.row()

        prev_pop = self._populating
        self._populating = True
        prev_sig = self.table.blockSignals(True)
        try:
            for col in range(self.table.columnCount()):
                if row == editing_row and col == self.COL_TEXT:
                    continue
                item = self.table.item(row, col)
                if item is not None:
                    item.setBackground(brush)
        finally:
            self.table.blockSignals(prev_sig)
            self._populating = prev_pop

    def active_playback_rows(self) -> tuple[int, ...]:
        return self._active_playback_rows

    def scroll_to_row(self, row: int) -> None:
        if not (0 <= row < self.table.rowCount()):
            return
        item = self.table.item(row, self.COL_INDEX)
        if item is None:
            return
        hbar = self.table.horizontalScrollBar()
        prev_h = hbar.value() if hbar is not None else 0
        self.table.scrollToItem(item, QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter)
        if hbar is not None and hbar.value() != prev_h:
            hbar.setValue(prev_h)

    def set_active_playback_rows(
        self,
        rows: Sequence[int],
        scroll_to_row: int | None = None,
    ) -> None:
        row_count = self.table.rowCount()
        valid_rows = tuple(sorted({int(r) for r in rows if 0 <= int(r) < row_count}))
        if valid_rows != self._active_playback_rows:
            prev_set = set(self._active_playback_rows)
            next_set = set(valid_rows)
            active_brush = self._active_playback_brush()
            for row in self._active_playback_rows:
                if row not in next_set:
                    self._apply_row_background(row, self._default_row_brush(row))
            for row in valid_rows:
                if row not in prev_set:
                    self._apply_row_background(row, active_brush)
            self._active_playback_rows = valid_rows

        if (
            scroll_to_row is not None
            and 0 <= scroll_to_row < row_count
            and self.table.state() != QtWidgets.QAbstractItemView.State.EditingState
        ):
            self.scroll_to_row(scroll_to_row)

    def clear_active_playback_rows(self) -> None:
        if not self._active_playback_rows:
            return
        prev_rows = self._active_playback_rows
        self._active_playback_rows = ()
        for row in prev_rows:
            self._apply_row_background(row, self._default_row_brush(row))

    def set_import_enabled(self, enabled: bool) -> None:
        self.btn_import.setEnabled(bool(enabled))

    def set_pending_review(self, entries: Sequence[SubtitleEntry]) -> None:
        self._pending = sorted(entries, key=lambda e: e.start_sec)
        self.btn_review.setText(f"待核对 ({len(self._pending)})")
        self.btn_review.setVisible(bool(self._pending))

    def _review_dialog(self) -> None:
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("待核对的字幕候选")
        dialog.resize(560, 340)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(QtWidgets.QLabel("点击跳帧核对。勾选并加入后，这些条目才会参与导出。"))
        rows = QtWidgets.QListWidget()
        layout.addWidget(rows)
        for entry in self._pending:
            text = entry.text.replace("\n", " / ")
            item = QtWidgets.QListWidgetItem(
                f"{format_srt_timestamp(entry.start_sec)}　{entry.role.label}　"
                f"{entry.confidence:.1%}　{text}", rows
            )
            item.setToolTip(entry.review_note)
            item.setCheckState(QtCore.Qt.CheckState.Unchecked)
        def seek(item):
            entry = self._pending[rows.row(item)]
            self.seekRequested.emit((entry.start_sec + entry.end_sec) / 2)
        rows.itemClicked.connect(seek)
        buttons = QtWidgets.QDialogButtonBox()
        buttons.addButton("加入选中字幕", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            selected = {
                i for i in range(rows.count())
                if rows.item(i).checkState() == QtCore.Qt.CheckState.Checked
            }
            self._restore_candidates(selected)
        dialog.deleteLater()

    def _restore_candidates(self, selected: set[int]) -> None:
        if not selected:
            return
        self._entries.extend(e for i, e in enumerate(self._pending) if i in selected)
        self._entries.sort(key=lambda e: (e.start_sec, e.end_sec, e.role.value))
        self.set_pending_review([e for i, e in enumerate(self._pending) if i not in selected])
        self._refresh_table()
        self.candidatesRestored.emit()

    def clear(self) -> None:
        self.set_pending_review([])
        self._entries.clear()
        self._refresh_table()

    def set_entries(self, entries: list[SubtitleEntry]) -> None:
        self.set_pending_review([])
        self._entries = list(entries)
        self._refresh_table()

    def append_live_entry(self, entry: SubtitleEntry) -> None:
        self._entries.append(entry)
        self._update_index_column_width()
        row = len(self._entries) - 1
        fm = self.table.fontMetrics()
        base_h = self._base_row_height(fm)
        two_line_h = self._two_line_row_height(fm)
        cjk_w = max(1, fm.horizontalAdvance("汉"))
        text_col_w = self._text_col_width()

        prev_pop = self._populating
        self._populating = True
        prev_sig = self.table.blockSignals(True)
        try:
            self.table.insertRow(row)
            self._populate_row_items(row, entry)
            row_h = self._compute_row_height(
                entry.text, fm, base_h, two_line_h, cjk_w, text_col_w
            )
            if row_h != base_h:
                self.table.setRowHeight(row, row_h)
        finally:
            self.table.blockSignals(prev_sig)
            self._populating = prev_pop
        self._update_summary()

    def entries(self) -> list[SubtitleEntry]:
        return list(self._entries)

    def _refresh_table(self) -> None:
        self._active_playback_rows = ()
        self._update_index_column_width()
        fm = self.table.fontMetrics()
        base_h = self._base_row_height(fm)
        two_line_h = self._two_line_row_height(fm)
        cjk_w = max(1, fm.horizontalAdvance("汉"))
        text_col_w = self._text_col_width()

        sel_model = self.table.selectionModel()
        prev_pop = self._populating
        self._populating = True
        prev_updates = self.table.updatesEnabled()
        self.table.setUpdatesEnabled(False)
        prev_sig = self.table.blockSignals(True)
        prev_sel_sig = sel_model.blockSignals(True) if sel_model is not None else False
        try:
            self.table.setRowCount(0)
            self.table.verticalHeader().setDefaultSectionSize(base_h)
            total = len(self._entries)
            if total > 0:
                self.table.setRowCount(total)
                for row, entry in enumerate(self._entries):
                    self._populate_row_items(row, entry)
                    row_h = self._compute_row_height(
                        entry.text, fm, base_h, two_line_h, cjk_w, text_col_w
                    )
                    if row_h != base_h:
                        self.table.setRowHeight(row, row_h)
        finally:
            if sel_model is not None:
                sel_model.blockSignals(prev_sel_sig)
            self.table.blockSignals(prev_sig)
            self.table.setUpdatesEnabled(prev_updates)
            self._populating = prev_pop
        self._update_summary()

    def _update_summary(self) -> None:
        count = len(self._entries)
        self.lbl_count.setText(f"共 {count} 条（点击跳帧，双击改字）")
        self.lbl_count.setToolTip(f"共 {count} 条字幕（点击跳帧，双击字幕内容可改字）")
        self.btn_export.setEnabled(count > 0)
        self._on_selection_changed()
        self.entriesChanged.emit(count)

    def _on_selection_changed(self) -> None:
        sel_model = self.table.selectionModel()
        has_sel = bool(sel_model is not None and sel_model.selectedRows())
        self.btn_delete.setEnabled(has_sel)

    def _on_cell_clicked(self, row: int, column: int) -> None:
        del column
        if 0 <= row < len(self._entries):
            entry = self._entries[row]
            target_t = (entry.start_sec + entry.end_sec) * 0.5
            self.seekRequested.emit(target_t)

    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._populating or item.column() != self.COL_TEXT:
            return
        row = item.row()
        if 0 <= row < len(self._entries):
            text = item.text().strip()
            self._entries[row].text = text
            item.setToolTip(text)
            fm = self.table.fontMetrics()
            base_h = self._base_row_height(fm)
            two_line_h = self._two_line_row_height(fm)
            cjk_w = max(1, fm.horizontalAdvance("汉"))
            row_h = self._compute_row_height(
                text, fm, base_h, two_line_h, cjk_w, self._text_col_width()
            )
            self.table.setRowHeight(row, row_h)
            expected_brush = (
                self._active_playback_brush()
                if row in self._active_playback_rows
                else self._default_row_brush(row)
            )
            if item.background() != expected_brush:
                self._apply_row_background(row, expected_brush)
            self.entryEdited.emit(row)

    def delete_selected(self) -> None:
        if self.table.state() == QtWidgets.QAbstractItemView.State.EditingState:
            return
        sel_model = self.table.selectionModel()
        if sel_model is None:
            return
        selected = sorted({idx.row() for idx in sel_model.selectedRows()}, reverse=True)
        if not selected:
            return
        if len(selected) >= len(self._entries):
            self.clear()
            return

        self.clear_active_playback_rows()
        selected_set = set(selected)
        self._entries = [e for i, e in enumerate(self._entries) if i not in selected_set]

        ranges: list[tuple[int, int]] = []
        range_end = prev = selected[0]
        for row in selected[1:]:
            if row == prev - 1:
                prev = row
            else:
                ranges.append((prev, range_end - prev + 1))
                range_end = prev = row
        ranges.append((prev, range_end - prev + 1))

        prev_pop = self._populating
        self._populating = True
        prev_updates = self.table.updatesEnabled()
        self.table.setUpdatesEnabled(False)
        prev_sig = self.table.blockSignals(True)
        prev_sel_sig = sel_model.blockSignals(True)
        try:
            model = self.table.model()
            for start_row, count in ranges:
                model.removeRows(start_row, count)
            min_deleted = selected[-1]
            for r in range(min_deleted, self.table.rowCount()):
                idx_item = self.table.item(r, self.COL_INDEX)
                if idx_item is not None:
                    idx_item.setText(str(r + 1))
            sel_model.clearSelection()
            self._update_index_column_width()
        finally:
            sel_model.blockSignals(prev_sel_sig)
            self.table.blockSignals(prev_sig)
            self.table.setUpdatesEnabled(prev_updates)
            self._populating = prev_pop
        self._update_summary()
