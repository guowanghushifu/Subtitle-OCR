"""Lightweight proofreading subtitle table (jump to frame, edit text, delete)."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..constants import LOW_CONFIDENCE_HIGHLIGHT_THRESHOLD
from ..core.srt import format_srt_timestamp
from ..models import RoiRole, SubtitleEntry


class SubtitleTableWidget(QtWidgets.QWidget):
    """Displays extracted cues with click-to-seek, inline text edit, and delete."""

    seekRequested = QtCore.Signal(float)
    exportRequested = QtCore.Signal()
    entriesChanged = QtCore.Signal(int)
    entryEdited = QtCore.Signal(int)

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
        self._populating = False
        self._role_brushes = {
            role: QtGui.QBrush(QtGui.QColor(role.color_hex)) for role in RoiRole
        }
        self._low_conf_brush = QtGui.QBrush(QtGui.QColor(245, 158, 11, 36))
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header = QtWidgets.QHBoxLayout()
        self.lbl_count = QtWidgets.QLabel("共 0 条字幕（点击跳帧，双击字幕内容可改字）")
        self.btn_delete = QtWidgets.QPushButton("删除选中")
        self.btn_delete.setEnabled(False)
        self.btn_export = QtWidgets.QPushButton("导出 SRT")
        self.btn_export.setObjectName("primaryBtn")
        self.btn_export.setEnabled(False)

        header.addWidget(self.lbl_count, stretch=1)
        header.addWidget(self.btn_delete)
        header.addWidget(self.btn_export)
        layout.addLayout(header)

        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["#", "角色", "开始时间", "结束时间", "字幕内容", "置信度"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
            | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)

        hdr = self.table.horizontalHeader()
        for col in (self.COL_INDEX, self.COL_ROLE, self.COL_START, self.COL_END, self.COL_CONF):
            hdr.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(self.COL_TEXT, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self._apply_column_widths()

        layout.addWidget(self.table, stretch=1)

        self.btn_delete.clicked.connect(self.delete_selected)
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

    def _base_row_height(self, fm: QtGui.QFontMetrics | None = None) -> int:
        metrics = fm or self.table.fontMetrics()
        return max(28, metrics.lineSpacing() + 10)

    def _apply_column_widths(self) -> None:
        fm = self.table.fontMetrics()
        self.table.setColumnWidth(self.COL_INDEX, max(44, fm.horizontalAdvance("9999") + 20))
        self.table.setColumnWidth(self.COL_ROLE, max(72, fm.horizontalAdvance("顶部注释") + 22))
        ts_w = max(106, fm.horizontalAdvance("00:00:00,000") + 22)
        self.table.setColumnWidth(self.COL_START, ts_w)
        self.table.setColumnWidth(self.COL_END, ts_w)
        conf_w = max(60, max(fm.horizontalAdvance("置信度"), fm.horizontalAdvance("100%")) + 22)
        self.table.setColumnWidth(self.COL_CONF, conf_w)
        self.table.verticalHeader().setDefaultSectionSize(self._base_row_height(fm))

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if hasattr(self, "table") and event.type() in (
            QtCore.QEvent.Type.FontChange,
            QtCore.QEvent.Type.StyleChange,
        ):
            self._apply_column_widths()

    def _text_col_width(self) -> int:
        w = self.table.columnWidth(self.COL_TEXT)
        if w <= 120:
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
                w = max(180, vp_w - fixed_sum)
            else:
                w = 240
        return max(120, w - 16)

    @staticmethod
    def _compute_row_height(
        text: str,
        fm: QtGui.QFontMetrics,
        base_h: int,
        cjk_w: int,
        text_col_w: int,
    ) -> int:
        if "\n" not in text and len(text) * cjk_w <= text_col_w:
            return base_h
        rect = fm.boundingRect(
            QtCore.QRect(0, 0, text_col_w, 10000),
            QtCore.Qt.TextFlag.TextWordWrap,
            text,
        )
        return max(base_h, rect.height() + 12)

    def _populate_row_items(self, row: int, entry: SubtitleEntry) -> None:
        idx_item = QtWidgets.QTableWidgetItem(str(row + 1))
        idx_item.setFlags(self._RO_FLAGS)
        idx_item.setTextAlignment(self._CENTER_ALIGN)

        role_item = QtWidgets.QTableWidgetItem(entry.role.label)
        role_item.setFlags(self._RO_FLAGS)
        role_item.setTextAlignment(self._CENTER_ALIGN)
        role_item.setForeground(self._role_brushes[entry.role])

        start_item = QtWidgets.QTableWidgetItem(format_srt_timestamp(entry.start_sec))
        start_item.setFlags(self._RO_FLAGS)
        start_item.setTextAlignment(self._CENTER_ALIGN)

        end_item = QtWidgets.QTableWidgetItem(format_srt_timestamp(entry.end_sec))
        end_item.setFlags(self._RO_FLAGS)
        end_item.setTextAlignment(self._CENTER_ALIGN)

        text_item = QtWidgets.QTableWidgetItem(entry.text)
        text_item.setFlags(self._EDIT_FLAGS)

        conf_item = QtWidgets.QTableWidgetItem(f"{entry.confidence * 100:.0f}%")
        conf_item.setFlags(self._RO_FLAGS)
        conf_item.setTextAlignment(self._CENTER_ALIGN)

        row_items = (idx_item, role_item, start_item, end_item, text_item, conf_item)
        if entry.confidence < LOW_CONFIDENCE_HIGHLIGHT_THRESHOLD:
            for it in row_items:
                it.setBackground(self._low_conf_brush)
            conf_item.setToolTip("低置信度条目，建议点击跳转核对")

        for col, it in enumerate(row_items):
            self.table.setItem(row, col, it)

    def clear(self) -> None:
        self._entries.clear()
        self._refresh_table()

    def set_entries(self, entries: list[SubtitleEntry]) -> None:
        self._entries = list(entries)
        self._refresh_table()

    def append_live_entry(self, entry: SubtitleEntry) -> None:
        self._entries.append(entry)
        row = len(self._entries) - 1
        fm = self.table.fontMetrics()
        base_h = self._base_row_height(fm)
        cjk_w = max(1, fm.horizontalAdvance("汉"))
        text_col_w = self._text_col_width()

        prev_pop = self._populating
        self._populating = True
        prev_sig = self.table.blockSignals(True)
        try:
            self.table.insertRow(row)
            self._populate_row_items(row, entry)
            row_h = self._compute_row_height(entry.text, fm, base_h, cjk_w, text_col_w)
            if row_h != base_h:
                self.table.setRowHeight(row, row_h)
        finally:
            self.table.blockSignals(prev_sig)
            self._populating = prev_pop
        self._update_summary()

    def entries(self) -> list[SubtitleEntry]:
        return list(self._entries)

    def _refresh_table(self) -> None:
        fm = self.table.fontMetrics()
        base_h = self._base_row_height(fm)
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
                    row_h = self._compute_row_height(entry.text, fm, base_h, cjk_w, text_col_w)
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
        self.lbl_count.setText(f"共 {count} 条字幕（点击跳帧，双击字幕内容可改字）")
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
            fm = self.table.fontMetrics()
            base_h = self._base_row_height(fm)
            cjk_w = max(1, fm.horizontalAdvance("汉"))
            row_h = self._compute_row_height(text, fm, base_h, cjk_w, self._text_col_width())
            self.table.setRowHeight(row, row_h)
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
        finally:
            sel_model.blockSignals(prev_sel_sig)
            self.table.blockSignals(prev_sig)
            self.table.setUpdatesEnabled(prev_updates)
            self._populating = prev_pop
        self._update_summary()
