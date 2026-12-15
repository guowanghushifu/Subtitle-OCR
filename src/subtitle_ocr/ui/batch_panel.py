"""Batch video queue management panel."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..constants import VIDEO_EXTENSIONS
from ..models import BatchItem, BatchItemStatus


def _is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


class BatchQueuePanel(QtWidgets.QWidget):
    """Multi-video batch queue supporting drag-drop, shared/per-item ROI, and SRT auto-export."""

    startBatchRequested = QtCore.Signal()
    cancelBatchRequested = QtCore.Signal()
    openItemRequested = QtCore.Signal(int)
    assignCurrentRoiRequested = QtCore.Signal(int)
    queueCountChanged = QtCore.Signal(int)
    directorySelected = QtCore.Signal(str)

    COL_NAME = 0
    COL_STATUS = 1
    COL_PROGRESS = 2
    COL_OUTPUT = 3

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._items: list[BatchItem] = []
        self._running = False
        self._initial_dir_provider: Callable[[], str] | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        top_bar = QtWidgets.QHBoxLayout()
        self.btn_add = QtWidgets.QPushButton("添加视频...")
        self.btn_remove = QtWidgets.QPushButton("移除选中")
        self.btn_clear = QtWidgets.QPushButton("清空")
        self.btn_remove.setEnabled(False)
        self.btn_clear.setEnabled(False)
        top_bar.addWidget(self.btn_add)
        top_bar.addWidget(self.btn_remove)
        top_bar.addWidget(self.btn_clear)
        top_bar.addStretch(1)
        layout.addLayout(top_bar)

        roi_opt = QtWidgets.QHBoxLayout()
        self.chk_shared_roi = QtWidgets.QCheckBox("所有视频共用当前字幕框比例")
        self.chk_shared_roi.setChecked(False)
        self.chk_shared_roi.setToolTip("默认优先使用独立框、该片已保存的框，其余逐片自动检测主字幕")
        self.btn_assign_roi = QtWidgets.QPushButton("保存当前框选给选中项")
        self.btn_assign_roi.setEnabled(False)
        self.btn_assign_roi.setToolTip("关闭共用框选后，可为单个视频绑定独立字幕框")
        roi_opt.addWidget(self.chk_shared_roi)
        roi_opt.addStretch(1)
        roi_opt.addWidget(self.btn_assign_roi)
        layout.addLayout(roi_opt)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["视频文件", "状态", "进度", "输出 SRT"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(self.COL_NAME, QtWidgets.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(self.COL_STATUS, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_PROGRESS, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_OUTPUT, QtWidgets.QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self.table, stretch=1)

        hint = QtWidgets.QLabel("提示：支持拖入多个视频；双击队列行可在主画面预览与校对结果")
        hint.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        layout.addWidget(hint)

        bottom = QtWidgets.QHBoxLayout()
        self.lbl_summary = QtWidgets.QLabel("队列为空")
        self.btn_start = QtWidgets.QPushButton("开始批量识别")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_start.setEnabled(False)
        self.btn_cancel = QtWidgets.QPushButton("取消队列")
        self.btn_cancel.setObjectName("dangerBtn")
        self.btn_cancel.setEnabled(False)
        bottom.addWidget(self.lbl_summary, stretch=1)
        bottom.addWidget(self.btn_cancel)
        bottom.addWidget(self.btn_start)
        layout.addLayout(bottom)

        self.btn_add.clicked.connect(self._on_add_clicked)
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_clear.clicked.connect(self.clear_all)
        self.btn_assign_roi.clicked.connect(self._on_assign_roi_clicked)
        self.chk_shared_roi.toggled.connect(lambda _: self._update_controls())
        self.table.itemSelectionChanged.connect(lambda: self._update_controls())
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.btn_start.clicked.connect(self.startBatchRequested)
        self.btn_cancel.clicked.connect(self.cancelBatchRequested)

    def use_shared_rois(self) -> bool:
        return self.chk_shared_roi.isChecked()

    def items(self) -> list[BatchItem]:
        return list(self._items)

    def item_at(self, index: int) -> BatchItem | None:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def set_running(self, running: bool) -> None:
        self._running = running
        self._update_controls()

    def set_initial_dir_provider(self, provider: Callable[[], str] | None) -> None:
        self._initial_dir_provider = provider

    def add_videos(self, paths: list[Path]) -> int:
        existing = {item.video_path.resolve() for item in self._items}
        added = 0
        for raw in paths:
            p = raw.resolve()
            if not _is_video_file(p) or p in existing:
                continue
            existing.add(p)
            self._items.append(
                BatchItem(
                    video_path=p,
                    output_srt_path=p.with_suffix(".srt"),
                )
            )
            added += 1

        if added:
            self._refresh_table()
        return added

    def remove_selected(self) -> None:
        if self._running:
            return
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()}, reverse=True)
        for row in rows:
            if 0 <= row < len(self._items):
                self._items.pop(row)
        self._refresh_table()

    def clear_all(self) -> None:
        if self._running:
            return
        self._items.clear()
        self._refresh_table()

    def update_item_state(
        self,
        index: int,
        status: BatchItemStatus,
        progress: float,
        error_message: str = "",
    ) -> None:
        if not (0 <= index < len(self._items)):
            return
        item = self._items[index]
        item.status = status
        item.progress = progress
        item.error_message = error_message

        output = self.table.item(index, self.COL_OUTPUT)
        if output is not None:
            output.setText(item.output_srt_path.name)
            output.setToolTip(str(item.output_srt_path))
        status_item = self.table.item(index, self.COL_STATUS)
        prog_item = self.table.item(index, self.COL_PROGRESS)
        if status_item is not None:
            status_item.setText(status.label)
            status_item.setToolTip(error_message)
        if prog_item is not None:
            prog_item.setText(f"{int(round(progress * 100))}%")
        self._update_summary()

    def _refresh_table(self) -> None:
        self.table.setRowCount(0)
        for row, item in enumerate(self._items):
            self.table.insertRow(row)
            name_str = item.video_path.name
            if item.custom_rois is not None:
                name_str += " [独立框]"
            name_it = QtWidgets.QTableWidgetItem(name_str)
            name_it.setToolTip(str(item.video_path))
            status_it = QtWidgets.QTableWidgetItem(item.status.label)
            status_it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            if item.error_message:
                status_it.setToolTip(item.error_message)
            prog_it = QtWidgets.QTableWidgetItem(f"{int(round(item.progress * 100))}%")
            prog_it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            out_it = QtWidgets.QTableWidgetItem(item.output_srt_path.name)
            out_it.setToolTip(str(item.output_srt_path))

            self.table.setItem(row, self.COL_NAME, name_it)
            self.table.setItem(row, self.COL_STATUS, status_it)
            self.table.setItem(row, self.COL_PROGRESS, prog_it)
            self.table.setItem(row, self.COL_OUTPUT, out_it)

        self._update_summary()
        self._update_controls()
        self.queueCountChanged.emit(len(self._items))

    def refresh_row_labels(self) -> None:
        for row, item in enumerate(self._items):
            name_it = self.table.item(row, self.COL_NAME)
            if name_it is not None:
                text = item.video_path.name + (" [独立框]" if item.custom_rois is not None else "")
                name_it.setText(text)

    def _update_summary(self) -> None:
        total = len(self._items)
        if total == 0:
            self.lbl_summary.setText("队列为空")
            return
        done = sum(1 for x in self._items if x.status == BatchItemStatus.DONE)
        failed = sum(1 for x in self._items if x.status == BatchItemStatus.FAILED)
        self.lbl_summary.setText(f"共 {total} 个 | 已完成 {done} | 失败 {failed}")

    def _update_controls(self) -> None:
        has_items = len(self._items) > 0
        sel_rows = [idx.row() for idx in self.table.selectionModel().selectedRows()]
        self.btn_add.setEnabled(not self._running)
        self.btn_remove.setEnabled(not self._running and bool(sel_rows))
        self.btn_clear.setEnabled(not self._running and has_items)
        self.chk_shared_roi.setEnabled(not self._running)
        self.btn_assign_roi.setEnabled(
            not self._running and not self.chk_shared_roi.isChecked() and len(sel_rows) == 1
        )
        self.btn_start.setEnabled(not self._running and has_items)
        self.btn_cancel.setEnabled(self._running)

    def _on_add_clicked(self) -> None:
        exts = " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)
        start_dir = self._initial_dir_provider() if self._initial_dir_provider is not None else ""
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "添加视频到批量队列",
            start_dir,
            f"视频文件 ({exts});;所有文件 (*)",
        )
        if files:
            chosen = [Path(f) for f in files]
            self.directorySelected.emit(str(chosen[0].parent))
            self.add_videos(chosen)

    def _on_assign_roi_clicked(self) -> None:
        rows = [idx.row() for idx in self.table.selectionModel().selectedRows()]
        if len(rows) == 1:
            self.assignCurrentRoiRequested.emit(rows[0])

    def _on_double_click(self, row: int, column: int) -> None:
        del column
        if 0 <= row < len(self._items):
            self.openItemRequested.emit(row)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if self.add_videos(paths) > 0:
            event.acceptProposedAction()
