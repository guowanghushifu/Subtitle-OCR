"""Background update check controller and release notes dialog."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from ..constants import APP_VERSION
from ..core.updater import (
    ReleaseAsset,
    ReleaseInfo,
    UpdateCheckResult,
    UpdateStatus,
    check_for_updates,
    format_asset_size,
    format_published_date,
    normalize_version,
    select_platform_asset,
)


class UpdateCheckController(QtCore.QObject):
    """Runs GitHub Release update checks in a daemon thread and emits results on the UI thread."""

    _rawResultReady = QtCore.Signal(object, bool, int)
    checkCompleted = QtCore.Signal(object, bool)  # (UpdateCheckResult, is_manual)

    def __init__(
        self,
        check_fn: Callable[..., UpdateCheckResult] | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._check_fn: Callable[..., UpdateCheckResult] = check_fn or check_for_updates
        self._lock = threading.Lock()
        self._in_flight = False
        self._cancelled = False
        self._generation = 0
        self._rawResultReady.connect(
            self._dispatch_result,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )

    def is_checking(self) -> bool:
        with self._lock:
            return self._in_flight

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._generation += 1
            self._in_flight = False

    def start_check(
        self,
        current_version: str = APP_VERSION,
        *,
        etag: str = "",
        cached_release: dict[str, Any] | ReleaseInfo | None = None,
        manual: bool = False,
    ) -> bool:
        """Start an asynchronous update check; returns False if one is already running."""
        with self._lock:
            if self._in_flight:
                return False
            self._cancelled = False
            self._generation += 1
            gen = self._generation
            self._in_flight = True

        effective_etag = "" if manual else etag
        effective_cache = None if manual else cached_release

        def _worker() -> None:
            try:
                result = self._check_fn(
                    current_version=current_version,
                    etag=effective_etag,
                    cached_release=effective_cache,
                )
            except Exception as exc:
                norm_ver = normalize_version(current_version) or normalize_version(APP_VERSION)
                result = UpdateCheckResult(
                    status=UpdateStatus.ERROR,
                    current_version=norm_ver,
                    error_message=f"检查更新失败：{exc}",
                    checked_at=time.time(),
                )

            with self._lock:
                cancelled = self._cancelled or gen != self._generation
                if cancelled and gen == self._generation:
                    self._in_flight = False

            if not cancelled:
                try:
                    self._rawResultReady.emit(result, manual, gen)
                except RuntimeError:
                    with self._lock:
                        if gen == self._generation:
                            self._in_flight = False

        thread = threading.Thread(
            target=_worker,
            name="SubtitleOCR-UpdateCheck",
            daemon=True,
        )
        thread.start()
        return True

    @QtCore.Slot(object, bool, int)
    def _dispatch_result(self, result: UpdateCheckResult, manual: bool, gen: int) -> None:
        with self._lock:
            if gen != self._generation or self._cancelled:
                if gen == self._generation:
                    self._in_flight = False
                return
            self._in_flight = False
        self.checkCompleted.emit(result, manual)


class UpdateDialog(QtWidgets.QDialog):
    """Displays release summary, Markdown changelog, and browser download actions."""

    def __init__(
        self,
        release: ReleaseInfo,
        current_version: str = APP_VERSION,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.release = release
        self.current_version = normalize_version(current_version) or normalize_version(APP_VERSION)
        self.matched_asset: ReleaseAsset | None = select_platform_asset(release)
        self.ignored_requested = False

        self.setWindowTitle("发现新版本")
        self.setMinimumSize(540, 420)
        self.btn_download: QtWidgets.QPushButton | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(12)

        header_card = QtWidgets.QFrame(self)
        header_card.setObjectName("panelCard")
        header_layout = QtWidgets.QVBoxLayout(header_card)
        header_layout.setContentsMargins(14, 12, 14, 12)
        header_layout.setSpacing(6)

        self.lbl_title = QtWidgets.QLabel(f"SubtitleOCR v{self.release.version} 已发布")
        title_font = self.lbl_title.font()
        title_font.setPointSize(max(14, title_font.pointSize() + 2))
        title_font.setBold(True)
        self.lbl_title.setFont(title_font)
        header_layout.addWidget(self.lbl_title)

        ver_parts = [f"当前版本：v{self.current_version}  →  最新版本：v{self.release.version}"]
        published = format_published_date(self.release.published_at)
        if published:
            ver_parts.append(f"发布日期：{published}")
        self.lbl_version_meta = QtWidgets.QLabel("    ·    ".join(ver_parts))
        self.lbl_version_meta.setObjectName("stageLabel")
        header_layout.addWidget(self.lbl_version_meta)

        if self.matched_asset is not None:
            size_str = format_asset_size(self.matched_asset.size_bytes)
            asset_text = f"适用安装包：{self.matched_asset.name}"
            if size_str:
                asset_text += f"（{size_str}）"
            self.lbl_asset = QtWidgets.QLabel(asset_text)
            self.lbl_asset.setWordWrap(True)
            header_layout.addWidget(self.lbl_asset)
        else:
            self.lbl_asset = None

        root.addWidget(header_card)

        notes_label = QtWidgets.QLabel("更新内容：")
        root.addWidget(notes_label)

        self.txt_notes = QtWidgets.QTextBrowser(self)
        self.txt_notes.setObjectName("updateNotesBrowser")
        self.txt_notes.setReadOnly(True)
        self.txt_notes.setOpenExternalLinks(True)
        notes_md = self.release.body.strip()
        if notes_md:
            self.txt_notes.setMarkdown(notes_md)
        else:
            self.txt_notes.setPlainText(
                "本次发布暂未提供详细更新说明，可前往 GitHub Releases 页面查看完整改动与校验文件。"
            )
        root.addWidget(self.txt_notes, stretch=1)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)

        self.btn_ignore = QtWidgets.QPushButton("忽略此版本")
        self.btn_ignore.clicked.connect(self._on_ignore_clicked)
        btn_row.addWidget(self.btn_ignore)

        btn_row.addStretch(1)

        self.btn_later = QtWidgets.QPushButton("稍后提醒")
        self.btn_later.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_later)

        if self.matched_asset is not None:
            self.btn_download = QtWidgets.QPushButton("直接下载安装包")
            self.btn_download.clicked.connect(self._on_download_clicked)
            btn_row.addWidget(self.btn_download)

        self.btn_open_release = QtWidgets.QPushButton("前往发布页")
        self.btn_open_release.setObjectName("primaryBtn")
        self.btn_open_release.setDefault(True)
        self.btn_open_release.clicked.connect(self._on_open_release_clicked)
        btn_row.addWidget(self.btn_open_release)

        root.addLayout(btn_row)

    def _on_ignore_clicked(self) -> None:
        self.ignored_requested = True
        self.accept()

    def _on_download_clicked(self) -> None:
        if self.matched_asset is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.matched_asset.download_url))
        self.accept()

    def _on_open_release_clicked(self) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.release.html_url))
        self.accept()
