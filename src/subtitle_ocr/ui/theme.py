"""Video-editor inspired dark/light QSS themes and system color-scheme helper."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

DARK_QSS = """
QMainWindow, QDialog {
    background-color: #16181D;
    color: #E5E7EB;
}
QWidget {
    color: #E5E7EB;
    font-family: "PingFang SC", "Microsoft YaHei UI", "Helvetica Neue", sans-serif;
    font-size: 13px;
}
QToolBar {
    background-color: #1D2027;
    border-bottom: 1px solid #2D323D;
    spacing: 6px;
    padding: 4px 8px;
}
QStatusBar {
    background-color: #1D2027;
    border-top: 1px solid #2D323D;
    color: #9CA3AF;
}
QLabel#ffmpegAlertBadge {
    color: #F87171;
    font-weight: 600;
    padding-right: 8px;
}
QGroupBox {
    background-color: #1D2027;
    border: 1px solid #2D323D;
    border-radius: 8px;
    margin-top: 8px;
    padding-top: 8px;
}
QFrame#panelCard {
    background-color: #1D2027;
    border: 1px solid #2D323D;
    border-radius: 8px;
}
QFrame#cardDivider {
    background-color: #2A2E39;
    border: none;
}
QLabel#stageLabel {
    color: #9CA3AF;
    font-size: 12px;
}
QLabel#progressPctLabel {
    font-family: "Menlo", "Consolas", "Monaco", "Courier New", monospace;
    font-size: 12px;
    color: #9CA3AF;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #9CA3AF;
    font-weight: 600;
}
QPushButton {
    background-color: #272B34;
    border: 1px solid #373D4A;
    border-radius: 6px;
    padding: 5px 12px;
    color: #E5E7EB;
}
QPushButton:hover {
    background-color: #313642;
    border-color: #4B5563;
}
QPushButton:pressed {
    background-color: #1F232B;
}
QPushButton:disabled {
    background-color: #1F2228;
    color: #6B7280;
    border-color: #282C34;
}
QPushButton#primaryBtn {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #3B82F6;
}
QPushButton#primaryBtn:disabled {
    background-color: #1E3A5F;
    border-color: #1E3A5F;
    color: #93C5FD;
}
QPushButton#dangerBtn {
    background-color: #991B1B;
    border-color: #DC2626;
    color: #FFFFFF;
}
QPushButton#dangerBtn:hover {
    background-color: #B91C1C;
}
QWidget#roiToolbar QPushButton {
    padding: 5px 9px;
}
QPushButton#mainRoiBtn:checked {
    background-color: rgba(59, 130, 246, 0.25);
    border-color: #3B82F6;
    color: #93C5FD;
    font-weight: 600;
}
QPushButton#topRoiBtn:checked {
    background-color: rgba(245, 158, 11, 0.25);
    border-color: #F59E0B;
    color: #FCD34D;
    font-weight: 600;
}
QPushButton#subtitleOverlayBtn:checked {
    background-color: rgba(16, 185, 129, 0.25);
    border-color: #10B981;
    color: #6EE7B7;
    font-weight: 600;
}
QPushButton#autoDetectRoiBtn {
    background-color: rgba(14, 165, 233, 0.22);
    border: 1px solid #38BDF8;
    color: #BAE6FD;
    font-weight: 600;
}
QPushButton#autoDetectRoiBtn:hover {
    background-color: rgba(14, 165, 233, 0.36);
    border-color: #7DD3FC;
    color: #F0F9FF;
}
QPushButton#autoDetectRoiBtn:pressed {
    background-color: rgba(2, 132, 199, 0.45);
    border-color: #38BDF8;
    color: #FFFFFF;
}
QPushButton#autoDetectRoiBtn:disabled {
    background-color: #1F2228;
    border-color: #282C34;
    color: #6B7280;
    font-weight: 500;
}
QPushButton#autoDetectRoiBtn[detecting="true"]:disabled {
    background-color: rgba(14, 165, 233, 0.16);
    border-color: #0284C7;
    color: #7DD3FC;
    font-weight: 600;
}
QPushButton#muteBtn:checked {
    background-color: rgba(239, 68, 68, 0.22);
    border-color: #EF4444;
    color: #FCA5A5;
    font-weight: 600;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QTimeEdit, QComboBox {
    background-color: #14161B;
    border: 1px solid #323744;
    border-radius: 5px;
    padding: 4px 8px;
    color: #E5E7EB;
    selection-background-color: #2563EB;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTimeEdit:focus, QComboBox:focus {
    border-color: #3B82F6;
}
QLabel#timecodeLabel {
    font-family: "Menlo", "Consolas", "Monaco", "Courier New", monospace;
    font-size: 13px;
}
QTimeEdit {
    font-family: "Menlo", "Consolas", "Monaco", "Courier New", monospace;
}
QTabWidget::pane {
    border: 1px solid #2D323D;
    background-color: #1D2027;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #16181D;
    border: 1px solid #2D323D;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 14px;
    margin-right: 2px;
    color: #9CA3AF;
}
QTabBar::tab:selected {
    background-color: #1D2027;
    color: #F9FAFB;
    font-weight: 600;
}
QTableWidget, QHeaderView::section {
    background-color: #181B21;
    alternate-background-color: #1D2027;
    gridline-color: #2A2E39;
    border: none;
}
QHeaderView::section {
    background-color: #232730;
    padding: 6px 8px;
    border-bottom: 1px solid #323744;
    border-right: 1px solid #2A2E39;
    font-weight: 600;
    color: #D1D5DB;
}
QTableWidget::item:selected {
    background-color: rgba(59, 130, 246, 0.30);
    color: #FFFFFF;
}
QTableWidget#subtitleTable QHeaderView::section {
    padding: 5px 3px;
    font-size: 12px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #2D323D;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #F9FAFB;
    border: 2px solid #3B82F6;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
QProgressBar {
    background-color: #14161B;
    border: 1px solid #2D323D;
    border-radius: 5px;
    text-align: center;
    height: 18px;
    color: #E5E7EB;
}
QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 4px;
}
QProgressBar#ocrProgressBar {
    background-color: #14161B;
    border: none;
    border-radius: 4px;
}
QProgressBar#ocrProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 4px;
}
QSplitter::handle {
    background-color: transparent;
}
QGraphicsView {
    background-color: #0D0F13;
    border: 1px solid #2A2E39;
    border-radius: 6px;
}
QPushButton#updateBadgeBtn {
    background-color: rgba(16, 185, 129, 0.20);
    border: 1px solid #10B981;
    border-radius: 12px;
    padding: 3px 10px;
    color: #6EE7B7;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#updateBadgeBtn:hover {
    background-color: rgba(16, 185, 129, 0.32);
    border-color: #34D399;
    color: #A7F3D0;
}
QPushButton#updateBadgeBtn:pressed {
    background-color: rgba(16, 185, 129, 0.40);
}
QTextBrowser#updateNotesBrowser {
    background-color: #14161B;
    border: 1px solid #323744;
    border-radius: 6px;
    padding: 8px;
    color: #E5E7EB;
    selection-background-color: #2563EB;
}
"""

LIGHT_QSS = """
QMainWindow, QDialog {
    background-color: #F3F4F6;
    color: #111827;
}
QWidget {
    color: #111827;
    font-family: "PingFang SC", "Microsoft YaHei UI", "Helvetica Neue", sans-serif;
    font-size: 13px;
}
QToolBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #E5E7EB;
    spacing: 6px;
    padding: 4px 8px;
}
QStatusBar {
    background-color: #FFFFFF;
    border-top: 1px solid #E5E7EB;
    color: #4B5563;
}
QLabel#ffmpegAlertBadge {
    color: #DC2626;
    font-weight: 600;
    padding-right: 8px;
}
QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 8px;
    margin-top: 8px;
    padding-top: 8px;
}
QFrame#panelCard {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 8px;
}
QFrame#cardDivider {
    background-color: #E5E7EB;
    border: none;
}
QLabel#stageLabel {
    color: #4B5563;
    font-size: 12px;
}
QLabel#progressPctLabel {
    font-family: "Menlo", "Consolas", "Monaco", "Courier New", monospace;
    font-size: 12px;
    color: #4B5563;
}
QPushButton {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 5px 12px;
    color: #111827;
}
QPushButton:hover {
    background-color: #F9FAFB;
    border-color: #9CA3AF;
}
QPushButton:disabled {
    background-color: #F3F4F6;
    color: #9CA3AF;
}
QPushButton#primaryBtn {
    background-color: #2563EB;
    border-color: #1D4ED8;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #1D4ED8;
}
QPushButton#dangerBtn {
    background-color: #DC2626;
    border-color: #B91C1C;
    color: #FFFFFF;
}
QWidget#roiToolbar QPushButton {
    padding: 5px 9px;
}
QPushButton#mainRoiBtn:checked {
    background-color: #DBEAFE;
    border-color: #2563EB;
    color: #1D4ED8;
    font-weight: 600;
}
QPushButton#topRoiBtn:checked {
    background-color: #FEF3C7;
    border-color: #D97706;
    color: #B45309;
    font-weight: 600;
}
QPushButton#subtitleOverlayBtn:checked {
    background-color: #D1FAE5;
    border-color: #059669;
    color: #047857;
    font-weight: 600;
}
QPushButton#autoDetectRoiBtn {
    background-color: #E0F2FE;
    border: 1px solid #0284C7;
    color: #0369A1;
    font-weight: 600;
}
QPushButton#autoDetectRoiBtn:hover {
    background-color: #BAE6FD;
    border-color: #0369A1;
    color: #0C4A6E;
}
QPushButton#autoDetectRoiBtn:pressed {
    background-color: #7DD3FC;
    border-color: #0369A1;
    color: #0C4A6E;
}
QPushButton#autoDetectRoiBtn:disabled {
    background-color: #F3F4F6;
    border-color: #D1D5DB;
    color: #9CA3AF;
    font-weight: 500;
}
QPushButton#autoDetectRoiBtn[detecting="true"]:disabled {
    background-color: #E0F2FE;
    border-color: #38BDF8;
    color: #0284C7;
    font-weight: 600;
}
QPushButton#muteBtn:checked {
    background-color: #FEE2E2;
    border-color: #DC2626;
    color: #B91C1C;
    font-weight: 600;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QTimeEdit, QComboBox {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 5px;
    padding: 4px 8px;
    color: #111827;
}
QLabel#timecodeLabel {
    font-family: "Menlo", "Consolas", "Monaco", "Courier New", monospace;
    font-size: 13px;
}
QTimeEdit {
    font-family: "Menlo", "Consolas", "Monaco", "Courier New", monospace;
}
QTabWidget::pane {
    border: 1px solid #D1D5DB;
    background-color: #FFFFFF;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #E5E7EB;
    border: 1px solid #D1D5DB;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 14px;
    margin-right: 2px;
    color: #4B5563;
}
QTabBar::tab:selected {
    background-color: #FFFFFF;
    color: #111827;
    font-weight: 600;
}
QTableWidget {
    background-color: #FFFFFF;
    alternate-background-color: #F9FAFB;
    gridline-color: #E5E7EB;
    border: none;
}
QHeaderView::section {
    background-color: #F3F4F6;
    padding: 6px 8px;
    border-bottom: 1px solid #D1D5DB;
    border-right: 1px solid #E5E7EB;
    font-weight: 600;
    color: #374151;
}
QTableWidget::item:selected {
    background-color: #DBEAFE;
    color: #111827;
}
QTableWidget#subtitleTable QHeaderView::section {
    padding: 5px 3px;
    font-size: 12px;
}
QProgressBar {
    background-color: #E5E7EB;
    border: 1px solid #D1D5DB;
    border-radius: 5px;
    text-align: center;
    height: 18px;
    color: #111827;
}
QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 4px;
}
QProgressBar#ocrProgressBar {
    background-color: #E5E7EB;
    border: none;
    border-radius: 4px;
}
QProgressBar#ocrProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 4px;
}
QSplitter::handle {
    background-color: transparent;
}
QGraphicsView {
    background-color: #111827;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
}
QPushButton#updateBadgeBtn {
    background-color: #D1FAE5;
    border: 1px solid #059669;
    border-radius: 12px;
    padding: 3px 10px;
    color: #047857;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#updateBadgeBtn:hover {
    background-color: #A7F3D0;
    border-color: #047857;
    color: #065F46;
}
QPushButton#updateBadgeBtn:pressed {
    background-color: #6EE7B7;
}
QTextBrowser#updateNotesBrowser {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 8px;
    color: #111827;
}
"""


def resolve_effective_dark(app: QtWidgets.QApplication, mode: str) -> bool:
    if mode == "dark":
        return True
    if mode == "light":
        return False
    hints = app.styleHints()
    if hasattr(hints, "colorScheme"):
        return hints.colorScheme() == QtCore.Qt.ColorScheme.Dark
    palette = app.palette()
    return palette.color(QtGui.QPalette.ColorRole.Window).lightness() < 128


def is_dark_theme_active(app: QtWidgets.QApplication | None = None) -> bool:
    inst = app or QtWidgets.QApplication.instance()
    if isinstance(inst, QtWidgets.QApplication):
        prop = inst.property("subtitleOcrDarkTheme")
        if isinstance(prop, bool):
            return prop
        return resolve_effective_dark(inst, "system")
    return True


def apply_theme(app: QtWidgets.QApplication, mode: str = "dark") -> None:
    app.setStyle("Fusion")
    is_dark = resolve_effective_dark(app, mode)
    app.setProperty("subtitleOcrDarkTheme", is_dark)
    app.setStyleSheet(DARK_QSS if is_dark else LIGHT_QSS)
