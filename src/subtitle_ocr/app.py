"""Qt application bootstrap and theme initialization."""

from __future__ import annotations

import sys

from PySide6 import QtCore, QtGui, QtWidgets

from .config import get_app_icon_path, load_config
from .constants import APP_NAME, APP_ORGANIZATION
from .ui.main_window import MainWindow
from .ui.theme import apply_theme


def run_gui(argv: list[str] | None = None) -> int:
    app = QtWidgets.QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_ORGANIZATION)
    icon_path = get_app_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QtGui.QIcon(str(icon_path)))

    cfg = load_config()
    apply_theme(app, cfg.theme_mode)

    # React to macOS/Windows system appearance changes when theme_mode == "system"
    hints = app.styleHints()
    if hasattr(hints, "colorSchemeChanged"):
        def _on_scheme_changed(_scheme: QtCore.Qt.ColorScheme) -> None:
            latest = load_config()
            if latest.theme_mode == "system":
                apply_theme(app, "system")

        hints.colorSchemeChanged.connect(_on_scheme_changed)

    window = MainWindow(check_ffmpeg_on_start=True, check_updates_on_start=True)
    window.show()
    return app.exec()
