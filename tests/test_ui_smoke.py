"""Headless PySide6 UI smoke tests (QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from subtitle_ocr import __version__  # noqa: E402
from subtitle_ocr.config import AppConfig, get_app_icon_path, load_config  # noqa: E402
from subtitle_ocr.constants import APP_VERSION  # noqa: E402
from subtitle_ocr.models import NormalizedRect, RoiRole, SubtitleEntry, VideoMeta  # noqa: E402
from subtitle_ocr.ui.batch_panel import BatchQueuePanel  # noqa: E402
from subtitle_ocr.ui.main_window import DurationTimeEdit, MainWindow  # noqa: E402
from subtitle_ocr.ui.roi_overlay import RoiOverlayItem  # noqa: E402
from subtitle_ocr.ui.settings_dialog import SettingsDialog  # noqa: E402
from subtitle_ocr.ui.subtitle_table import SubtitleTableWidget  # noqa: E402
from subtitle_ocr.ui.theme import apply_theme  # noqa: E402
from subtitle_ocr.ui.video_player import VideoPlayerWidget  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    inst = QtWidgets.QApplication.instance()
    if inst is None:
        inst = QtWidgets.QApplication(["subtitle-ocr-test"])
    return inst


def test_roi_overlay_normalized_pixel_roundtrip(qapp: QtWidgets.QApplication) -> None:
    del qapp
    scene_size = QtCore.QSizeF(1920.0, 1080.0)
    norm = NormalizedRect(0.10, 0.75, 0.80, 0.20)
    item = RoiOverlayItem(RoiRole.MAIN, scene_size, norm)
    px, py, pw, ph = item.pixel_rect()
    assert (px, py, pw, ph) == (192, 810, 1536, 216)

    item.set_scene_size(QtCore.QSizeF(1280.0, 720.0))
    px2, py2, pw2, ph2 = item.pixel_rect()
    assert (px2, py2, pw2, ph2) == (128, 540, 1024, 144)


def test_subtitle_table_edit_and_delete(qapp: QtWidgets.QApplication) -> None:
    del qapp
    table_widget = SubtitleTableWidget()
    entries = [
        SubtitleEntry(role=RoiRole.MAIN, start_sec=1.0, end_sec=2.5, text="第一句", confidence=0.95),
        SubtitleEntry(role=RoiRole.TOP_NOTE, start_sec=2.0, end_sec=3.5, text="误识别水印", confidence=0.62),
    ]
    table_widget.set_entries(entries)
    assert len(table_widget.entries()) == 2

    # Simulate inline text edit on row 0
    item0 = table_widget.table.item(0, SubtitleTableWidget.COL_TEXT)
    assert item0 is not None
    item0.setText("修改后的台词")
    assert table_widget.entries()[0].text == "修改后的台词"

    # Simulate selecting row 1 and deleting
    table_widget.table.selectRow(1)
    table_widget.delete_selected()
    remaining = table_widget.entries()
    assert len(remaining) == 1
    assert remaining[0].text == "修改后的台词"


def test_batch_panel_and_settings_dialog(qapp: QtWidgets.QApplication, tmp_path: Path) -> None:
    del qapp
    v1 = tmp_path / "ep01.mp4"
    v2 = tmp_path / "ep02.mkv"
    txt = tmp_path / "notes.txt"
    for f in (v1, v2, txt):
        f.write_bytes(b"fake")

    panel = BatchQueuePanel()
    added = panel.add_videos([v1, v2, txt, v1])
    assert added == 2
    assert len(panel.items()) == 2
    assert panel.items()[0].output_srt_path == v1.with_suffix(".srt")

    cfg = AppConfig()
    assert APP_VERSION == "0.1.1"
    assert __version__ == "0.1.1"
    assert cfg.ocr_settings.model_variant == "medium"
    assert cfg.ocr_settings.min_confidence == 0.95
    assert cfg.ocr_settings.similarity_threshold == 0.90
    dlg = SettingsDialog(cfg, active_backend="CoreML MLProgram (Apple GPU)")
    assert not hasattr(dlg, "spin_sim")
    assert "阶段2/3" in dlg.chk_refine.text()
    assert "阶段2/2" not in dlg.chk_refine.text()
    assert dlg.chk_filter_bg.isChecked() is True
    assert dlg.spin_threads.isEnabled() is False
    small_idx = dlg.combo_model.findData("small")
    assert small_idx >= 0
    dlg.combo_model.setCurrentIndex(small_idx)
    dlg.chk_gpu.setChecked(False)
    assert dlg.spin_threads.isEnabled() is True
    dlg.spin_threads.setValue(3)
    dlg.spin_fps.setValue(4.5)
    dlg.spin_conf.setValue(0.85)
    dlg.chk_filter_bg.setChecked(False)
    updated = dlg.result_config()
    assert updated.ocr_settings.model_variant == "small"
    assert updated.ocr_settings.cpu_threads == 3
    assert updated.ocr_settings.sample_fps == 4.5
    assert updated.ocr_settings.min_confidence == 0.85
    assert updated.ocr_settings.similarity_threshold == 0.90
    assert updated.ocr_settings.use_gpu is False
    assert updated.ocr_settings.filter_background_text is False


def test_main_window_offscreen_instantiation(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del qapp
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    win = MainWindow(check_ffmpeg_on_start=False)
    assert win.windowTitle() == f"SubtitleOCR v{APP_VERSION}"
    assert RoiRole.MAIN in win.player_widget.rois()
    assert win.config.ocr_settings.model_variant == "medium"
    assert win.config.ocr_settings.min_confidence == 0.95
    assert win.config.ocr_settings.similarity_threshold == 0.90
    assert win.toolbar.isAncestorOf(win.combo_quick_model)
    assert win.toolbar.isAncestorOf(win.spin_quick_conf)
    actions = win.toolbar.actions()
    assert actions.index(win.act_export) < actions.index(win.act_quick_ocr) < actions.index(win.act_settings)

    initial_badge = win.lbl_backend_badge.text()
    assert "待初始化" not in initial_badge
    assert "下次识别切换" not in initial_badge
    assert initial_badge.startswith("模型：PP-OCRv6 medium | 后端：")

    small_idx = win.combo_quick_model.findData("small")
    assert small_idx >= 0
    win.combo_quick_model.setCurrentIndex(small_idx)
    win.spin_quick_conf.setValue(0.82)
    assert win.config.ocr_settings.model_variant == "small"
    assert win.config.ocr_settings.min_confidence == 0.82
    assert "下次识别切换" not in win.lbl_backend_badge.text()
    assert win.lbl_backend_badge.text().startswith("模型：PP-OCRv6 small | 后端：")

    win._on_engine_ready("PP-OCRv6 small", "CoreML MLProgram (Apple GPU)")
    assert win.lbl_backend_badge.text() == "模型：PP-OCRv6 small | 后端：CoreML MLProgram (Apple GPU)"

    win._on_single_cancelled()
    cancelled_badge = win.lbl_backend_badge.text()
    assert "初始化中" not in cancelled_badge
    assert "待初始化" not in cancelled_badge

    win.player_widget.set_rois({RoiRole.MAIN: NormalizedRect(0.12, 0.80, 0.76, 0.15)})
    assert all(isinstance(k, RoiRole) for k in win.config.last_rois.keys())
    win.close()
    cfg_path = tmp_path / "cfg" / "config.json"
    assert cfg_path.exists()
    reloaded = load_config(cfg_path)
    assert reloaded.config_version == 5
    assert reloaded.ocr_settings.model_variant == "small"
    assert reloaded.ocr_settings.min_confidence == 0.82
    assert reloaded.ocr_settings.similarity_threshold == 0.90
    assert reloaded.ocr_settings.sample_fps == 5.0


def test_config_v1_to_v2_migration() -> None:
    migrated = AppConfig.from_dict(
        {
            "ocr_settings": {
                "sample_fps": 3.0,
                "static_diff_threshold": 3.5,
                "heartbeat_sec": 1.5,
                "min_duration_sec": 0.25,
            }
        }
    )
    assert migrated.config_version == 5
    assert migrated.ocr_settings.sample_fps == 5.0
    assert migrated.ocr_settings.static_diff_threshold == 4.0
    assert migrated.ocr_settings.heartbeat_sec == 0.8
    assert migrated.ocr_settings.min_duration_sec == 0.20

    custom = AppConfig.from_dict(
        {
            "ocr_settings": {
                "sample_fps": 2.0,
                "heartbeat_sec": 2.5,
            }
        }
    )
    assert custom.config_version == 5
    assert custom.ocr_settings.sample_fps == 2.0
    assert custom.ocr_settings.heartbeat_sec == 2.5


def test_config_v2_to_v4_migration() -> None:
    migrated_v2 = AppConfig.from_dict(
        {
            "config_version": 2,
            "ocr_settings": {
                "model_variant": "medium",
                "min_confidence": 0.60,
            },
        }
    )
    assert migrated_v2.config_version == 5
    assert migrated_v2.ocr_settings.model_variant == "medium"
    assert migrated_v2.ocr_settings.min_confidence == 0.95
    assert migrated_v2.ocr_settings.similarity_threshold == 0.90

    custom_v2 = AppConfig.from_dict(
        {
            "config_version": 2,
            "ocr_settings": {
                "model_variant": "small",
                "min_confidence": 0.85,
            },
        }
    )
    assert custom_v2.config_version == 5
    assert custom_v2.ocr_settings.model_variant == "medium"
    assert custom_v2.ocr_settings.min_confidence == 0.85

    migrated_v3 = AppConfig.from_dict(
        {
            "config_version": 3,
            "ocr_settings": {
                "model_variant": "small",
                "min_confidence": 0.95,
            },
        }
    )
    assert migrated_v3.config_version == 5
    assert migrated_v3.ocr_settings.model_variant == "medium"
    assert migrated_v3.ocr_settings.min_confidence == 0.95

    explicit_v4 = AppConfig.from_dict(
        {
            "config_version": 4,
            "ocr_settings": {
                "model_variant": "small",
                "min_confidence": 0.60,
                "similarity_threshold": 0.80,
            },
        }
    )
    assert explicit_v4.config_version == 5
    assert explicit_v4.ocr_settings.model_variant == "small"
    assert explicit_v4.ocr_settings.min_confidence == 0.60
    assert explicit_v4.ocr_settings.similarity_threshold == 0.90

    custom_v4 = AppConfig.from_dict(
        {
            "config_version": 4,
            "ocr_settings": {
                "model_variant": "small",
                "similarity_threshold": 0.86,
            },
        }
    )
    assert custom_v4.config_version == 5
    assert custom_v4.ocr_settings.similarity_threshold == 0.86

    explicit_v5 = AppConfig.from_dict(
        {
            "config_version": 5,
            "ocr_settings": {
                "model_variant": "small",
                "similarity_threshold": 0.80,
            },
        }
    )
    assert explicit_v5.config_version == 5
    assert explicit_v5.ocr_settings.similarity_threshold == 0.80


def test_duration_time_edit_and_range_resolution(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del qapp
    te = DurationTimeEdit()
    assert te.displayFormat() == "HH:mm:ss"
    assert te.text() == "00:00:00"
    assert te.seconds() == 0

    te.set_max_seconds(7200)
    assert te.stepEnabled() == QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepUpEnabled

    te.set_seconds(59)
    te.setCurrentSection(QtWidgets.QDateTimeEdit.Section.SecondSection)
    assert te.stepEnabled() == (
        QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
        | QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
    )
    te.stepUp()
    assert te.text() == "00:01:00"
    assert te.seconds() == 60
    te.stepDown()
    assert te.text() == "00:00:59"
    assert te.seconds() == 59

    te.set_seconds(3540)
    te.setCurrentSection(QtWidgets.QDateTimeEdit.Section.MinuteSection)
    te.stepUp()
    assert te.text() == "01:00:00"
    assert te.seconds() == 3600

    te.set_seconds(99999)
    assert te.seconds() == 7200
    assert te.stepEnabled() == QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
    te.set_seconds(-5)
    assert te.seconds() == 0

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")
    demo_video = tmp_path / "demo.mp4"
    demo_video.write_bytes(b"")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1280, height=720, fps=25.0, duration_sec=312.4),
    )

    win = MainWindow(check_ffmpeg_on_start=False)
    assert win.load_video_file(demo_video) is True
    assert win.spin_range_start.text() == "00:00:00"
    assert win.spin_range_end.text() == "00:05:12"
    assert win._resolve_ocr_range_seconds() == (0.0, None)

    win.spin_range_start.set_seconds(75)
    win.spin_range_end.set_seconds(210)
    assert win._resolve_ocr_range_seconds() == (75.0, 210.0)

    win.spin_range_start.set_seconds(120)
    win.spin_range_end.set_seconds(312)
    assert win._resolve_ocr_range_seconds() == (120.0, None)

    win.spin_range_start.set_seconds(60)
    win.spin_range_end.set_seconds(0)
    assert win._resolve_ocr_range_seconds() == (60.0, None)
    win.close()


def test_player_time_label_monospace(qapp: QtWidgets.QApplication) -> None:
    for mode in ("dark", "light"):
        apply_theme(qapp, mode)
        player = VideoPlayerWidget()
        player.lbl_time.ensurePolished()
        assert player.lbl_time.objectName() == "timecodeLabel"
        fm = QtGui.QFontMetrics(player.lbl_time.font())
        assert fm.horizontalAdvance("11:11:11.111 / 11:11:11.111") == fm.horizontalAdvance(
            "88:88:88.888 / 88:88:88.888"
        )
        assert player.lbl_time.minimumWidth() >= fm.horizontalAdvance(
            "00:00:00.000 / 00:00:00.000"
        )


def test_app_icon_resource_loads(qapp: QtWidgets.QApplication) -> None:
    del qapp
    icon_path = get_app_icon_path()
    assert icon_path is not None
    assert icon_path.is_file()
    icon = QtGui.QIcon(str(icon_path))
    assert not icon.isNull()


def test_action_card_progress_alignment(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    apply_theme(qapp, "dark")
    win = MainWindow(check_ffmpeg_on_start=False)
    win.show()
    qapp.processEvents()

    card = win.action_card
    stage_x = win.lbl_stage.mapTo(card, QtCore.QPoint(0, 0)).x()
    bar_left = win.progress_bar.mapTo(card, QtCore.QPoint(0, 0)).x()
    assert abs(stage_x - bar_left) <= 1

    bar_right = win.progress_bar.mapTo(card, QtCore.QPoint(0, 0)).x() + win.progress_bar.width()
    pct_right = win.lbl_progress_pct.mapTo(card, QtCore.QPoint(0, 0)).x() + win.lbl_progress_pct.width()
    btn_right = win.btn_start_ocr.mapTo(card, QtCore.QPoint(0, 0)).x() + win.btn_start_ocr.width()
    assert abs(pct_right - bar_right) <= 1
    assert abs(bar_right - btn_right) <= 1

    win.progress_bar.setValue(42)
    assert win.lbl_progress_pct.text() == "42%"
    win.close()


def test_subtitle_table_bulk_populate_and_delete(qapp: QtWidgets.QApplication) -> None:
    tw = SubtitleTableWidget()
    tw.resize(520, 700)
    tw.show()
    qapp.processEvents()

    emitted_counts: list[int] = []
    tw.entriesChanged.connect(emitted_counts.append)

    entries = [
        SubtitleEntry(
            role=RoiRole.MAIN if i % 10 else RoiRole.TOP_NOTE,
            start_sec=i * 2.0,
            end_sec=i * 2.0 + 1.5,
            text=f"第 {i + 1} 句中文字幕\nSubtitle line {i + 1}" if i % 3 == 0 else f"单行字幕 {i + 1}",
            confidence=0.95 if i % 5 else 0.70,
        )
        for i in range(800)
    ]

    t0 = time.perf_counter()
    tw.set_entries(entries)
    populate_ms = (time.perf_counter() - t0) * 1000.0
    assert populate_ms < 500.0
    assert tw.table.rowCount() == 800
    assert emitted_counts[-1] == 800

    # Multi-select 60 rows: 40 contiguous + 20 scattered
    to_delete = list(range(100, 140)) + list(range(200, 400, 10))
    assert len(to_delete) == 60
    sel_model = tw.table.selectionModel()
    assert sel_model is not None
    sel_flags = (
        QtCore.QItemSelectionModel.SelectionFlag.Select
        | QtCore.QItemSelectionModel.SelectionFlag.Rows
    )
    model = tw.table.model()
    for row in to_delete:
        sel_model.select(model.index(row, 0), sel_flags)

    t1 = time.perf_counter()
    tw.delete_selected()
    delete_ms = (time.perf_counter() - t1) * 1000.0
    assert delete_ms < 300.0

    delete_set = set(to_delete)
    expected = [e for idx, e in enumerate(entries) if idx not in delete_set]
    assert len(expected) == 740
    assert len(tw.entries()) == 740
    assert tw.table.rowCount() == 740
    assert emitted_counts[-1] == 740
    assert tw.btn_delete.isEnabled() is False

    for row, exp in enumerate(expected):
        idx_item = tw.table.item(row, SubtitleTableWidget.COL_INDEX)
        text_item = tw.table.item(row, SubtitleTableWidget.COL_TEXT)
        assert idx_item is not None and idx_item.text() == str(row + 1)
        assert text_item is not None and text_item.text() == exp.text
        assert abs(tw.entries()[row].start_sec - exp.start_sec) < 1e-6

    # Deleting all remaining rows clears cleanly
    tw.table.selectAll()
    tw.delete_selected()
    assert tw.table.rowCount() == 0
    assert tw.entries() == []
    assert tw.btn_export.isEnabled() is False
    assert emitted_counts[-1] == 0
