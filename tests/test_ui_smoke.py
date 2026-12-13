"""Headless PySide6 UI smoke tests (QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui, QtMultimedia, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from subtitle_ocr import __version__  # noqa: E402
from subtitle_ocr.config import AppConfig, get_app_icon_path, load_config  # noqa: E402
from subtitle_ocr.constants import APP_VERSION  # noqa: E402
from subtitle_ocr.models import NormalizedRect, RoiRole, SubtitleEntry, VideoMeta  # noqa: E402
from subtitle_ocr.ui.batch_panel import BatchQueuePanel  # noqa: E402
from subtitle_ocr.ui.main_window import DurationTimeEdit, MainWindow  # noqa: E402
from subtitle_ocr.ui.roi_overlay import RoiOverlayItem  # noqa: E402
from subtitle_ocr.ui.settings_dialog import SettingsDialog  # noqa: E402
from subtitle_ocr.ui.subtitle_overlay import (  # noqa: E402
    DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE,
    SubtitleOverlayItem,
)
from subtitle_ocr.ui.subtitle_table import SubtitleTableWidget  # noqa: E402
from subtitle_ocr.ui.theme import apply_theme  # noqa: E402
from subtitle_ocr.ui.video_player import VideoCanvasView, VideoPlayerWidget  # noqa: E402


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
    assert APP_VERSION == "0.1.4"
    assert __version__ == "0.1.4"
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


def test_subtitle_overlay_positioning_and_passthrough(qapp: QtWidgets.QApplication) -> None:
    canvas = VideoCanvasView()
    canvas.resize(640, 360)
    canvas.show()
    qapp.processEvents()

    canvas.set_video_dimensions(1280, 720)
    canvas.set_rois(
        {
            RoiRole.MAIN: NormalizedRect(0.10, 0.78, 0.80, 0.17),
            RoiRole.TOP_NOTE: NormalizedRect(0.12, 0.04, 0.76, 0.14),
        }
    )
    canvas.set_subtitle_texts(
        {
            RoiRole.MAIN: "有些人天生就爱瞎操心\nSome people are just natural-born worriers.",
            RoiRole.TOP_NOTE: "顶部注释说明文字",
        }
    )

    main_ov = canvas.subtitle_overlay_item(RoiRole.MAIN)
    top_ov = canvas.subtitle_overlay_item(RoiRole.TOP_NOTE)
    main_roi = canvas.roi_item(RoiRole.MAIN)
    top_roi = canvas.roi_item(RoiRole.TOP_NOTE)
    assert isinstance(main_ov, SubtitleOverlayItem)
    assert isinstance(top_ov, SubtitleOverlayItem)
    assert main_roi is not None and top_roi is not None
    assert main_ov.isVisible() is True
    assert top_ov.isVisible() is True
    assert main_ov.font_size() == DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE
    assert main_ov.line_count() == 2

    main_rect = main_ov.overlay_scene_rect()
    top_rect = top_ov.overlay_scene_rect()
    assert main_rect.bottom() <= main_roi.scene_rect().top()
    assert top_rect.top() >= top_roi.scene_rect().bottom()

    # Adaptive width: short text produces strictly narrower rect than bilingual text;
    # long single-line text without explicit '\n' keeps line_count() == 1 and stays in scene.
    canvas.set_subtitle_texts({RoiRole.MAIN: "好的", RoiRole.TOP_NOTE: "顶部注释说明文字"})
    short_rect = main_ov.overlay_scene_rect()
    assert short_rect.width() < main_rect.width()

    long_single_line = (
        "This is a deliberately very long single-line subtitle with no explicit newline characters at all"
    )
    canvas.set_subtitle_texts({RoiRole.MAIN: long_single_line, RoiRole.TOP_NOTE: "顶部注释说明文字"})
    assert main_ov.line_count() == 1
    long_rect = main_ov.overlay_scene_rect()
    assert long_rect.width() > main_rect.width()
    assert QtCore.QRectF(0.0, 0.0, 1280.0, 720.0).contains(long_rect)

    # Restore bilingual text and verify font size scaling & borderless path rendering.
    canvas.set_subtitle_texts(
        {
            RoiRole.MAIN: "有些人天生就爱瞎操心\nSome people are just natural-born worriers.",
            RoiRole.TOP_NOTE: "顶部注释说明文字",
        }
    )
    base_rect = main_ov.overlay_scene_rect()
    canvas.set_subtitle_font_size(20)
    larger_rect = main_ov.overlay_scene_rect()
    assert larger_rect.width() > base_rect.width()
    assert larger_rect.height() > base_rect.height()

    rendered = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_ARGB32)
    rendered.fill(QtCore.Qt.GlobalColor.black)
    painter = QtGui.QPainter(rendered)
    canvas.render(painter)
    painter.end()
    assert not rendered.isNull()

    # Moving ROIs repositions overlays relative to their updated boxes.
    canvas.set_rois(
        {
            RoiRole.MAIN: NormalizedRect(0.10, 0.58, 0.80, 0.16),
            RoiRole.TOP_NOTE: NormalizedRect(0.12, 0.14, 0.76, 0.14),
        }
    )
    moved_main_rect = main_ov.overlay_scene_rect()
    moved_top_rect = top_ov.overlay_scene_rect()
    assert moved_main_rect.bottom() <= canvas.roi_item(RoiRole.MAIN).scene_rect().top()  # type: ignore[union-attr]
    assert moved_top_rect.top() >= canvas.roi_item(RoiRole.TOP_NOTE).scene_rect().bottom()  # type: ignore[union-attr]
    assert moved_main_rect.bottom() < main_rect.bottom()
    assert moved_top_rect.top() > top_rect.top()

    # Extreme ROI near scene edges keeps overlays clamped inside scene bounds & passes clicks through.
    canvas.set_rois(
        {
            RoiRole.MAIN: NormalizedRect(0.10, 0.0, 0.80, 0.25),
            RoiRole.TOP_NOTE: NormalizedRect(0.10, 0.85, 0.80, 0.15),
        }
    )
    clamped_main = main_ov.overlay_scene_rect()
    clamped_top = top_ov.overlay_scene_rect()
    scene_rect = QtCore.QRectF(0.0, 0.0, 1280.0, 720.0)
    assert scene_rect.contains(clamped_main)
    assert scene_rect.contains(clamped_top)

    assert main_ov.shape().isEmpty()
    assert main_ov.acceptedMouseButtons() == QtCore.Qt.MouseButton.NoButton
    view_pt = canvas.mapFromScene(clamped_main.center())
    assert canvas.itemAt(view_pt) is canvas.roi_item(RoiRole.MAIN)
    canvas.close()


def test_player_loads_completed_subtitles_on_play_and_syncs_edits(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del qapp
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")
    demo_video = tmp_path / "demo.mp4"
    demo_video.write_bytes(b"")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1280, height=720, fps=25.0, duration_sec=20.0),
    )

    win = MainWindow(check_ffmpeg_on_start=False)
    assert win.load_video_file(demo_video) is True
    win.player_widget.set_rois(
        {
            RoiRole.MAIN: NormalizedRect(0.10, 0.78, 0.80, 0.17),
            RoiRole.TOP_NOTE: NormalizedRect(0.12, 0.04, 0.76, 0.14),
        }
    )

    # Live streaming entries during unfinished OCR must NOT trigger overlay on Play.
    win.subtitle_table.append_live_entry(
        SubtitleEntry(RoiRole.MAIN, 0.5, 2.0, "进行中实时条目", 0.95)
    )
    assert win.player_widget.has_completed_subtitles() is False
    assert win.player_widget.btn_subtitle_overlay.isEnabled() is False
    assert win.player_widget.combo_subtitle_font_size.isHidden() is True
    win.player_widget.seek_to_sec(1.0, pause=True)
    win.player_widget.btn_play.click()
    assert win.player_widget.is_subtitle_overlay_enabled() is False
    assert win.player_widget.combo_subtitle_font_size.isHidden() is True
    assert win.player_widget.canvas.subtitle_texts() == {RoiRole.MAIN: "", RoiRole.TOP_NOTE: ""}
    win.player_widget.player.stop()

    # Completing OCR marks subtitles ready, but does not display until Play is clicked.
    entries = [
        SubtitleEntry(
            RoiRole.MAIN,
            1.0,
            3.0,
            "有些人天生就爱瞎操心\nSome people are just natural-born worriers.",
            0.98,
        ),
        SubtitleEntry(RoiRole.TOP_NOTE, 1.5, 2.8, "顶部注释第一条", 0.96),
        SubtitleEntry(RoiRole.MAIN, 5.0, 7.0, "主字幕第二句", 0.97),
    ]
    win._on_single_finished(entries, "CPU")
    assert win.player_widget.has_completed_subtitles() is True
    assert win.player_widget.btn_subtitle_overlay.isEnabled() is True
    assert win.player_widget.is_subtitle_overlay_enabled() is False
    assert win.player_widget.combo_subtitle_font_size.isHidden() is True
    win.player_widget.seek_to_sec(2.0, pause=True)
    assert win.player_widget.canvas.subtitle_texts() == {RoiRole.MAIN: "", RoiRole.TOP_NOTE: ""}

    # Clicking Play loads completed OCR subtitles onto canvas at respective ROI anchors.
    win.player_widget.btn_play.click()
    assert win.player_widget.is_subtitle_overlay_enabled() is True
    assert win.player_widget.btn_subtitle_overlay.isChecked() is True
    assert win.player_widget.combo_subtitle_font_size.isHidden() is False
    assert win.player_widget.subtitle_font_size() == DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE
    assert win.player_widget.combo_subtitle_font_size.currentData() == DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE
    assert win.player_widget.canvas.subtitle_texts() == {
        RoiRole.MAIN: "有些人天生就爱瞎操心\nSome people are just natural-born worriers.",
        RoiRole.TOP_NOTE: "顶部注释第一条",
    }
    main_ov_rect = win.player_widget.canvas.subtitle_overlay_item(RoiRole.MAIN).overlay_scene_rect()
    top_ov_rect = win.player_widget.canvas.subtitle_overlay_item(RoiRole.TOP_NOTE).overlay_scene_rect()
    main_roi_rect = win.player_widget.canvas.roi_item(RoiRole.MAIN).scene_rect()  # type: ignore[union-attr]
    top_roi_rect = win.player_widget.canvas.roi_item(RoiRole.TOP_NOTE).scene_rect()  # type: ignore[union-attr]
    assert main_ov_rect.bottom() <= main_roi_rect.top()
    assert top_ov_rect.top() >= top_roi_rect.bottom()

    # Changing font-size dropdown immediately updates overlay size.
    idx_18 = win.player_widget.combo_subtitle_font_size.findData(18)
    assert idx_18 >= 0
    win.player_widget.combo_subtitle_font_size.setCurrentIndex(idx_18)
    assert win.player_widget.subtitle_font_size() == 18
    resized_rect = win.player_widget.canvas.subtitle_overlay_item(RoiRole.MAIN).overlay_scene_rect()
    assert resized_rect.width() > main_ov_rect.width()
    assert resized_rect.height() > main_ov_rect.height()

    # Pausing keeps overlay enabled for side-by-side proofreading; seeking tracks timeline.
    win.player_widget.player.pause()
    assert win.player_widget.is_subtitle_overlay_enabled() is True

    win.player_widget.seek_to_sec(4.0, pause=True)
    assert win.player_widget.canvas.subtitle_texts() == {RoiRole.MAIN: "", RoiRole.TOP_NOTE: ""}

    win.player_widget.seek_to_sec(6.0, pause=True)
    assert win.player_widget.canvas.subtitle_texts() == {
        RoiRole.MAIN: "主字幕第二句",
        RoiRole.TOP_NOTE: "",
    }

    # Inline edit in subtitle table immediately updates displayed overlay text.
    edited_item = win.subtitle_table.table.item(2, SubtitleTableWidget.COL_TEXT)
    assert edited_item is not None
    edited_item.setText("修正后的主字幕")
    assert win.player_widget.canvas.subtitle_texts()[RoiRole.MAIN] == "修正后的主字幕"

    # Deleting the active cue clears it from canvas immediately.
    win.subtitle_table.table.selectRow(2)
    win.subtitle_table.delete_selected()
    assert win.player_widget.canvas.subtitle_texts()[RoiRole.MAIN] == ""

    # Toggle button hides and restores overlay & font-size dropdown cleanly, preserving font size.
    win.player_widget.seek_to_sec(2.0, pause=True)
    assert (
        win.player_widget.canvas.subtitle_texts()[RoiRole.MAIN]
        == "有些人天生就爱瞎操心\nSome people are just natural-born worriers."
    )
    win.player_widget.btn_subtitle_overlay.click()
    assert win.player_widget.is_subtitle_overlay_enabled() is False
    assert win.player_widget.combo_subtitle_font_size.isHidden() is True
    assert win.player_widget.canvas.subtitle_texts() == {RoiRole.MAIN: "", RoiRole.TOP_NOTE: ""}
    win.player_widget.btn_subtitle_overlay.click()
    assert win.player_widget.is_subtitle_overlay_enabled() is True
    assert win.player_widget.combo_subtitle_font_size.isHidden() is False
    assert win.player_widget.subtitle_font_size() == 18
    assert win.player_widget.canvas.subtitle_texts() == {
        RoiRole.MAIN: "有些人天生就爱瞎操心\nSome people are just natural-born worriers.",
        RoiRole.TOP_NOTE: "顶部注释第一条",
    }

    # Opening a completed batch item loads completed entries ready for Play; fresh video clears them.
    win.player_widget.player.stop()
    assert win.load_video_file(
        demo_video,
        entries=[SubtitleEntry(RoiRole.MAIN, 1.0, 2.5, "批量完成条目", 0.99)],
    ) is True
    assert win.player_widget.has_completed_subtitles() is True
    assert win.player_widget.is_subtitle_overlay_enabled() is False
    assert win.player_widget.combo_subtitle_font_size.isHidden() is True
    win.player_widget.seek_to_sec(1.5, pause=True)
    win.player_widget.btn_play.click()
    assert win.player_widget.is_subtitle_overlay_enabled() is True
    assert win.player_widget.combo_subtitle_font_size.isHidden() is False
    assert win.player_widget.subtitle_font_size() == 18
    assert win.player_widget.canvas.subtitle_texts()[RoiRole.MAIN] == "批量完成条目"

    win.player_widget.player.stop()
    assert win.load_video_file(demo_video) is True
    assert win.player_widget.has_completed_subtitles() is False
    assert win.player_widget.btn_subtitle_overlay.isEnabled() is False
    assert win.player_widget.combo_subtitle_font_size.isHidden() is True
    assert win.player_widget.canvas.subtitle_texts() == {RoiRole.MAIN: "", RoiRole.TOP_NOTE: ""}
    win.close()


def test_open_and_batch_dialogs_default_to_downloads_and_remember_dir(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del qapp
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")

    downloads_dir = tmp_path / "Downloads"
    folder_a = tmp_path / "VideosA"
    folder_b = tmp_path / "VideosB"
    folder_c = tmp_path / "VideosC"
    for d in (downloads_dir, folder_a, folder_b, folder_c):
        d.mkdir(parents=True, exist_ok=True)

    vid_a = folder_a / "a.mp4"
    vid_b1 = folder_b / "b1.mp4"
    vid_b2 = folder_b / "b2.mkv"
    vid_c = folder_c / "c.mp4"
    for f in (vid_a, vid_b1, vid_b2, vid_c):
        f.write_bytes(b"")

    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.get_default_downloads_dir", lambda: downloads_dir)
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1280, height=720, fps=25.0, duration_sec=10.0),
    )

    seen_open_dirs: list[str] = []
    seen_batch_dirs: list[str] = []
    next_open_result = ""
    next_batch_result: list[str] = []

    def fake_get_open_file_name(_parent, _title, directory, _filter):  # noqa: ANN001, ANN202
        seen_open_dirs.append(directory)
        return next_open_result, ""

    def fake_get_open_file_names(_parent, _title, directory, _filter):  # noqa: ANN001, ANN202
        seen_batch_dirs.append(directory)
        return list(next_batch_result), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", fake_get_open_file_name)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames", fake_get_open_file_names)

    win = MainWindow(check_ffmpeg_on_start=False)
    assert win.config.last_video_dir == ""

    # 1) Initial Open Video starts in OS Downloads folder; selecting folder_a remembers & saves it.
    next_open_result = str(vid_a)
    win._on_open_video_dialog()
    assert seen_open_dirs[-1] == str(downloads_dir)
    assert win.config.last_video_dir == str(folder_a)
    reloaded = load_config(tmp_path / "cfg" / "config.json")
    assert reloaded.last_video_dir == str(folder_a)

    # 2) Batch Add starts in folder_a; canceling does not overwrite remembered folder.
    next_batch_result = []
    win._on_batch_add_dialog()
    assert seen_batch_dirs[-1] == str(folder_a)
    assert win.config.last_video_dir == str(folder_a)

    # 3) Selecting folder_b via Batch Add updates remembered folder for Open Video and Batch Panel.
    next_batch_result = [str(vid_b1), str(vid_b2)]
    win._on_batch_add_dialog()
    assert seen_batch_dirs[-1] == str(folder_a)
    assert win.config.last_video_dir == str(folder_b)
    assert len(win.batch_panel.items()) == 2

    next_open_result = ""
    win._on_open_video_dialog()
    assert seen_open_dirs[-1] == str(folder_b)

    # 4) Batch Panel's own "添加视频..." button also shares and updates the remembered folder.
    next_batch_result = [str(vid_c)]
    win.batch_panel._on_add_clicked()
    assert seen_batch_dirs[-1] == str(folder_b)
    assert win.config.last_video_dir == str(folder_c)
    assert len(win.batch_panel.items()) == 3
    win.close()

    # 5) Restarting app remembers folder_c, and falls back to Downloads if folder_c no longer exists.
    win2 = MainWindow(check_ffmpeg_on_start=False)
    next_open_result = ""
    win2._on_open_video_dialog()
    assert seen_open_dirs[-1] == str(folder_c)

    vid_c.unlink()
    folder_c.rmdir()
    win2._on_batch_add_dialog()
    assert seen_batch_dirs[-1] == str(downloads_dir)
    win2.close()


def test_player_mute_button_syncs_and_restores_volume_slider(qapp: QtWidgets.QApplication) -> None:
    del qapp
    player = VideoPlayerWidget()
    assert player.vol_slider.value() == 80
    assert player.btn_mute.isChecked() is False
    assert player.btn_mute.text() == "静音"

    # Set custom volume, mute -> slider drops to 0, then unmute -> restores 45
    player.vol_slider.setValue(45)
    player.btn_mute.click()
    assert player.btn_mute.isChecked() is True
    assert player.btn_mute.text() == "已静音"
    assert player.vol_slider.value() == 0
    assert player.audio_output.isMuted() is True

    player.btn_mute.click()
    assert player.btn_mute.isChecked() is False
    assert player.btn_mute.text() == "静音"
    assert player.vol_slider.value() == 45
    assert player.audio_output.isMuted() is False
    assert abs(player.audio_output.volume() - 0.45) < 1e-3

    # Dragging slider up from muted state unmutes automatically
    player.btn_mute.click()
    assert player.vol_slider.value() == 0
    player.vol_slider.setValue(65)
    assert player.btn_mute.isChecked() is False
    assert player.btn_mute.text() == "静音"
    assert player.audio_output.isMuted() is False
    assert abs(player.audio_output.volume() - 0.65) < 1e-3

    # Dragging slider down to 0 marks muted; clicking unmute restores 65
    player.vol_slider.setValue(0)
    assert player.btn_mute.isChecked() is True
    assert player.btn_mute.text() == "已静音"
    assert player.audio_output.isMuted() is True

    player.btn_mute.click()
    assert player.btn_mute.isChecked() is False
    assert player.btn_mute.text() == "静音"
    assert player.vol_slider.value() == 65
    assert player.audio_output.isMuted() is False


def test_main_window_startup_does_not_focus_quick_model(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    for mode in ("dark", "light"):
        apply_theme(qapp, mode)
        win = MainWindow(check_ffmpeg_on_start=False)
        win.show()
        win.activateWindow()
        qapp.processEvents()
        assert win.combo_quick_model.hasFocus() is False
        assert win.spin_quick_conf.hasFocus() is False
        assert qapp.focusWidget() is win.centralWidget()
        win.close()


def test_ffmpeg_badge_only_visible_when_missing(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")

    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    win = MainWindow(check_ffmpeg_on_start=False)
    win.show()
    qapp.processEvents()
    assert win.lbl_ffmpeg_badge.objectName() == "ffmpegAlertBadge"
    assert win.lbl_ffmpeg_badge.isHidden() is True
    assert win.lbl_ffmpeg_badge.isVisible() is False
    assert win.lbl_ffmpeg_badge.text() == ""

    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: None)
    win._refresh_ffmpeg_badge()
    qapp.processEvents()
    assert win.lbl_ffmpeg_badge.isHidden() is False
    assert win.lbl_ffmpeg_badge.isVisible() is True
    assert win.lbl_ffmpeg_badge.text() == "FFmpeg：未找到"

    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    win._refresh_ffmpeg_badge()
    qapp.processEvents()
    assert win.lbl_ffmpeg_badge.isHidden() is True
    assert win.lbl_ffmpeg_badge.isVisible() is False
    assert win.lbl_ffmpeg_badge.text() == ""
    win.close()


def test_player_follows_default_audio_output_changes(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAudioDevice:
        def __init__(self, device_id: str) -> None:
            self._id = device_id

        def isNull(self) -> bool:  # noqa: N802
            return not self._id

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeAudioDevice) and self._id == other._id

    speakers = _FakeAudioDevice("builtin-speakers")
    bluetooth = _FakeAudioDevice("bluetooth-headphones")
    null_dev = _FakeAudioDevice("")

    active_device = speakers
    default_device = speakers
    switched_to: list[str] = []

    player = VideoPlayerWidget()
    assert isinstance(player._media_devices, QtMultimedia.QMediaDevices)

    monkeypatch.setattr(
        QtMultimedia.QMediaDevices,
        "defaultAudioOutput",
        staticmethod(lambda: default_device),
    )
    monkeypatch.setattr(player.audio_output, "device", lambda: active_device)

    def _fake_set_device(dev: _FakeAudioDevice) -> None:
        nonlocal active_device
        active_device = dev
        switched_to.append(dev._id)

    monkeypatch.setattr(player.audio_output, "setDevice", _fake_set_device)

    # 1) Unchanged default device does not rebind audio output
    player._media_devices.audioOutputsChanged.emit()
    qapp.processEvents()
    assert switched_to == []

    # 2) Connecting Bluetooth headphones hot-switches output and preserves volume
    player.vol_slider.setValue(45)
    default_device = bluetooth
    player._media_devices.audioOutputsChanged.emit()
    qapp.processEvents()
    assert switched_to == ["bluetooth-headphones"]
    assert player.audio_output.isMuted() is False
    assert abs(player.audio_output.volume() - 0.45) < 1e-3

    # 3) Switching back to speakers while muted preserves muted state
    player.btn_mute.click()
    assert player.audio_output.isMuted() is True
    default_device = speakers
    player._media_devices.audioOutputsChanged.emit()
    qapp.processEvents()
    assert switched_to == ["bluetooth-headphones", "builtin-speakers"]
    assert player.audio_output.isMuted() is True

    # 4) Null default device is safely ignored
    default_device = null_dev
    player._media_devices.audioOutputsChanged.emit()
    qapp.processEvents()
    assert switched_to == ["bluetooth-headphones", "builtin-speakers"]

    # 5) Starting playback also syncs to latest default device as a fallback
    demo_video = tmp_path / "demo.mp4"
    demo_video.write_bytes(b"")
    player.load_video(VideoMeta(path=demo_video, width=1280, height=720, fps=25.0, duration_sec=5.0))
    default_device = bluetooth
    player.toggle_play()
    assert switched_to[-1] == "bluetooth-headphones"
    player.player.stop()


def test_display_sleep_inhibitor_macos_and_windows_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from subtitle_ocr.core import power_sleep

    # --- macOS IOKit path ---
    created_calls: list[tuple[bytes, int, bytes]] = []
    released_ids: list[int] = []
    cf_strings: dict[int, bytes] = {}
    freed_cf_ptrs: list[int] = []
    next_ptr = 100
    next_ret = 0
    next_aid = 4242

    class _FakeCF:
        def CFStringCreateWithCString(self, _alloc, text: bytes, encoding: int) -> int:  # noqa: N802, ANN001
            nonlocal next_ptr
            assert encoding == power_sleep._CF_STRING_ENCODING_UTF8
            next_ptr += 1
            cf_strings[next_ptr] = text
            return next_ptr

        def CFRelease(self, ptr: int) -> None:  # noqa: N802
            freed_cf_ptrs.append(ptr)

    class _FakeIOKit:
        def IOPMAssertionCreateWithName(self, atype: int, level: int, aname: int, out_ptr) -> int:  # noqa: N802, ANN001
            created_calls.append((cf_strings[atype], level, cf_strings[aname]))
            if next_ret == 0:
                out_ptr._obj.value = next_aid
            return next_ret

        def IOPMAssertionRelease(self, aid: int) -> int:  # noqa: N802
            released_ids.append(aid)
            return 0

    monkeypatch.setattr(power_sleep, "_load_macos_iokit", lambda: (_FakeCF(), _FakeIOKit()))

    mac_inhibitor = power_sleep.DisplaySleepInhibitor("SubtitleOCR playback", platform_name="darwin")
    assert mac_inhibitor.is_active is False
    assert mac_inhibitor.acquire() is True
    assert mac_inhibitor.is_active is True
    assert created_calls == [(b"PreventUserIdleDisplaySleep", 255, b"SubtitleOCR playback")]
    assert len(freed_cf_ptrs) == 2

    # Idempotent acquire does not allocate another OS assertion
    assert mac_inhibitor.acquire() is True
    assert len(created_calls) == 1

    # Release frees assertion ID once
    mac_inhibitor.release()
    mac_inhibitor.release()
    assert mac_inhibitor.is_active is False
    assert released_ids == [4242]

    # Non-zero return leaves inactive and still releases CFStrings
    next_ret = -1
    freed_before = len(freed_cf_ptrs)
    assert mac_inhibitor.acquire() is False
    assert mac_inhibitor.is_active is False
    assert len(freed_cf_ptrs) == freed_before + 2
    assert released_ids == [4242]

    # --- Windows SetThreadExecutionState path ---
    win_flags: list[int] = []

    class _FakeKernel32:
        def SetThreadExecutionState(self, flags: int) -> int:  # noqa: N802
            win_flags.append(flags)
            return 0x80000000

    monkeypatch.setattr(power_sleep, "_load_win32_kernel32", lambda: _FakeKernel32())

    win_inhibitor = power_sleep.DisplaySleepInhibitor(platform_name="win32")
    assert win_inhibitor.acquire() is True
    assert win_inhibitor.acquire() is True
    assert win_inhibitor.is_active is True
    assert win_flags == [0x80000003]
    win_inhibitor.release()
    win_inhibitor.release()
    assert win_inhibitor.is_active is False
    assert win_flags == [0x80000003, 0x80000000]

    # --- Unsupported platform fallback ---
    linux_inhibitor = power_sleep.DisplaySleepInhibitor(platform_name="linux")
    assert linux_inhibitor.acquire() is False
    assert linux_inhibitor.is_active is False


def test_player_inhibits_display_sleep_only_while_playing(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del qapp
    from subtitle_ocr.core import power_sleep

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")

    state_calls: list[bool] = []

    class _FakeCF:
        def CFStringCreateWithCString(self, _alloc, _text: bytes, _enc: int) -> int:  # noqa: N802, ANN001
            return 1

        def CFRelease(self, _ptr: int) -> None:  # noqa: N802
            pass

    class _FakeIOKit:
        def IOPMAssertionCreateWithName(self, _t: int, _lvl: int, _n: int, out_ptr) -> int:  # noqa: N802, ANN001
            out_ptr._obj.value = 99
            state_calls.append(True)
            return 0

        def IOPMAssertionRelease(self, aid: int) -> int:  # noqa: N802
            assert aid == 99
            state_calls.append(False)
            return 0

    monkeypatch.setattr(power_sleep, "_load_macos_iokit", lambda: (_FakeCF(), _FakeIOKit()))

    win = MainWindow(check_ffmpeg_on_start=False)
    win.player_widget._sleep_inhibitor._platform = "darwin"
    assert win.player_widget.is_sleep_inhibited() is False

    playing = QtMultimedia.QMediaPlayer.PlaybackState.PlayingState
    paused = QtMultimedia.QMediaPlayer.PlaybackState.PausedState
    stopped = QtMultimedia.QMediaPlayer.PlaybackState.StoppedState

    win.player_widget._on_playback_state_changed(playing)
    assert win.player_widget.is_sleep_inhibited() is True

    win.player_widget._on_playback_state_changed(paused)
    assert win.player_widget.is_sleep_inhibited() is False

    win.player_widget._on_playback_state_changed(playing)
    assert win.player_widget.is_sleep_inhibited() is True

    win.player_widget._on_playback_state_changed(stopped)
    assert win.player_widget.is_sleep_inhibited() is False

    win.player_widget._on_playback_state_changed(playing)
    assert win.player_widget.is_sleep_inhibited() is True

    win.close()
    assert win.player_widget.is_sleep_inhibited() is False
    assert state_calls == [True, False, True, False, True, False]
