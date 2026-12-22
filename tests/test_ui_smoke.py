"""Headless PySide6 UI smoke tests (QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import os
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui, QtMultimedia, QtWidgets

if sys.platform != "win32":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from subtitle_ocr import __version__  # noqa: E402
from subtitle_ocr.config import (  # noqa: E402
    AppConfig,
    get_app_icon_path,
    load_config,
    normalize_video_roi_key,
    save_config,
)
from subtitle_ocr.constants import APP_VERSION, MAX_REMEMBERED_VIDEO_ROIS  # noqa: E402
from subtitle_ocr.models import (  # noqa: E402
    NormalizedRect,
    RoiRole,
    SubtitleEntry,
    VideoMeta,
    is_default_rois,
)
from subtitle_ocr.core.roi_detector import AutoDetectRoiResult  # noqa: E402
from subtitle_ocr.core.updater import (  # noqa: E402
    ReleaseAsset,
    ReleaseInfo,
    UpdateCheckResult,
    UpdateStatus,
    parse_semver,
)
from subtitle_ocr.ui.batch_panel import BatchQueuePanel  # noqa: E402
from subtitle_ocr.ui.main_window import (  # noqa: E402
    DurationTimeEdit,
    MainWindow,
    format_ocr_elapsed,
)
from subtitle_ocr.ui.roi_overlay import RoiOverlayItem  # noqa: E402
from subtitle_ocr.ui.settings_dialog import SettingsDialog  # noqa: E402
from subtitle_ocr.ui.subtitle_overlay import (  # noqa: E402
    DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE,
    SubtitleOverlayItem,
)
from subtitle_ocr.ui.subtitle_table import SubtitleTableWidget, layout_two_line_text  # noqa: E402
from subtitle_ocr.ui.theme import DARK_QSS, LIGHT_QSS, apply_theme  # noqa: E402
from subtitle_ocr.ui.update_dialog import UpdateDialog  # noqa: E402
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
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected_version = str(tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]["version"])
    assert APP_VERSION == expected_version
    assert __version__ == APP_VERSION
    assert parse_semver(APP_VERSION) is not None
    assert cfg.ocr_settings.model_variant == "medium"
    assert cfg.ocr_settings.min_confidence == 0.90
    assert cfg.ocr_settings.similarity_threshold == 0.90
    dlg = SettingsDialog(cfg, active_backend="CoreML MLProgram (Apple GPU)")
    assert not hasattr(dlg, "spin_sim")
    assert dlg.chk_refine.text() == "启用字幕时间轴精修"
    assert "阶段 2" in dlg.chk_refine.toolTip() and "阶段 3" in dlg.chk_refine.toolTip()
    assert dlg.chk_filter_bg.isChecked() is True
    assert dlg.spin_threads.isEnabled() is False
    small_idx = dlg.combo_model.findData("small")
    assert small_idx >= 0
    dlg.combo_model.setCurrentIndex(small_idx)
    dlg.chk_gpu.setChecked(False)
    assert dlg.spin_threads.isEnabled() is True
    dlg.spin_threads.setValue(3)
    assert not hasattr(dlg, "spin_fps")
    assert isinstance(dlg.combo_fps, QtWidgets.QComboBox)
    fps_options = [dlg.combo_fps.itemData(i) for i in range(dlg.combo_fps.count())]
    assert fps_options == [5.0, 10.0]
    assert dlg.combo_fps.currentData() == 5.0
    fps10_idx = dlg.combo_fps.findData(10.0)
    assert fps10_idx >= 0
    dlg.combo_fps.setCurrentIndex(fps10_idx)
    assert isinstance(dlg.spin_conf, QtWidgets.QSpinBox)
    assert (dlg.spin_conf.minimum(), dlg.spin_conf.maximum()) == (0, 100)
    assert dlg.spin_conf.suffix() == "%"
    assert dlg.spin_conf.value() == 90
    dlg.spin_conf.setValue(85)
    dlg.chk_filter_bg.setChecked(False)
    updated = dlg.result_config()
    assert updated.ocr_settings.model_variant == "small"
    assert updated.ocr_settings.cpu_threads == 3
    assert updated.ocr_settings.sample_fps == 10.0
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
    assert win.config.ocr_settings.min_confidence == 0.90
    assert win.config.ocr_settings.similarity_threshold == 0.90
    assert win.toolbar.isAncestorOf(win.combo_quick_model)
    assert win.toolbar.isAncestorOf(win.spin_quick_conf)
    actions = win.toolbar.actions()
    assert actions.index(win.act_export) < actions.index(win.act_quick_ocr) < actions.index(win.act_settings)

    initial_badge = win.lbl_backend_badge.text()
    assert "待初始化" not in initial_badge
    assert "下次识别切换" not in initial_badge
    assert initial_badge.startswith("模型：PP-OCRv6 medium | 后端：")

    assert isinstance(win.spin_quick_conf, QtWidgets.QSpinBox)
    assert (win.spin_quick_conf.minimum(), win.spin_quick_conf.maximum()) == (0, 100)
    assert win.spin_quick_conf.suffix() == "%"
    assert win.spin_quick_conf.value() == 90

    small_idx = win.combo_quick_model.findData("small")
    assert small_idx >= 0
    win.combo_quick_model.setCurrentIndex(small_idx)
    win.spin_quick_conf.setValue(82)
    assert win.config.ocr_settings.model_variant == "small"
    assert win.config.ocr_settings.min_confidence == 0.82
    dlg_check = SettingsDialog(win.config, active_backend="CPU")
    assert dlg_check.spin_conf.value() == 82
    dlg_check.close()
    assert "下次识别切换" not in win.lbl_backend_badge.text()
    assert win.lbl_backend_badge.text().startswith("模型：PP-OCRv6 small | 后端：")

    win._on_engine_ready("PP-OCRv6 small", "CoreML MLProgram (Apple GPU)")
    assert win.lbl_backend_badge.text() == "模型：PP-OCRv6 small | 后端：CoreML MLProgram (Apple GPU)"

    win._on_single_cancelled()
    cancelled_badge = win.lbl_backend_badge.text()
    assert "初始化中" not in cancelled_badge
    assert "待初始化" not in cancelled_badge

    assert win.player_widget.btn_reset_roi.isEnabled() is False
    win.player_widget.set_rois({RoiRole.MAIN: NormalizedRect(0.12, 0.80, 0.76, 0.15)})
    assert win.config.video_rois == {}
    assert win.player_widget.btn_reset_roi.isEnabled() is True
    win.player_widget.btn_reset_roi.click()
    assert is_default_rois(win.player_widget.rois())
    assert win.player_widget.btn_reset_roi.isEnabled() is False
    win.close()
    cfg_path = tmp_path / "cfg" / "config.json"
    assert cfg_path.exists()
    reloaded = load_config(cfg_path)
    assert reloaded.config_version == AppConfig.config_version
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
    assert migrated.config_version == AppConfig.config_version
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
    assert custom.config_version == AppConfig.config_version
    assert custom.ocr_settings.sample_fps == 5.0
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
    assert migrated_v2.config_version == AppConfig.config_version
    assert migrated_v2.ocr_settings.model_variant == "medium"
    assert migrated_v2.ocr_settings.min_confidence == 0.90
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
    assert custom_v2.config_version == AppConfig.config_version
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
    assert migrated_v3.config_version == AppConfig.config_version
    assert migrated_v3.ocr_settings.model_variant == "medium"
    assert migrated_v3.ocr_settings.min_confidence == 0.90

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
    assert explicit_v4.config_version == AppConfig.config_version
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
    assert custom_v4.config_version == AppConfig.config_version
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
    assert explicit_v5.config_version == AppConfig.config_version
    assert explicit_v5.ocr_settings.similarity_threshold == 0.80

    for raw_fps, expected_fps in ((4.5, 5.0), (8.0, 10.0), (10.0, 10.0), (12.0, 10.0)):
        snap_cfg = AppConfig.from_dict(
            {
                "config_version": 5,
                "ocr_settings": {"sample_fps": raw_fps},
            }
        )
        assert snap_cfg.config_version == AppConfig.config_version
        assert snap_cfg.ocr_settings.sample_fps == expected_fps


@pytest.mark.parametrize(
    "previous, expected",
    [(0.82, 0.82), (0.90, 0.90), (0.91, 0.90), (0.95, 0.90), (1.0, 0.90)],
)
def test_config_v6_confidence_migrates_only_once(tmp_path: Path, previous: float, expected: float) -> None:
    path = tmp_path / "config.json"
    old = AppConfig(config_version=6)
    old.ocr_settings.min_confidence = previous
    old.ocr_settings.similarity_threshold = 0.97
    save_config(old, path)

    migrated = load_config(path)
    assert migrated.config_version == 7
    assert migrated.ocr_settings.min_confidence == expected
    assert migrated.ocr_settings.similarity_threshold == 0.97

    migrated.ocr_settings.min_confidence = 0.96
    save_config(migrated, path)
    assert load_config(path).ocr_settings.min_confidence == 0.96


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
    assert DEFAULT_SUBTITLE_OVERLAY_FONT_SIZE == 20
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
    canvas.set_subtitle_font_size(24)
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
    idx_24 = win.player_widget.combo_subtitle_font_size.findData(24)
    assert idx_24 >= 0
    win.player_widget.combo_subtitle_font_size.setCurrentIndex(idx_24)
    assert win.player_widget.subtitle_font_size() == 24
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
    assert win.player_widget.subtitle_font_size() == 24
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
    assert win.player_widget.subtitle_font_size() == 24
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


def test_config_video_rois_lru_cap_and_serialization(tmp_path: Path) -> None:
    assert MAX_REMEMBERED_VIDEO_ROIS == 50
    cfg = AppConfig()
    files = [tmp_path / f"video_{i:02d}.mp4" for i in range(51)]
    for f in files:
        f.write_bytes(b"")

    for i in range(50):
        cfg.set_video_rois(
            files[i],
            {RoiRole.MAIN: NormalizedRect(0.05 + i * 0.002, 0.75, 0.80, 0.15)},
        )
    assert len(cfg.video_rois) == 50
    keys = list(cfg.video_rois.keys())
    assert keys[0] == normalize_video_roi_key(files[0])
    assert keys[-1] == normalize_video_roi_key(files[49])

    # Touching video_00 promotes it to MRU so inserting video_50 evicts video_01.
    restored_0 = cfg.get_video_rois(files[0], touch=True)
    assert restored_0 is not None
    assert abs(restored_0[RoiRole.MAIN].x - 0.05) < 1e-6
    assert list(cfg.video_rois.keys())[-1] == normalize_video_roi_key(files[0])

    cfg.set_video_rois(
        files[50],
        {
            RoiRole.MAIN: NormalizedRect(0.15, 0.72, 0.70, 0.18),
            RoiRole.TOP_NOTE: NormalizedRect(0.10, 0.05, 0.80, 0.12),
        },
    )
    assert len(cfg.video_rois) == 50
    assert cfg.get_video_rois(files[0], touch=False) is not None
    assert cfg.get_video_rois(files[1], touch=False) is None
    assert list(cfg.video_rois.keys())[-1] == normalize_video_roi_key(files[50])

    # Unnormalized relative path resolves to the same canonical key.
    unnormalized = files[50].parent / "." / files[50].name
    same_50 = cfg.get_video_rois(unnormalized, touch=False)
    assert same_50 is not None
    assert RoiRole.TOP_NOTE in same_50

    # Clearing an entry removes it cleanly.
    assert cfg.clear_video_rois(files[0]) is True
    assert cfg.clear_video_rois(files[0]) is False
    assert cfg.get_video_rois(files[0], touch=False) is None
    assert len(cfg.video_rois) == 49

    # JSON round-trip preserves exact LRU order and values.
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)
    reloaded = load_config(cfg_path)
    assert list(reloaded.video_rois.keys()) == list(cfg.video_rois.keys())
    reloaded_50 = reloaded.get_video_rois(files[50], touch=False)
    assert reloaded_50 is not None
    assert abs(reloaded_50[RoiRole.MAIN].x - 0.15) < 1e-6
    assert RoiRole.TOP_NOTE in reloaded_50

    # from_dict ignores legacy last_rois, skips malformed entries, and trims >50 entries keeping last 50.
    raw_many = {
        str(tmp_path / f"legacy_{i:02d}.mp4"): {
            "main": {"x": 0.10 + i * 0.001, "y": 0.76, "w": 0.80, "h": 0.16}
        }
        for i in range(55)
    }
    raw_many[""] = {"main": {"x": 0.1, "y": 0.7, "w": 0.8, "h": 0.2}}
    raw_many[str(tmp_path / "bad_entry.mp4")] = {"main": {"x": "oops"}}
    raw_many[str(tmp_path / "not_a_dict.mp4")] = "invalid"  # type: ignore[assignment]
    parsed = AppConfig.from_dict(
        {
            "config_version": 5,
            "last_rois": {"main": {"x": 0.3, "y": 0.3, "w": 0.4, "h": 0.2}},
            "video_rois": raw_many,
        }
    )
    assert len(parsed.video_rois) == 50
    parsed_keys = list(parsed.video_rois.keys())
    assert parsed_keys[0] == str(tmp_path / "legacy_05.mp4")
    assert parsed_keys[-1] == str(tmp_path / "legacy_54.mp4")


def test_per_video_roi_isolation_persistence_reset_and_batch_preview(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del qapp
    import json

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1920, height=1080, fps=24.0, duration_sec=60.0),
    )

    vid_a = tmp_path / "movie_a.mp4"
    vid_b = tmp_path / "movie_b.mp4"
    vid_c = tmp_path / "movie_c.mp4"
    for f in (vid_a, vid_b, vid_c):
        f.write_bytes(b"")

    custom_a = {
        RoiRole.MAIN: NormalizedRect(0.14, 0.72, 0.72, 0.16),
        RoiRole.TOP_NOTE: NormalizedRect(0.18, 0.06, 0.64, 0.11),
    }

    win = MainWindow(check_ffmpeg_on_start=False)
    # 1) Unseen vid_a loads default ROIs and does not persist anything yet.
    assert win.load_video_file(vid_a) is True
    assert is_default_rois(win.player_widget.rois())
    assert win.player_widget.btn_reset_roi.isEnabled() is False
    assert win.player_widget.btn_clear_top.isEnabled() is False
    assert win.config.video_rois == {}

    # 2) Adjust vid_a ROIs -> recorded for vid_a only.
    win.player_widget.set_rois(custom_a)
    assert win.player_widget.btn_reset_roi.isEnabled() is True
    assert win.player_widget.btn_clear_top.isEnabled() is True
    assert win.config.get_video_rois(vid_a, touch=False) is not None

    # 3) Open unseen vid_b -> resets to default MAIN only (no leak of vid_a's MAIN or TOP_NOTE),
    #    flushes vid_a's custom ROIs to config.json, and does not insert vid_b.
    assert win.load_video_file(vid_b) is True
    assert is_default_rois(win.player_widget.rois())
    assert RoiRole.TOP_NOTE not in win.player_widget.rois()
    assert win.player_widget.btn_reset_roi.isEnabled() is False
    assert win.player_widget.btn_clear_top.isEnabled() is False
    assert win.config.get_video_rois(vid_b, touch=False) is None

    cfg_path = tmp_path / "cfg" / "config.json"
    assert cfg_path.exists()
    persisted_now = load_config(cfg_path)
    assert persisted_now.get_video_rois(vid_a, touch=False) is not None
    assert persisted_now.get_video_rois(vid_b, touch=False) is None

    # 4) Reopen vid_a -> restores vid_a's exact custom MAIN + TOP_NOTE.
    assert win.load_video_file(vid_a) is True
    restored_a = win.player_widget.rois()
    assert set(restored_a.keys()) == {RoiRole.MAIN, RoiRole.TOP_NOTE}
    assert abs(restored_a[RoiRole.MAIN].x - custom_a[RoiRole.MAIN].x) < 1e-5
    assert abs(restored_a[RoiRole.MAIN].y - custom_a[RoiRole.MAIN].y) < 1e-5
    assert abs(restored_a[RoiRole.TOP_NOTE].y - custom_a[RoiRole.TOP_NOTE].y) < 1e-5

    # 5) SettingsDialog preserves video_rois across deepcopy/result_config.
    dlg = SettingsDialog(win.config, active_backend="CPU")
    dlg_cfg = dlg.result_config()
    assert dlg_cfg.get_video_rois(vid_a, touch=False) is not None
    win.close()

    # Inject legacy global last_rois into config.json to verify it is ignored on restart.
    raw_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_json["last_rois"] = {"main": {"x": 0.33, "y": 0.33, "w": 0.30, "h": 0.20}}
    cfg_path.write_text(json.dumps(raw_json, indent=2), encoding="utf-8")

    # 6) New window restores vid_a custom ROIs and gives unseen vid_c default ROIs.
    win2 = MainWindow(check_ffmpeg_on_start=False)
    assert is_default_rois(win2.player_widget.rois())
    assert win2.load_video_file(vid_c) is True
    assert is_default_rois(win2.player_widget.rois())
    assert win2.load_video_file(vid_a) is True
    restored_a2 = win2.player_widget.rois()
    assert set(restored_a2.keys()) == {RoiRole.MAIN, RoiRole.TOP_NOTE}
    assert abs(restored_a2[RoiRole.MAIN].x - custom_a[RoiRole.MAIN].x) < 1e-5

    # 7) Clicking "重置默认" clears vid_a from config.video_rois and persists immediately.
    win2.player_widget.canvas.set_active_role(RoiRole.TOP_NOTE)
    assert win2.player_widget.btn_draw_top.isChecked() is True
    win2.player_widget.btn_reset_roi.click()
    assert is_default_rois(win2.player_widget.rois())
    assert win2.player_widget.btn_draw_main.isChecked() is True
    assert win2.player_widget.btn_draw_top.isChecked() is False
    assert win2.player_widget.btn_reset_roi.isEnabled() is False
    assert win2.player_widget.btn_clear_top.isEnabled() is False
    assert win2.config.get_video_rois(vid_a, touch=False) is None
    assert load_config(cfg_path).get_video_rois(vid_a, touch=False) is None
    assert win2.load_video_file(vid_a) is True
    assert is_default_rois(win2.player_widget.rois())

    # 8) Batch "[独立框]" preview displays item's custom_rois without polluting config.video_rois.
    assert win2.batch_panel.add_videos([vid_a, vid_b]) == 2
    win2.batch_panel.chk_shared_roi.setChecked(False)
    batch_custom = {RoiRole.MAIN: NormalizedRect(0.20, 0.65, 0.60, 0.18)}
    win2.player_widget.set_rois(batch_custom)
    win2._on_assign_roi_to_batch_item(0)
    # Reset vid_a's remembered ROI so vid_a has no entry in config.video_rois.
    win2.player_widget.btn_reset_roi.click()
    assert win2.config.get_video_rois(vid_a, touch=False) is None

    # Open batch item 0 with [独立框] -> canvas shows batch_custom, config.video_rois stays empty for vid_a.
    assert win2.load_video_file(vid_b) is True
    win2._on_open_batch_item(0)
    preview_rois = win2.player_widget.rois()
    assert abs(preview_rois[RoiRole.MAIN].x - 0.20) < 1e-5
    assert abs(preview_rois[RoiRole.MAIN].y - 0.65) < 1e-5
    assert win2.config.get_video_rois(vid_a, touch=False) is None

    # Opening vid_b afterwards still gets default ROIs.
    assert win2.load_video_file(vid_b) is True
    assert is_default_rois(win2.player_widget.rois())
    win2.close()


def test_config_update_fields_roundtrip_and_invalid_cache_cleanup(tmp_path: Path) -> None:
    rel = ReleaseInfo(
        tag_name="v0.1.5",
        version="0.1.5",
        name="SubtitleOCR v0.1.5",
        html_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.5",
        body="### Changes\n- Faster OCR",
        published_at="2026-12-13T10:00:00Z",
        assets=(
            ReleaseAsset(
                name="SubtitleOCR-v0.1.5-macOS-arm64.dmg",
                download_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/download/v0.1.5/SubtitleOCR-v0.1.5-macOS-arm64.dmg",
                size_bytes=188_743_680,
            ),
        ),
    )
    cfg = AppConfig(
        auto_check_updates=False,
        ignored_update_version="0.1.5",
        last_update_check_ts=1765612800.0,
        update_check_etag='"abc123"',
        cached_latest_release=rel.to_dict(),
    )
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)
    reloaded = load_config(cfg_path)
    assert reloaded.config_version == AppConfig.config_version
    assert reloaded.auto_check_updates is False
    assert reloaded.ignored_update_version == "0.1.5"
    assert reloaded.last_update_check_ts == 1765612800.0
    assert reloaded.update_check_etag == '"abc123"'
    assert reloaded.cached_latest_release is not None
    assert reloaded.cached_latest_release["version"] == "0.1.5"

    # Missing auto_check_updates defaults to True; corrupt cached_latest_release clears orphan ETag.
    parsed_corrupt = AppConfig.from_dict(
        {
            "config_version": 5,
            "ignored_update_version": "v0.1.6",
            "last_update_check_ts": "not-a-number",
            "update_check_etag": '"orphan"',
            "cached_latest_release": {"tag_name": "invalid", "html_url": "bad"},
        }
    )
    assert parsed_corrupt.auto_check_updates is True
    assert parsed_corrupt.ignored_update_version == "0.1.6"
    assert parsed_corrupt.last_update_check_ts == 0.0
    assert parsed_corrupt.cached_latest_release is None
    assert parsed_corrupt.update_check_etag == ""


def test_main_window_silent_update_check_pill_ignore_and_errors(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")

    opened_urls: list[str] = []
    monkeypatch.setattr(
        QtGui.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_urls.append(url.toString()) or True),
    )

    rel_015 = ReleaseInfo(
        tag_name="v0.1.5",
        version="0.1.5",
        name="SubtitleOCR v0.1.5",
        html_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.5",
        body="## 新特性\n- 支持更多功能",
        published_at="2026-12-13T10:00:00Z",
        assets=(
            ReleaseAsset(
                name="SubtitleOCR-v0.1.5-macOS-arm64.dmg",
                download_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/download/v0.1.5/SubtitleOCR-v0.1.5-macOS-arm64.dmg",
                size_bytes=180 * 1024 * 1024,
            ),
            ReleaseAsset(
                name="SubtitleOCR-v0.1.5-Windows-x64.zip",
                download_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/download/v0.1.5/SubtitleOCR-v0.1.5-Windows-x64.zip",
                size_bytes=170 * 1024 * 1024,
            ),
        ),
    )
    rel_016 = ReleaseInfo(
        tag_name="v0.1.6",
        version="0.1.6",
        name="SubtitleOCR v0.1.6",
        html_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.6",
        body="",
    )

    next_result = UpdateCheckResult(
        status=UpdateStatus.UPDATE_AVAILABLE,
        current_version=APP_VERSION,
        release=rel_015,
        etag='"etag-015"',
        checked_at=1765612900.0,
    )

    scheduled_delays: list[int] = []
    orig_single_shot = QtCore.QTimer.singleShot

    def fake_single_shot(ms: int, slot) -> None:  # noqa: ANN001
        scheduled_delays.append(ms)
        del slot

    monkeypatch.setattr(QtCore.QTimer, "singleShot", staticmethod(fake_single_shot))
    win = MainWindow(check_ffmpeg_on_start=False, check_updates_on_start=True)
    monkeypatch.setattr(QtCore.QTimer, "singleShot", staticmethod(orig_single_shot))

    assert scheduled_delays == [1500]
    win.show()
    win.activateWindow()
    qapp.processEvents()

    # Hidden initially, focus unaffected
    assert win.act_update_available.isVisible() is False
    assert win.btn_update_available.isVisible() is False
    assert qapp.focusWidget() is win.centralWidget()

    # Drive background controller with mocked check_fn (and verify duplicate start is ignored)
    gate = threading.Event()

    def slow_check(**_kwargs: object) -> UpdateCheckResult:
        gate.wait(timeout=1.0)
        return next_result

    win._update_controller._check_fn = slow_check
    assert win._update_controller.start_check(current_version=APP_VERSION, manual=False) is True
    assert win._update_controller.start_check(current_version=APP_VERSION, manual=False) is False
    gate.set()
    deadline = time.monotonic() + 2.0
    while win._update_controller.is_checking() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    win._update_controller._check_fn = lambda **_kwargs: next_result

    assert win.act_update_available.isVisible() is True
    assert win.btn_update_available.isVisible() is True
    assert win.btn_update_available.text() == "发现新版本 v0.1.5"
    assert qapp.focusWidget() is win.centralWidget()
    assert "v0.1.5" in win.statusBar().currentMessage()

    # Clicking open_release in UpdateDialog opens release URL and keeps pill visible
    def click_open_release_on_show(dlg_self: UpdateDialog) -> int:
        assert "支持更多功能" in dlg_self.txt_notes.toPlainText()
        if dlg_self.matched_asset is not None:
            assert dlg_self.btn_download is not None
        dlg_self.btn_open_release.click()
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(UpdateDialog, "exec", click_open_release_on_show)
    win.btn_update_available.click()
    assert opened_urls == [rel_015.html_url]
    assert win.act_update_available.isVisible() is True

    # Clicking direct download button opens matched platform asset URL
    if sys.platform in ("darwin", "win32"):
        def click_download_on_show(dlg_self: UpdateDialog) -> int:
            assert dlg_self.btn_download is not None
            dlg_self.btn_download.click()
            return QtWidgets.QDialog.DialogCode.Accepted

        monkeypatch.setattr(UpdateDialog, "exec", click_download_on_show)
        win.btn_update_available.click()
        assert len(opened_urls) == 2
        assert opened_urls[-1].startswith("https://github.com/guowanghushifu/Subtitle-OCR/releases/download/v0.1.5/")

    # Clicking ignore hides pill and persists ignored_update_version
    def click_ignore_on_show(dlg_self: UpdateDialog) -> int:
        dlg_self.btn_ignore.click()
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(UpdateDialog, "exec", click_ignore_on_show)
    win.btn_update_available.click()
    assert win.config.ignored_update_version == "0.1.5"
    assert win.act_update_available.isVisible() is False
    assert win.btn_update_available.isVisible() is False
    assert load_config(tmp_path / "cfg" / "config.json").ignored_update_version == "0.1.5"

    # Re-running silent check for same ignored 0.1.5 stays hidden
    win._start_silent_update_check()
    deadline = time.monotonic() + 2.0
    while win._update_controller.is_checking() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert win.act_update_available.isVisible() is False

    # Silent error does not disturb UI or show pill
    win.statusBar().clearMessage()
    next_result = UpdateCheckResult(
        status=UpdateStatus.ERROR,
        current_version=APP_VERSION,
        error_message="无法连接到 GitHub",
        checked_at=1765612950.0,
    )
    win._start_silent_update_check()
    deadline = time.monotonic() + 2.0
    while win._update_controller.is_checking() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert win.act_update_available.isVisible() is False
    assert win.statusBar().currentMessage() == ""

    # Newer release v0.1.6 re-triggers pill even though 0.1.5 was ignored
    next_result = UpdateCheckResult(
        status=UpdateStatus.UPDATE_AVAILABLE,
        current_version=APP_VERSION,
        release=rel_016,
        etag='"etag-016"',
        checked_at=1765613000.0,
    )
    win._start_silent_update_check()
    deadline = time.monotonic() + 2.0
    while win._update_controller.is_checking() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert win.act_update_available.isVisible() is True
    assert win.btn_update_available.text() == "发现新版本 v0.1.6"

    win.close()


def test_settings_dialog_filters_cached_beta_by_current_version(qapp, monkeypatch):
    cached = ReleaseInfo(
        tag_name="v0.3.0-beta.5",
        version="0.3.0-beta.5",
        name="SubtitleOCR",
        html_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.3.0-beta.5",
        prerelease=True,
    )
    config = AppConfig(last_update_check_ts=1765613100.0, cached_latest_release=cached.to_dict())
    for version, visible in (("0.2.0", False), ("0.3.0-beta.4", True)):
        monkeypatch.setattr("subtitle_ocr.ui.settings_dialog.APP_VERSION", version)
        dlg = SettingsDialog(config, active_backend="CPU")
        assert ("发现新版本 v0.3.0-beta.5" in dlg.lbl_update_status.text()) == visible
        dlg.close()


def test_settings_dialog_update_section_and_manual_check(
    qapp: QtWidgets.QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel_015 = ReleaseInfo(
        tag_name="v0.1.5",
        version="0.1.5",
        name="SubtitleOCR v0.1.5",
        html_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.5",
        body="- 修复若干问题",
    )

    results_queue: list[UpdateCheckResult] = [
        UpdateCheckResult(
            status=UpdateStatus.UP_TO_DATE,
            current_version=APP_VERSION,
            checked_at=1765613100.0,
        ),
        UpdateCheckResult(
            status=UpdateStatus.ERROR,
            current_version=APP_VERSION,
            error_message="连接 GitHub 超时",
            checked_at=1765613200.0,
        ),
        UpdateCheckResult(
            status=UpdateStatus.UPDATE_AVAILABLE,
            current_version=APP_VERSION,
            release=rel_015,
            etag='"etag-015"',
            checked_at=1765613300.0,
        ),
    ]

    def fake_check(**_kwargs: object) -> UpdateCheckResult:
        return results_queue.pop(0)

    cfg = AppConfig()
    dlg = SettingsDialog(cfg, active_backend="CPU", update_check_fn=fake_check)
    assert dlg.chk_auto_update.isChecked() is True
    assert APP_VERSION in dlg.lbl_current_version.text()
    assert "尚未检查更新" in dlg.lbl_update_status.text()

    emitted_results: list[UpdateCheckResult] = []
    ignored_versions: list[str] = []
    dlg.updateCheckFinished.connect(emitted_results.append)
    dlg.updateVersionIgnored.connect(ignored_versions.append)

    def _run_manual_click() -> None:
        dlg.btn_check_update.click()
        deadline = time.monotonic() + 2.0
        while dlg._update_controller.is_checking() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

    # 1) Up to date
    _run_manual_click()
    assert len(emitted_results) == 1
    assert "当前已是最新版本" in dlg.lbl_update_status.text()
    assert dlg.btn_check_update.isEnabled() is True

    # 2) Network error shows clickable Releases fallback link
    _run_manual_click()
    assert len(emitted_results) == 2
    assert "连接 GitHub 超时" in dlg.lbl_update_status.text()
    assert "/releases" in dlg.lbl_update_status.text()

    # 3) Update available opens UpdateDialog; ignoring records version & emits signal
    def ignore_on_exec(upd_dlg: UpdateDialog) -> int:
        upd_dlg.btn_ignore.click()
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(UpdateDialog, "exec", ignore_on_exec)
    _run_manual_click()
    assert len(emitted_results) == 3
    assert ignored_versions == ["0.1.5"]
    assert "已忽略版本 v0.1.5" in dlg.lbl_update_status.text()

    # 4) Toggling auto_check_updates persists via result_config()
    dlg.chk_auto_update.setChecked(False)
    updated = dlg.result_config()
    assert updated.auto_check_updates is False
    assert updated.ignored_update_version == "0.1.5"
    assert updated.update_check_etag == '"etag-015"'
    assert updated.cached_latest_release is not None
    dlg.close()


def test_subtitle_table_compact_columns_badges_and_two_line_cap(
    qapp: QtWidgets.QApplication,
) -> None:
    long_text = (
        "这是一段非常长的单行硬字幕测试文本用来验证当一行无法完整容纳时会自动换行到第二行"
        "并且超过两行后会在末尾加上省略号截断而不会无限撑高表格行高"
    ) * 2
    entries = [
        SubtitleEntry(role=RoiRole.MAIN, start_sec=1.0, end_sec=2.0, text="好的", confidence=0.99),
        SubtitleEntry(
            role=RoiRole.MAIN,
            start_sec=2.5,
            end_sec=4.5,
            text="有些人天生就爱瞎操心\nSome people are just natural-born worriers.",
            confidence=0.98,
        ),
        SubtitleEntry(role=RoiRole.MAIN, start_sec=5.0, end_sec=8.0, text=long_text, confidence=0.96),
        SubtitleEntry(
            role=RoiRole.TOP_NOTE,
            start_sec=9.0,
            end_sec=11.0,
            text="第一行注释\n第二行注释\n第三行注释",
            confidence=0.97,
        ),
        SubtitleEntry(
            role=RoiRole.TOP_NOTE,
            start_sec=12.0,
            end_sec=13.5,
            text="低置信度注释",
            confidence=0.65,
        ),
    ]

    for mode in ("dark", "light"):
        apply_theme(qapp, mode)
        tw = SubtitleTableWidget()
        tw.resize(500, 600)
        tw.show()
        qapp.processEvents()
        tw.set_entries(entries)
        qapp.processEvents()

        meta_cols = (
            SubtitleTableWidget.COL_INDEX,
            SubtitleTableWidget.COL_ROLE,
            SubtitleTableWidget.COL_START,
            SubtitleTableWidget.COL_END,
            SubtitleTableWidget.COL_CONF,
        )
        meta_sum = sum(tw.table.columnWidth(col) for col in meta_cols)
        assert meta_sum <= 320
        assert tw.table.columnWidth(SubtitleTableWidget.COL_TEXT) > 150

        mfm = QtGui.QFontMetrics(tw._meta_font)
        hfm = tw._header_font_metrics()
        assert tw.table.columnWidth(SubtitleTableWidget.COL_INDEX) >= max(
            hfm.horizontalAdvance("#"), mfm.horizontalAdvance("999")
        )
        assert tw.table.columnWidth(SubtitleTableWidget.COL_ROLE) >= hfm.horizontalAdvance("角色")
        assert tw.table.columnWidth(SubtitleTableWidget.COL_START) >= max(
            hfm.horizontalAdvance("开始时间"), mfm.horizontalAdvance("00:00:00,000")
        )
        assert tw.table.columnWidth(SubtitleTableWidget.COL_END) >= max(
            hfm.horizontalAdvance("结束时间"), mfm.horizontalAdvance("00:00:00,000")
        )
        assert tw.table.columnWidth(SubtitleTableWidget.COL_CONF) >= max(
            hfm.horizontalAdvance("置信度"), mfm.horizontalAdvance("100%")
        )

        role0 = tw.table.item(0, SubtitleTableWidget.COL_ROLE)
        role3 = tw.table.item(3, SubtitleTableWidget.COL_ROLE)
        assert role0 is not None and role0.text() == "主"
        assert role0.data(QtCore.Qt.ItemDataRole.UserRole) == RoiRole.MAIN
        assert role0.toolTip() == "主字幕"
        assert role3 is not None and role3.text() == "注"
        assert role3.data(QtCore.Qt.ItemDataRole.UserRole) == RoiRole.TOP_NOTE
        assert role3.toolTip() == "顶部注释"

        col_font = tw.table.font()
        text_w = tw._text_col_width()
        assert layout_two_line_text("", col_font, text_w) == ([], False)
        assert layout_two_line_text("\nSecond", col_font, text_w) == (["", "Second"], False)
        assert layout_two_line_text("好的", col_font, text_w) == (["好的"], False)
        assert layout_two_line_text("第一行中文\nShort English", col_font, 400) == (
            ["第一行中文", "Short English"],
            False,
        )
        lines_bilingual_both, trunc_bilingual_both = layout_two_line_text(
            "档案显示您第一次来我们国家是02年11月\nOur records show your first visit was in November 2002.",
            col_font,
            text_w,
        )
        assert len(lines_bilingual_both) == 2 and trunc_bilingual_both is True
        assert lines_bilingual_both[0].startswith("档案显示") and lines_bilingual_both[0].endswith("\u2026")
        assert lines_bilingual_both[1].startswith("Our records") and lines_bilingual_both[1].endswith("\u2026")

        lines_bilingual_l1, trunc_bilingual_l1 = layout_two_line_text(
            "档案显示您第一次来我们国家是02年11月\nNov 2002.",
            col_font,
            text_w,
        )
        assert len(lines_bilingual_l1) == 2 and trunc_bilingual_l1 is True
        assert lines_bilingual_l1[0].endswith("\u2026")
        assert lines_bilingual_l1[1] == "Nov 2002."

        lines_single_wrap, trunc_single_wrap = layout_two_line_text(
            "档案显示您第一次来我们国家是02年11月",
            col_font,
            text_w,
        )
        assert len(lines_single_wrap) == 2 and trunc_single_wrap is False
        assert not lines_single_wrap[0].endswith("\u2026")
        assert not lines_single_wrap[1].endswith("\u2026")

        lines3, trunc3 = layout_two_line_text(entries[3].text, col_font, text_w)
        assert len(lines3) == 2 and trunc3 is True and lines3[1].endswith("\u2026")
        assert "\u2028" not in lines3[1]
        lines3_u2028, trunc3_u2028 = layout_two_line_text(
            entries[3].text.replace("\n", "\u2028"), col_font, text_w
        )
        assert lines3_u2028 == lines3 and trunc3_u2028 is True
        lines_long, trunc_long = layout_two_line_text(long_text, col_font, text_w)
        assert len(lines_long) == 2 and trunc_long is True and lines_long[1].endswith("\u2026")

        base_h = tw._base_row_height()
        two_line_h = tw._two_line_row_height()
        assert tw.table.rowHeight(0) == base_h
        assert tw.table.rowHeight(1) == two_line_h
        assert tw.table.rowHeight(2) == two_line_h
        assert tw.table.rowHeight(3) == two_line_h
        assert tw.table.rowHeight(4) == base_h

        text2_item = tw.table.item(2, SubtitleTableWidget.COL_TEXT)
        text3_item = tw.table.item(3, SubtitleTableWidget.COL_TEXT)
        assert text2_item is not None and text2_item.text() == long_text
        assert text2_item.toolTip() == long_text
        assert text3_item is not None and text3_item.text() == entries[3].text
        assert tw.entries()[2].text == long_text

        tw.table.selectRow(1)
        img = QtGui.QImage(tw.size(), QtGui.QImage.Format.Format_ARGB32)
        tw.render(img)
        assert not img.isNull()
        tw.close()


def test_main_window_splitter_symmetry_and_test_frame_percent_text(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    info_messages: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda _parent, _title, text: info_messages.append(text) or QtWidgets.QMessageBox.StandardButton.Ok),
    )

    for mode in ("dark", "light"):
        apply_theme(qapp, mode)
        win = MainWindow(check_ffmpeg_on_start=False)
        win.show()
        qapp.processEvents()

        left_pane = win.main_splitter.widget(0)
        right_tabs = win.main_splitter.widget(1)
        assert left_pane.layout().contentsMargins().right() == 0
        assert win.main_splitter.handleWidth() == 10

        handle_geo = win.main_splitter.handle(1).geometry()
        left_geo = left_pane.geometry()
        right_geo = right_tabs.geometry()
        handle_center = handle_geo.x() + handle_geo.width() * 0.5
        dist_left = handle_center - (left_geo.x() + left_geo.width())
        dist_right = right_geo.x() - handle_center
        assert abs(dist_left - dist_right) <= 1.0

        img = QtGui.QImage(win.size(), QtGui.QImage.Format.Format_ARGB32)
        win.render(img)
        assert not img.isNull()

        if mode == "dark":
            win._on_test_frame_completed({RoiRole.MAIN: ("", 0.0)}, "CPU")
            assert len(info_messages) == 1
            assert "90%" in info_messages[0]
            assert "0.90" not in info_messages[0]

        win.close()


def test_subtitle_table_header_fit_and_imported_confidence_display(
    qapp: QtWidgets.QApplication,
) -> None:
    entries = [
        SubtitleEntry(role=RoiRole.MAIN, start_sec=1.0, end_sec=2.0, text="导入主字幕", confidence=None),
        SubtitleEntry(role=RoiRole.TOP_NOTE, start_sec=1.2, end_sec=2.5, text="导入注释字幕", confidence=None),
        SubtitleEntry(role=RoiRole.MAIN, start_sec=3.0, end_sec=4.0, text="低置信识别", confidence=0.65),
    ]
    for mode in ("dark", "light"):
        apply_theme(qapp, mode)
        tw = SubtitleTableWidget()
        tw.resize(500, 600)
        tw.show()
        qapp.processEvents()

        assert tw.btn_import.isEnabled() is True
        assert tw.btn_export.isEnabled() is False
        assert tw.btn_delete.geometry().right() < tw.btn_import.geometry().left()
        assert tw.btn_import.geometry().right() < tw.btn_export.geometry().left()
        assert tw.btn_export.geometry().right() <= tw.width()
        assert tw.btn_import.width() >= tw.btn_import.sizeHint().width()

        tw.set_entries(entries)
        qapp.processEvents()

        assert tw.lbl_count.text().startswith("共 3 条")
        conf0 = tw.table.item(0, SubtitleTableWidget.COL_CONF)
        conf1 = tw.table.item(1, SubtitleTableWidget.COL_CONF)
        conf2 = tw.table.item(2, SubtitleTableWidget.COL_CONF)
        text0 = tw.table.item(0, SubtitleTableWidget.COL_TEXT)
        text2 = tw.table.item(2, SubtitleTableWidget.COL_TEXT)
        assert conf0 is not None and conf0.text() == "—"
        assert conf0.toolTip() == "导入字幕无置信度信息"
        assert conf1 is not None and conf1.text() == "—"
        assert conf2 is not None and conf2.text() == "65%"
        assert text0 is not None and text0.background() == QtGui.QBrush()
        assert text2 is not None and text2.background() == tw._low_conf_brush
        tw.close()


def test_main_window_import_srt_workflow_overlay_edit_reexport_and_drag_drop(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from subtitle_ocr.core.srt import parse_srt

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1280, height=720, fps=25.0, duration_sec=20.0),
    )

    video_dir = tmp_path / "videos"
    other_dir = tmp_path / "other"
    video_dir.mkdir(parents=True, exist_ok=True)
    other_dir.mkdir(parents=True, exist_ok=True)

    demo_video = video_dir / "episode.mp4"
    demo_video.write_bytes(b"")
    srt_path = video_dir / "previous_ocr.srt"
    srt_path.write_text(
        "1\n"
        "00:00:01,000 --> 00:00:03,000\n"
        "第一句主字幕\n"
        "Main line one\n\n"
        "2\n"
        "00:00:01,500 --> 00:00:02,800\n"
        "{\\an8}顶部注释一\n\n"
        "3\n"
        "00:00:05,000 --> 00:00:07,000\n"
        "第二句主字幕\n",
        encoding="utf-8",
    )
    standalone_srt = other_dir / "standalone.srt"
    standalone_srt.write_text(
        "1\n"
        "00:00:02,000 --> 00:00:04,000\n"
        "无视频导入字幕\n",
        encoding="utf-8",
    )
    empty_srt = video_dir / "empty.srt"
    empty_srt.write_text("   \n\n", encoding="utf-8")
    corrupt_srt = video_dir / "corrupt.srt"
    corrupt_srt.write_bytes(b"\xff\xfe\x00\xd8")

    open_dialog_calls: list[str] = []
    save_dialog_calls: list[str] = []
    next_open_srt = ""
    next_save_srt = ""

    def fake_get_open(_parent, _title, directory, _filter):  # noqa: ANN001, ANN202
        open_dialog_calls.append(directory)
        return next_open_srt, ""

    def fake_get_save(_parent, _title, default_target, _filter):  # noqa: ANN001, ANN202
        save_dialog_calls.append(default_target)
        return next_save_srt, ""

    warnings: list[str] = []
    criticals: list[str] = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", fake_get_open)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", fake_get_save)
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda _p, _t, text: warnings.append(text) or QtWidgets.QMessageBox.StandardButton.Ok),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        staticmethod(lambda _p, _t, text: criticals.append(text) or QtWidgets.QMessageBox.StandardButton.Ok),
    )

    win = MainWindow(check_ffmpeg_on_start=False)
    actions = win.toolbar.actions()
    assert actions.index(win.act_import) < actions.index(win.act_export) < actions.index(win.act_quick_ocr)

    # Busy state disables both toolbar action and table import button.
    win._set_busy_ui(True)
    assert win.act_import.isEnabled() is False
    assert win.subtitle_table.btn_import.isEnabled() is False
    win._set_busy_ui(False)
    assert win.act_import.isEnabled() is True
    assert win.subtitle_table.btn_import.isEnabled() is True

    # 1) Import without loaded video works, allows editing, and defaults export path to imported SRT.
    next_open_srt = str(standalone_srt)
    win.act_import.trigger()
    assert win.subtitle_table.table.rowCount() == 1
    assert win.player_widget.has_completed_subtitles() is False
    assert win.subtitle_table.btn_export.isEnabled() is True
    assert win.act_export.isEnabled() is True
    item_no_vid = win.subtitle_table.table.item(0, SubtitleTableWidget.COL_TEXT)
    assert item_no_vid is not None
    item_no_vid.setText("修改后无视频字幕")

    out_no_vid = other_dir / "reexported_standalone.srt"
    next_save_srt = str(out_no_vid)
    win.export_current_srt()
    assert save_dialog_calls[-1] == str(standalone_srt)
    assert "修改后无视频字幕" in out_no_vid.read_text(encoding="utf-8")

    # 2) Load video and import mixed MAIN + {\an8} TOP_NOTE SRT from table button.
    assert win.load_video_file(demo_video) is True
    assert win.subtitle_table.table.rowCount() == 0
    win.player_widget.set_rois(
        {
            RoiRole.MAIN: NormalizedRect(0.10, 0.78, 0.80, 0.17),
            RoiRole.TOP_NOTE: NormalizedRect(0.12, 0.04, 0.76, 0.14),
        }
    )

    next_open_srt = str(srt_path)
    win.subtitle_table.btn_import.click()
    assert open_dialog_calls[-1] == str(video_dir)
    assert win.subtitle_table.table.rowCount() == 3
    assert win.subtitle_table.btn_export.isEnabled() is True
    assert win.act_export.isEnabled() is True
    assert "主字幕 2 条，注释字幕 1 条" in win.statusBar().currentMessage()

    role0 = win.subtitle_table.table.item(0, SubtitleTableWidget.COL_ROLE)
    role1 = win.subtitle_table.table.item(1, SubtitleTableWidget.COL_ROLE)
    text1 = win.subtitle_table.table.item(1, SubtitleTableWidget.COL_TEXT)
    conf1 = win.subtitle_table.table.item(1, SubtitleTableWidget.COL_CONF)
    assert role0 is not None and role0.text() == "主"
    assert role1 is not None and role1.text() == "注"
    assert text1 is not None and text1.text() == "顶部注释一"
    assert conf1 is not None and conf1.text() == "—"

    # 3) Player overlay activates on Play, renders MAIN & TOP_NOTE, syncs edits, and re-exports {\an8}.
    assert win.player_widget.has_completed_subtitles() is True
    assert win.player_widget.btn_subtitle_overlay.isEnabled() is True
    win.player_widget.seek_to_sec(2.0, pause=True)
    win.player_widget.btn_play.click()
    assert win.player_widget.is_subtitle_overlay_enabled() is True
    assert win.player_widget.canvas.subtitle_texts() == {
        RoiRole.MAIN: "第一句主字幕\nMain line one",
        RoiRole.TOP_NOTE: "顶部注释一",
    }
    win.player_widget.player.pause()

    text1.setText("修订后的顶部注释")
    assert win.player_widget.canvas.subtitle_texts()[RoiRole.TOP_NOTE] == "修订后的顶部注释"

    out_with_vid = video_dir / "edited_export.srt"
    next_save_srt = str(out_with_vid)
    win.export_current_srt()
    assert save_dialog_calls[-1] == str(demo_video.with_suffix(".srt"))
    exported_text = out_with_vid.read_text(encoding="utf-8")
    assert "{\\an8}修订后的顶部注释" in exported_text
    assert "{\\an8}第一句主字幕" not in exported_text
    reparsed = parse_srt(exported_text)
    assert [e.role for e in reparsed] == [RoiRole.MAIN, RoiRole.TOP_NOTE, RoiRole.MAIN]

    # 4) Importing empty or corrupt SRT preserves existing entries and alerts the user.
    next_open_srt = str(empty_srt)
    win.import_srt_dialog()
    assert len(warnings) == 1
    assert win.subtitle_table.table.rowCount() == 3

    next_open_srt = str(corrupt_srt)
    win.import_srt_dialog()
    assert len(criticals) == 1
    assert win.subtitle_table.table.rowCount() == 3

    # 5) Drag & drop .srt (and video + .srt) imports; busy drop is ignored.
    def _drop_paths(paths: list[Path]) -> None:
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in paths])
        event = QtGui.QDropEvent(
            QtCore.QPointF(10.0, 10.0),
            QtCore.Qt.DropAction.CopyAction,
            mime,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        win.dropEvent(event)

    _drop_paths([standalone_srt])
    assert win.subtitle_table.table.rowCount() == 1
    assert win.subtitle_table.entries()[0].text == "无视频导入字幕"

    _drop_paths([demo_video, srt_path])
    assert win.subtitle_table.table.rowCount() == 3
    assert win.player_widget.has_completed_subtitles() is True

    monkeypatch.setattr(win, "_is_busy", lambda: True)
    _drop_paths([standalone_srt])
    assert win.subtitle_table.table.rowCount() == 3

    win.close()


def test_auto_detect_main_roi_button_layout_lifecycle_and_flows(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")
    demo_video = tmp_path / "movie.mp4"
    other_video = tmp_path / "other.mp4"
    demo_video.write_bytes(b"")
    other_video.write_bytes(b"")

    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1920, height=1080, fps=24.0, duration_sec=120.0),
    )

    info_messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(
            lambda _p, title, text: info_messages.append((title, text))
            or QtWidgets.QMessageBox.StandardButton.Ok
        ),
    )

    # 1) Button position, prominent QSS rules & clean fit in both dark and light themes
    for qss in (DARK_QSS, LIGHT_QSS):
        assert "QPushButton#autoDetectRoiBtn" in qss
        assert 'QPushButton#autoDetectRoiBtn[detecting="true"]:disabled' in qss

    for mode in ("dark", "light"):
        apply_theme(qapp, mode)
        win = MainWindow(check_ffmpeg_on_start=False)
        win.show()
        qapp.processEvents()

        pw = win.player_widget
        assert pw.btn_auto_detect_roi.isEnabled() is False
        assert pw.btn_auto_detect_roi.text() == "自动检测主字幕"
        assert pw.btn_auto_detect_roi.property("detecting") is False
        assert pw.btn_auto_detect_roi.geometry().right() < pw.btn_subtitle_overlay.geometry().left()
        assert pw.btn_auto_detect_roi.x() > pw.btn_fwd_5s.geometry().right()

        # Enable completed subtitles + font dropdown to verify worst-case row fit
        assert win.load_video_file(demo_video) is True
        pw.set_completed_subtitles([SubtitleEntry(RoiRole.MAIN, 1.0, 2.0, "测试字幕", 0.98)])
        pw.set_subtitle_overlay_enabled(True)
        qapp.processEvents()
        assert pw.combo_subtitle_font_size.isVisible() is True
        assert pw.btn_auto_detect_roi.geometry().right() < pw.btn_subtitle_overlay.geometry().left()
        assert pw.vol_slider.geometry().right() <= pw.width()
        assert pw.btn_auto_detect_roi.width() >= pw.btn_auto_detect_roi.sizeHint().width()

        # Verify detecting property toggle + render in both themes without clipping
        pw.set_auto_detect_running(True, video_loaded=True)
        qapp.processEvents()
        assert pw.btn_auto_detect_roi.property("detecting") is True
        assert pw.btn_auto_detect_roi.text() == "检测中..."
        pw.set_auto_detect_running(False, video_loaded=True)
        qapp.processEvents()
        assert pw.btn_auto_detect_roi.property("detecting") is False
        assert pw.btn_auto_detect_roi.text() == "自动检测主字幕"
        win.close()

    # 2) Enable/disable lifecycle across load and busy state
    win = MainWindow(check_ffmpeg_on_start=False)
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is False
    assert win.load_video_file(demo_video) is True
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is True

    win._set_busy_ui(True)
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is False
    win._set_busy_ui(False)
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is True

    # 3) Success flow preserves TOP_NOTE, updates MAIN + spinboxes + config, ignores stale path
    top_rect = NormalizedRect(0.15, 0.05, 0.70, 0.12)
    win.player_widget.set_rois({RoiRole.MAIN: NormalizedRect(0.10, 0.78, 0.80, 0.17), RoiRole.TOP_NOTE: top_rect})
    win.player_widget.canvas.set_active_role(RoiRole.TOP_NOTE)

    detected_rect = NormalizedRect(0.10, 0.85, 0.80, 0.12)
    stale_res = AutoDetectRoiResult(detected=True, rect=NormalizedRect(0.20, 0.70, 0.60, 0.10))
    win._on_auto_detect_completed(stale_res, str(other_video), "CPU")
    assert abs(win.player_widget.rois()[RoiRole.MAIN].y - 0.78) < 1e-5

    ok_res = AutoDetectRoiResult(
        detected=True,
        rect=detected_rect,
        sample_interval_sec=4.0,
        sampled_frames=28,
        matched_frames=16,
        band_count=2,
        align_mode="center",
        sample_texts=("第一句", "第二句"),
    )
    win._on_auto_detect_completed(ok_res, str(demo_video), "CPU")
    rois_after = win.player_widget.rois()
    assert abs(rois_after[RoiRole.MAIN].x - 0.10) < 1e-5
    assert abs(rois_after[RoiRole.MAIN].y - 0.85) < 1e-5
    assert abs(rois_after[RoiRole.MAIN].w - 0.80) < 1e-5
    assert abs(rois_after[RoiRole.MAIN].h - 0.12) < 1e-5
    assert abs(rois_after[RoiRole.TOP_NOTE].y - 0.05) < 1e-5
    assert win.player_widget.canvas.active_role() == RoiRole.MAIN
    assert win.player_widget.spin_y.value() == round(0.85 * 1080)
    assert win.player_widget.spin_h.value() == round(0.12 * 1080)
    remembered = win.config.get_video_rois(demo_video, touch=False)
    assert remembered is not None and abs(remembered[RoiRole.MAIN].y - 0.85) < 1e-5
    assert info_messages == []

    # 4) Not-detected flow leaves existing MAIN untouched and notifies user
    miss_res = AutoDetectRoiResult(detected=False, sampled_frames=20, reason="未发现稳定出现的多句横排字幕")
    win._on_auto_detect_completed(miss_res, str(demo_video), "CPU")
    assert abs(win.player_widget.rois()[RoiRole.MAIN].y - 0.85) < 1e-5
    assert len(info_messages) == 1
    assert info_messages[0][0] == "未检测到主字幕"
    assert "保留原字幕框" in info_messages[0][1]
    assert "软字幕" in info_messages[0][1]

    # 5) Mutual exclusion & cancellation flow during AutoDetectRoiWorker
    class _DummyEngine:
        model_display_name = "PP-OCRv6 medium"
        active_backend = "CPU"

    started = threading.Event()
    detect_calls = 0

    def _blocking_detect(
        video_path: Path,
        ffmpeg_path: Path,
        ocr_engine: object,
        *,
        meta: VideoMeta | None = None,
        cancel_event: threading.Event | None = None,
        on_progress: object = None,
    ) -> AutoDetectRoiResult:
        nonlocal detect_calls
        del video_path, ffmpeg_path, ocr_engine, meta, on_progress
        detect_calls += 1
        started.set()
        assert cancel_event is not None
        cancel_event.wait(timeout=3.0)
        return AutoDetectRoiResult(detected=False, reason="已取消")

    monkeypatch.setattr(win, "_get_or_init_engine", lambda *_a: _DummyEngine())
    monkeypatch.setattr("subtitle_ocr.ui.worker.detect_main_subtitle_roi", _blocking_detect)

    assert win.batch_panel.add_videos([other_video]) == 1

    # Simulate active playback before starting auto-detect
    pause_calls = 0
    monkeypatch.setattr(
        win.player_widget.player,
        "playbackState",
        lambda: QtMultimedia.QMediaPlayer.PlaybackState.PlayingState,
    )
    orig_pause = win.player_widget.player.pause

    def _tracked_pause() -> None:
        nonlocal pause_calls
        pause_calls += 1
        orig_pause()

    monkeypatch.setattr(win.player_widget.player, "pause", _tracked_pause)

    play_calls = 0
    monkeypatch.setattr(
        win.player_widget.player,
        "play",
        lambda: (_ for _ in ()).throw(AssertionError("play() must not run while locked")),
    )
    seek_positions: list[int] = []
    monkeypatch.setattr(win.player_widget.player, "setPosition", seek_positions.append)

    win.player_widget.btn_auto_detect_roi.click()
    assert started.wait(timeout=2.0)
    assert pause_calls >= 1
    assert win._is_busy() is True
    assert win.player_widget.btn_auto_detect_roi.text() == "检测中..."
    assert win.player_widget.btn_auto_detect_roi.property("detecting") is True
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is False
    assert win.btn_cancel_ocr.isEnabled() is True
    assert win.btn_start_ocr.isEnabled() is False
    assert win.player_widget.btn_test_frame.isEnabled() is False
    assert win.batch_panel.btn_start.isEnabled() is False
    assert win.act_batch_add.isEnabled() is False

    # Playback & ROI editing controls are locked
    for pb in (
        win.player_widget.btn_play,
        win.player_widget.btn_back_5s,
        win.player_widget.btn_prev_frame,
        win.player_widget.btn_next_frame,
        win.player_widget.btn_fwd_5s,
        win.player_widget.seek_slider,
    ):
        assert pb.isEnabled() is False
    assert win.player_widget.btn_draw_main.isEnabled() is False
    assert win.player_widget.btn_draw_top.isEnabled() is False
    assert win.player_widget.spin_x.isEnabled() is False
    assert win.player_widget.canvas.isInteractive() is False

    # Programmatic shortcuts/seeks/conflicting triggers are ignored while running
    win._on_space_shortcut()
    win.player_widget.seek_to_sec(10.0)
    win._on_open_batch_item(0)
    win.start_single_ocr()
    win.start_batch_ocr()
    assert seek_positions == []
    assert win._current_meta is not None and win._current_meta.path == demo_video

    win.cancel_active_ocr()
    deadline = time.monotonic() + 3.0
    while win._is_busy() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()

    assert win._is_busy() is False
    assert win.player_widget.btn_auto_detect_roi.text() == "自动检测主字幕"
    assert win.player_widget.btn_auto_detect_roi.property("detecting") is False
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is True
    assert win.btn_start_ocr.isEnabled() is True
    assert win.player_widget.btn_test_frame.isEnabled() is True
    assert win.batch_panel.btn_start.isEnabled() is True
    assert win.act_batch_add.isEnabled() is True
    for pb in (
        win.player_widget.btn_play,
        win.player_widget.btn_back_5s,
        win.player_widget.btn_prev_frame,
        win.player_widget.btn_next_frame,
        win.player_widget.btn_fwd_5s,
        win.player_widget.seek_slider,
    ):
        assert pb.isEnabled() is True
    assert win.player_widget.btn_draw_main.isEnabled() is True
    assert win.player_widget.btn_draw_top.isEnabled() is True
    assert win.player_widget.spin_x.isEnabled() is True
    assert win.player_widget.canvas.isInteractive() is True
    assert win.lbl_stage.text() == "已取消"

    # 6) Mutual exclusion during OCR busy state and single-frame test OCR
    pause_calls = 0
    win._set_busy_ui(True)
    assert pause_calls >= 1
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is False
    assert win.player_widget.btn_auto_detect_roi.property("detecting") is False
    assert win.player_widget.btn_test_frame.isEnabled() is False
    assert win.player_widget.btn_play.isEnabled() is False
    assert win.player_widget.canvas.isInteractive() is False
    win._set_busy_ui(False)
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is True
    assert win.player_widget.btn_test_frame.isEnabled() is True
    assert win.player_widget.btn_play.isEnabled() is True
    assert win.player_widget.canvas.isInteractive() is True

    # Single-frame test locks auto-detect, OCR, playback, ROI editing, and batch open
    calls_before = detect_calls
    win._test_frame_active = True
    win._set_busy_ui(False)
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is False
    assert win.btn_start_ocr.isEnabled() is False
    assert win.player_widget.btn_test_frame.isEnabled() is False
    assert win.player_widget.btn_play.isEnabled() is False
    assert win.player_widget.canvas.isInteractive() is False
    win.auto_detect_main_roi()
    win.start_single_ocr()
    win.start_batch_ocr()
    win._on_open_batch_item(0)
    assert detect_calls == calls_before
    assert win._current_meta.path == demo_video

    win._on_test_frame_completed({RoiRole.MAIN: ("测试", 0.99)}, "CPU")
    assert win._test_frame_active is False
    assert win.player_widget.btn_auto_detect_roi.isEnabled() is True
    assert win.btn_start_ocr.isEnabled() is True
    assert win.player_widget.btn_test_frame.isEnabled() is True
    assert win.player_widget.btn_play.isEnabled() is True
    assert win.player_widget.canvas.isInteractive() is True
    del play_calls
    win.close()


def test_ocr_finished_status_bar_shows_elapsed_minutes_and_seconds(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subtitle_ocr.ui.main_window as main_window_mod

    del qapp
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")

    assert format_ocr_elapsed(-1.0) == "0 分 0 秒"
    assert format_ocr_elapsed(0.0) == "0 分 0 秒"
    assert format_ocr_elapsed(45.97) == "0 分 46 秒"
    assert format_ocr_elapsed(59.6) == "1 分 0 秒"
    assert format_ocr_elapsed(65.2) == "1 分 5 秒"
    assert format_ocr_elapsed(125.0) == "2 分 5 秒"

    now = [100.0]
    monkeypatch.setattr(main_window_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args, **kwargs: None)

    win = MainWindow(check_ffmpeg_on_start=False)
    entries = [
        SubtitleEntry(RoiRole.MAIN, 1.0, 2.0, "第一句", 0.98),
        SubtitleEntry(RoiRole.MAIN, 3.0, 4.0, "第二句", 0.97),
    ]

    win._single_ocr_started_at = 100.0
    now[0] = 165.2
    win._on_single_finished(entries, "CPU")
    assert win.statusBar().currentMessage() == "识别完成（2 条字幕），用时 1 分 5 秒"
    assert win._single_ocr_started_at is None

    win._on_single_finished(entries, "CPU")
    assert win.statusBar().currentMessage() == "识别完成（2 条字幕）"

    win._single_ocr_started_at = 100.0
    win._on_single_cancelled()
    assert win._single_ocr_started_at is None

    win._single_ocr_started_at = 100.0
    win._on_single_failed("boom")
    assert win._single_ocr_started_at is None

    win._batch_ocr_started_at = 200.0
    now[0] = 330.0
    win._on_batch_finished("CPU")
    assert win.statusBar().currentMessage() == "批量识别完成（成功 0 个，失败 0 个），用时 2 分 10 秒"
    assert win._batch_ocr_started_at is None

    win.close()


def test_worker_cleanup_and_post_ocr_session_release(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    import subtitle_ocr.ui.worker as worker_mod
    from subtitle_ocr.models import BatchItem, OcrSettings
    from subtitle_ocr.ui.worker import (
        AutoDetectRoiWorker,
        BatchOcrWorker,
        FrameTestWorker,
        SingleOcrWorker,
    )

    class _RecordingEngine:
        model_display_name = "PP-OCRv6 medium"
        active_backend = "CoreML MLProgram (Apple GPU)"
        requested_gpu = True
        model_variant = "medium"
        requested_cpu_threads = 0
        fallback_reason = None

        def __init__(self) -> None:
            self.release_calls: list[tuple[int, int]] = []
            self.recognize_calls = 0

        def recognize(self, _crop: np.ndarray, min_confidence: float = 0.95) -> tuple[str, float]:
            del min_confidence
            self.recognize_calls += 1
            return "测试", 0.98

        def release_cached_sessions(self, *, keep_rec: int = 0, keep_det: int = 0) -> int:
            self.release_calls.append((keep_rec, keep_det))
            return 1

    engine = _RecordingEngine()
    release_snapshots: list[int] = []

    class _FakePipeline:
        def __init__(self, ocr_engine: object, ffmpeg_path: Path) -> None:
            del ocr_engine, ffmpeg_path

        def run(self, **kwargs: object) -> list[SubtitleEntry]:
            del kwargs
            self.pending_review = [SubtitleEntry(RoiRole.MAIN, 3., 4., "candidate", .81)]
            release_snapshots.append(len(engine.release_calls))
            return [SubtitleEntry(RoiRole.MAIN, 1.0, 2.0, "字幕", 0.99)]

    monkeypatch.setattr(worker_mod, "SubtitleOcrPipeline", _FakePipeline)
    monkeypatch.setattr(
        worker_mod,
        "detect_main_subtitle_roi",
        lambda **_kwargs: AutoDetectRoiResult(detected=False, reason="none"),
    )

    ff = tmp_path / "ffmpeg"
    ff.write_bytes(b"")
    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    v1.write_bytes(b"")
    v2.write_bytes(b"")
    rois = {RoiRole.MAIN: NormalizedRect(0.1, 0.75, 0.8, 0.2)}
    settings = OcrSettings()

    # 1) SingleOcrWorker releases cached sessions once on completion
    single_w = SingleOcrWorker(
        video_path=v1,
        rois=rois,
        settings=settings,
        ffmpeg_path=ff,
        engine_provider=lambda *_a: engine,  # type: ignore[arg-type]
    )
    single_w.run()
    assert release_snapshots == [0]
    assert single_w.pending_review[0].text == "candidate"
    assert engine.release_calls == [(0, 0)]

    # 2) SingleOcrWorker releases cached sessions once when pre-cancelled
    engine.release_calls.clear()
    single_cancel = SingleOcrWorker(
        video_path=v1,
        rois=rois,
        settings=settings,
        ffmpeg_path=ff,
        engine_provider=lambda *_a: engine,  # type: ignore[arg-type]
    )
    single_cancel.cancel()
    single_cancel.run()
    assert engine.release_calls == [(0, 0)]

    # 3) BatchOcrWorker keeps sessions warm between items and releases once after batch finishes
    engine.release_calls.clear()
    release_snapshots.clear()
    batch_items = [
        (0, BatchItem(video_path=v1, output_srt_path=tmp_path / "v1.srt")),
        (1, BatchItem(video_path=v2, output_srt_path=tmp_path / "v2.srt")),
    ]
    batch_w = BatchOcrWorker(
        items=batch_items,
        shared_rois=rois,
        use_shared_rois=True,
        settings=settings,
        ffmpeg_path=ff,
        engine_provider=lambda *_a: engine,  # type: ignore[arg-type]
    )
    batch_w.run()
    assert release_snapshots == [0, 0]
    assert engine.release_calls == [(0, 0)]
    assert (tmp_path / "v1.srt").exists() and (tmp_path / "v2.srt").exists()

    assert "candidate" not in (tmp_path / "v1.srt").read_text()
    assert "candidate" not in (tmp_path / "v2.srt").read_text()

    # 4) FrameTestWorker clears frame_bgr reference and does NOT release sessions
    engine.release_calls.clear()
    test_frame = np.zeros((100, 200, 3), dtype=np.uint8)
    test_w = FrameTestWorker(
        frame_bgr=test_frame,
        rois=rois,
        min_confidence=0.95,
        use_gpu=True,
        engine_provider=lambda *_a: engine,  # type: ignore[arg-type]
    )
    test_w.run()
    assert test_w.frame_bgr is None
    assert engine.recognize_calls == 1
    assert engine.release_calls == []

    # 5) AutoDetectRoiWorker does NOT release sessions
    detect_w = AutoDetectRoiWorker(
        video_meta=VideoMeta(path=v1, width=1280, height=720, fps=25.0, duration_sec=10.0),
        ffmpeg_path=ff,
        use_gpu=True,
        engine_provider=lambda *_a: engine,  # type: ignore[arg-type]
    )
    detect_w.run()
    assert engine.release_calls == []

    # 6) MainWindow clears worker references on finished and close() does not hit deleted C++ objects
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: ff)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1280, height=720, fps=25.0, duration_sec=10.0),
    )
    win = MainWindow(check_ffmpeg_on_start=False)
    win._ocr_engine = engine  # type: ignore[assignment]
    monkeypatch.setattr(win, "_get_or_init_engine", lambda *_a: engine)
    assert win.load_video_file(v1) is True
    win.start_single_ocr()
    assert win._single_worker is not None
    deadline = time.monotonic() + 3.0
    while (win._is_busy() or win._single_worker is not None) and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert win._single_worker is None
    assert not win.subtitle_table.btn_review.isHidden()
    assert win.lbl_stage.text() == "识别完成（1 条字幕，另有 1 条待核对）"
    assert win.subtitle_table.entries()[0].text == "字幕"
    assert engine.release_calls == [(0, 0)]

    # Changing quick model releases idle engine sessions
    engine.release_calls.clear()
    win._ocr_engine = engine  # type: ignore[assignment]
    small_idx = win.combo_quick_model.findData("small")
    assert small_idx >= 0
    win.combo_quick_model.setCurrentIndex(small_idx)
    assert win._ocr_engine is None
    assert engine.release_calls == [(0, 0)]
    win.close()


def test_subtitle_overlay_syncs_and_scrolls_subtitle_table(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_bytes(b"")
    demo_video = tmp_path / "demo.mp4"
    demo_video.write_bytes(b"")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda _custom=None: fake_ffmpeg)
    monkeypatch.setattr(
        "subtitle_ocr.ui.main_window.probe_video",
        lambda path, _ff: VideoMeta(path=path, width=1280, height=720, fps=25.0, duration_sec=400.0),
    )

    apply_theme(qapp, "dark")
    win = MainWindow(check_ffmpeg_on_start=False)
    win.show()
    qapp.processEvents()

    assert win.load_video_file(demo_video) is True

    entries: list[SubtitleEntry] = []
    for i in range(50):
        entries.append(
            SubtitleEntry(
                RoiRole.MAIN,
                i * 3.0 + 1.0,
                i * 3.0 + 2.5,
                f"第 {i + 1} 条主字幕",
                0.65 if i == 45 else 0.98,
            )
        )
    # Rows 50..52: long TOP_NOTE spanning across two MAIN subtitles
    entries.append(SubtitleEntry(RoiRole.TOP_NOTE, 150.0, 160.0, "顶部长期注释", 0.96))
    entries.append(SubtitleEntry(RoiRole.MAIN, 151.0, 153.0, "重叠主字幕一", 0.98))
    entries.append(SubtitleEntry(RoiRole.MAIN, 155.0, 157.0, "重叠主字幕二", 0.98))
    for i in range(53, 85):
        base_t = 162.0 + (i - 53) * 3.0
        entries.append(SubtitleEntry(RoiRole.MAIN, base_t, base_t + 1.5, f"第 {i + 1} 条主字幕", 0.97))

    win._on_single_finished(entries, "CPU")
    qapp.processEvents()

    table = win.subtitle_table.table
    vbar = table.verticalScrollBar()
    hbar = table.horizontalScrollBar()
    assert vbar.maximum() > 0

    def _assert_row_centered(row: int) -> None:
        qapp.processEvents()
        item = table.item(row, SubtitleTableWidget.COL_INDEX)
        assert item is not None
        item_rect = table.visualItemRect(item)
        vp_rect = table.viewport().rect()
        assert vp_rect.intersects(item_rect)
        assert abs(item_rect.center().y() - vp_rect.center().y()) <= item_rect.height() + 4

    def _assert_row_brush(row: int, expected: QtGui.QBrush) -> None:
        for col in range(table.columnCount()):
            cell = table.item(row, col)
            assert cell is not None
            assert cell.background() == expected

    # 2) With 字幕对照 OFF, advancing position does NOT scroll or highlight.
    win.player_widget._on_position_changed(136500)
    qapp.processEvents()
    assert vbar.value() == 0
    assert win.subtitle_table.active_playback_rows() == ()
    win.player_widget._on_position_changed(0)
    qapp.processEvents()

    # 3) Clicking Play enables 字幕对照; hitting row 45 highlights without selecting and centers it.
    win.player_widget.btn_play.click()
    win.player_widget.player.pause()
    qapp.processEvents()
    assert win.player_widget.is_subtitle_overlay_enabled() is True

    win.player_widget._on_position_changed(136500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (45,)
    _assert_row_brush(45, win.subtitle_table._active_playback_brush())
    assert table.selectionModel() is not None and table.selectionModel().selectedRows() == []
    assert win.subtitle_table.btn_delete.isEnabled() is False
    _assert_row_centered(45)
    assert hbar.value() == 0

    # 4) Manual scroll within the same active cue does NOT re-scroll; hitting row 46 scrolls again.
    vbar.setValue(0)
    qapp.processEvents()
    win.player_widget._on_position_changed(136800)
    qapp.processEvents()
    assert vbar.value() == 0
    assert win.subtitle_table.active_playback_rows() == (45,)

    win.player_widget._on_position_changed(139500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (46,)
    _assert_row_brush(45, win.subtitle_table._low_conf_brush)
    _assert_row_brush(46, win.subtitle_table._active_playback_brush())
    _assert_row_centered(46)

    # 5) Entering a gap clears highlight and restores low-confidence tint without scrolling.
    win.player_widget._on_position_changed(136500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (45,)
    vbar_before_gap = vbar.value()
    win.player_widget._on_position_changed(138000)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == ()
    _assert_row_brush(45, win.subtitle_table._low_conf_brush)
    assert vbar.value() == vbar_before_gap

    # 6) Overlapping TOP_NOTE + multiple MAIN cues:
    win.player_widget._on_position_changed(150500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (50,)
    _assert_row_centered(50)

    win.player_widget._on_position_changed(151500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (50, 51)
    _assert_row_brush(50, win.subtitle_table._active_playback_brush())
    _assert_row_brush(51, win.subtitle_table._active_playback_brush())
    _assert_row_centered(51)

    # When MAIN (row 51) ends while TOP_NOTE (row 50) remains active, do NOT scroll backwards.
    vbar.setValue(0)
    qapp.processEvents()
    win.player_widget._on_position_changed(153500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (50,)
    _assert_row_brush(50, win.subtitle_table._active_playback_brush())
    _assert_row_brush(51, QtGui.QBrush())
    assert vbar.value() == 0

    # When the next MAIN (row 52) hits, highlight both and scroll to row 52.
    win.player_widget._on_position_changed(155500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (50, 52)
    _assert_row_brush(50, win.subtitle_table._active_playback_brush())
    _assert_row_brush(52, win.subtitle_table._active_playback_brush())
    _assert_row_centered(52)

    # 7) Clicking a row in table seeks & highlights without scrolling (including delayed positionChanged).
    vbar.setValue(10)
    qapp.processEvents()
    win.subtitle_table._on_cell_clicked(2, SubtitleTableWidget.COL_TEXT)
    qapp.processEvents()
    assert win.player_widget._last_pos_ms == 7750
    assert win.player_widget.lbl_time.text().startswith("00:00:07.750")
    assert win.player_widget._suppress_position_scroll is True
    assert win.subtitle_table.active_playback_rows() == (2,)
    _assert_row_brush(2, win.subtitle_table._active_playback_brush())
    assert vbar.value() == 10

    win.player_widget._on_position_changed(7750)
    win.player_widget._on_position_changed(7800)
    qapp.processEvents()
    assert vbar.value() == 10

    # Relative seek / stepping re-enables sync scroll and centers the newly hit cue.
    monkeypatch.setattr(win.player_widget.player, "position", lambda: 136500)
    win.player_widget.seek_relative_ms(3000)
    qapp.processEvents()
    assert win.player_widget._suppress_position_scroll is False
    assert win.subtitle_table.active_playback_rows() == (46,)
    _assert_row_centered(46)

    # Poll tick inside the same cue does NOT re-scroll after manual scroll.
    vbar.setValue(0)
    qapp.processEvents()
    monkeypatch.setattr(win.player_widget.player, "position", lambda: 139700)
    win.player_widget._on_subtitle_poll_tick()
    qapp.processEvents()
    assert vbar.value() == 0
    monkeypatch.setattr(win.player_widget.player, "position", lambda: 142500)
    win.player_widget._on_subtitle_poll_tick()
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (47,)
    _assert_row_centered(47)

    # 8) Inline edit and row deletion (after & before active row) preserve/shift highlight without scrolling.
    win.player_widget.seek_to_sec(168.5, pause=True)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (55,)
    _assert_row_centered(55)
    vbar_before_edit = vbar.value()

    item55 = table.item(55, SubtitleTableWidget.COL_TEXT)
    assert item55 is not None
    item55.setText("修改后的第56条字幕")
    qapp.processEvents()
    assert win.player_widget.canvas.subtitle_texts()[RoiRole.MAIN] == "修改后的第56条字幕"
    assert win.subtitle_table.active_playback_rows() == (55,)
    _assert_row_brush(55, win.subtitle_table._active_playback_brush())
    assert vbar.value() == vbar_before_edit

    table.selectRow(60)
    win.subtitle_table.delete_selected()
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (55,)
    _assert_row_brush(55, win.subtitle_table._active_playback_brush())
    assert vbar.value() == vbar_before_edit

    sel_model = table.selectionModel()
    assert sel_model is not None
    sel_flags = (
        QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
        | QtCore.QItemSelectionModel.SelectionFlag.Rows
    )
    sel_model.select(table.model().index(10, 0), sel_flags)
    win.subtitle_table.delete_selected()
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == (54,)
    _assert_row_brush(54, win.subtitle_table._active_playback_brush())
    _assert_row_brush(55, QtGui.QBrush())
    assert vbar.value() == vbar_before_edit

    # 9) Toggling 字幕对照 OFF clears highlight & stops sync scroll; toggling ON restores & centers current hit.
    win.player_widget.btn_subtitle_overlay.click()
    qapp.processEvents()
    assert win.player_widget.is_subtitle_overlay_enabled() is False
    assert win.subtitle_table.active_playback_rows() == ()
    _assert_row_brush(54, QtGui.QBrush())

    win.player_widget._on_position_changed(198500)
    qapp.processEvents()
    assert win.subtitle_table.active_playback_rows() == ()
    assert vbar.value() == vbar_before_edit

    win.player_widget.btn_subtitle_overlay.click()
    qapp.processEvents()
    assert win.player_widget.is_subtitle_overlay_enabled() is True
    assert win.subtitle_table.active_playback_rows() == (63,)
    _assert_row_brush(63, win.subtitle_table._active_playback_brush())
    _assert_row_centered(63)

    # 10) Theme switching updates active highlight brush cleanly and renders cleanly.
    for mode in ("light", "dark"):
        apply_theme(qapp, mode)
        qapp.processEvents()
        _assert_row_brush(63, win.subtitle_table._active_playback_brush())
        img = QtGui.QImage(win.size(), QtGui.QImage.Format.Format_ARGB32)
        win.render(img)
        assert not img.isNull()

    win.close()


def test_per_video_batch_selection_and_safe_publication(qapp, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from subtitle_ocr.ui import worker
    from subtitle_ocr.models import BatchItemStatus

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda *_: tmp_path / "ffmpeg")
    win = MainWindow(check_ffmpeg_on_start=False)
    sources = [tmp_path / name for name in ("a.mkv", "b.mp4", "b.mkv", "d.mp4")]
    for path in sources:
        path.touch()
    (tmp_path / "b.srt").write_text("人工校对")
    panel = win.batch_panel
    assert panel.add_videos(sources) == len(sources)
    assert not panel.use_shared_rois()
    rects = [NormalizedRect(0.1, y, 0.8, 0.1) for y in (0.8, 0.7, 0.6)]
    panel.item_at(0).custom_rois = {RoiRole.MAIN: rects[0]}
    win.config.set_video_rois(sources[0], {RoiRole.MAIN: rects[2]})
    win.config.set_video_rois(sources[1], {RoiRole.MAIN: rects[1]})
    detected = []
    used = []

    def locate(**kwargs):
        detected.append(kwargs["video_path"])
        if detected[-1] == sources[-1]:
            return AutoDetectRoiResult(False, reason="no band")
        kwargs["on_progress"](1.0, "已定位主字幕区域")
        assert win.progress_bar.value() == 10
        return AutoDetectRoiResult(True, rects[2])

    def run(self, **kwargs):
        used.append(kwargs["rois"][RoiRole.MAIN])
        kwargs["on_progress"](0.60, "阶段 2/3：提取字幕图像")
        assert win.progress_bar.value() == (64 if len(used) == 3 else 60)
        assert win.lbl_stage.text() == f"[队列 #{len(used)}] 阶段 2/3：提取字幕图像"
        return [SubtitleEntry(RoiRole.MAIN, 1, 2, "输出")]

    monkeypatch.setattr(worker, "detect_main_subtitle_roi", locate)
    monkeypatch.setattr(worker.SubtitleOcrPipeline, "run", run)
    monkeypatch.setattr(
        win,
        "_get_or_init_engine",
        lambda *_: SimpleNamespace(model_display_name="model", active_backend="CPU"),
    )
    monkeypatch.setattr(worker.BatchOcrWorker, "start", worker.BatchOcrWorker.run)
    win.start_batch_ocr()
    assert detected == sources[2:] and used == rects
    assert win.lbl_stage.text() == "批量识别完成（成功 3 个，失败 1 个）"
    assert [it.result_rois[RoiRole.MAIN] for it in panel.items()[:3]] == rects
    assert panel.item_at(3).status == BatchItemStatus.FAILED
    assert "未检测到主字幕" in panel.item_at(3).error_message
    assert not sources[3].with_suffix(".srt").exists()
    assert (tmp_path / "b.srt").read_text() == "人工校对"
    for i, name in enumerate(["a.srt", "b.ocr.srt", "b.ocr.2.srt"]):
        assert panel.table.item(i, panel.COL_OUTPUT).text() == name
        assert "输出" in (tmp_path / name).read_text()
    win.close()


def test_batch_completion_follows_srt_write_and_counts_only_current_run(qapp, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from subtitle_ocr.models import BatchItemStatus
    from subtitle_ocr.ui import worker

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    win = MainWindow(check_ffmpeg_on_start=False)
    panel = win.batch_panel
    sources = [tmp_path / f"{index}.mp4" for index in range(4)]
    for path in sources:
        path.touch()
    assert panel.add_videos(sources) == 4
    panel.chk_shared_roi.setChecked(True)
    panel.update_item_state(0, BatchItemStatus.DONE, 1.0)
    monkeypatch.setattr(win, "_require_ffmpeg", lambda: tmp_path / "ffmpeg")
    monkeypatch.setattr(
        win, "_get_or_init_engine",
        lambda *_: SimpleNamespace(model_display_name="model", active_backend="CPU"),
    )
    monkeypatch.setattr(worker.BatchOcrWorker, "start", worker.BatchOcrWorker.run)
    original_write = worker.write_batch_srt
    writes = []
    progress = []
    win.progress_bar.valueChanged.connect(progress.append)

    def run(self, **kwargs):
        kwargs["on_progress"](.99, "阶段 3/3：筛选并生成字幕结果")
        kwargs["on_progress"](1., "识别完成")
        if kwargs["video_path"] == sources[-1]:
            win._batch_worker.cancel()
        return [SubtitleEntry(RoiRole.MAIN, 1., 2., "输出")]

    def save(entries, path):
        writes.append((path, win.progress_bar.value(), win.lbl_stage.text()))
        if path.stem == "2":
            raise OSError("write failed")
        return original_write(entries, path)

    monkeypatch.setattr(worker.SubtitleOcrPipeline, "run", run)
    monkeypatch.setattr(worker, "write_batch_srt", save)
    win.start_batch_ocr()
    assert writes == [
        (sources[i].with_suffix(".srt"), 99, f"[队列 #{i+1}] 正在保存 SRT 字幕文件…")
        for i in (1, 2)
    ]
    assert progress.count(100) == 1
    assert panel.item_at(1).output_srt_path.is_file()
    assert panel.item_at(2).status == BatchItemStatus.FAILED
    assert panel.item_at(3).status == BatchItemStatus.CANCELLED
    assert win.lbl_stage.text() == "批量识别已取消（完成 1 个，失败 1 个，取消 1 个）"
    win.close()


def test_cancelled_ocr_preserves_proofreading(qapp, tmp_path, monkeypatch):
    from subtitle_ocr.ui.worker import SingleOcrWorker

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr("subtitle_ocr.ui.main_window.find_ffmpeg", lambda *_: tmp_path / "ffmpeg")
    win = MainWindow(check_ffmpeg_on_start=False)
    win._current_meta = VideoMeta(tmp_path / "film.mp4", 1280, 720, 25.0, 10.0)
    entry = SubtitleEntry(RoiRole.MAIN, 1.0, 2.0, "已校对")
    win.subtitle_table.set_entries([entry])
    win.player_widget.set_completed_subtitles([entry])
    win._last_imported_srt_path = tmp_path / "old.srt"
    monkeypatch.setattr(SingleOcrWorker, "start", lambda self: None)
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *_: None)
    for failed in (True, False):
        win.start_single_ocr()
        assert not win.subtitle_table.isEnabled()
        if failed:
            win._single_worker.failed.emit("test")
        else:
            win._single_worker.cancelled.emit()
        assert win.subtitle_table.isEnabled()
        assert win.subtitle_table.entries() == [entry]
        assert win._last_imported_srt_path == tmp_path / "old.srt"
        assert win.player_widget.has_completed_subtitles()
    win.close()


def test_config_damage_is_local(tmp_path):
    cfg = AppConfig()
    path = tmp_path / "film.mkv"
    cfg.set_video_rois(path, {RoiRole.MAIN: NormalizedRect(0.1, 0.4, 0.8, 0.1)})
    raw = cfg.to_dict()
    raw["ocr_settings"].update(min_confidence="bad", cpu_threads=None, sample_fps=10, use_gpu=False)
    raw["config_version"] = "invalid"
    recovered = AppConfig.from_dict(raw)
    assert recovered.get_video_rois(path) == cfg.get_video_rois(path)
    assert recovered.ocr_settings.sample_fps == 10 and not recovered.ocr_settings.use_gpu
    assert recovered.ocr_settings.min_confidence == 0.90


def test_concurrent_batch_writes_never_replace_subtitles(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from subtitle_ocr.core.srt import write_batch_srt

    path = tmp_path / "film.srt"
    path.write_text("old")

    def export(i):
        return write_batch_srt([SubtitleEntry(RoiRole.MAIN, 1.0, 2.0, str(i))], path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(export, range(6)))
    assert len(set(results)) == 6
    assert path.read_text() == "old"
    assert all(p.read_text().endswith(f"\n{i}\n") for i, p in enumerate(results))
    assert len(list(tmp_path.iterdir())) == 7
    with pytest.raises(OSError):
        write_batch_srt([], path / "bad.srt")


def test_close_defers_until_worker_stops(qapp, tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("subtitle_ocr.config.get_app_config_dir", lambda: tmp_path / "cfg")
    win = MainWindow(check_ffmpeg_on_start=False)
    pending = []
    cancelled = []
    win._single_worker = SimpleNamespace(
        isRunning=lambda: True, cancel=lambda: cancelled.append(True)
    )
    monkeypatch.setattr(QtCore.QTimer, "singleShot", lambda ms, callback: pending.append(callback))
    event = QtGui.QCloseEvent()
    win.closeEvent(event)
    assert not event.isAccepted()
    assert cancelled and pending
    win._single_worker = None
    assert pending[-1]() is True


def test_candidate_restore_is_explicit_and_resets_with_new_results(qapp, monkeypatch):
    from subtitle_ocr.core.srt import entries_to_srt

    table = SubtitleTableWidget()
    main = SubtitleEntry(RoiRole.MAIN, 2, 3, "accepted", .99, review_note="A / B")
    earlier = SubtitleEntry(RoiRole.MAIN, 0, 1, "earlier", .8, review_note="check")
    later = SubtitleEntry(RoiRole.MAIN, 4, 5, "later", .85)
    table.set_entries([main])
    table.set_pending_review([later, earlier])
    assert not table.btn_review.isHidden()
    assert not table.table.item(0, table.COL_CONF).toolTip()
    assert table.table.item(0, table.COL_TEXT).background() == QtGui.QBrush()
    assert "earlier" not in entries_to_srt(table.entries())
    assert "A / B" not in entries_to_srt(table.entries())

    def choose_first(dialog):
        rows = dialog.findChild(QtWidgets.QListWidget)
        rows.item(0).setCheckState(QtCore.Qt.CheckState.Checked)
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(QtWidgets.QDialog, "exec", choose_first)
    table.btn_review.click()
    assert [e.text for e in table.entries()] == ["earlier", "accepted"]
    assert table.table.item(0, table.COL_TEXT).background() == table._low_conf_brush
    assert "90%" in table.table.item(0, table.COL_CONF).toolTip()
    assert table.table.item(1, table.COL_TEXT).background() == QtGui.QBrush()
    assert "later" not in entries_to_srt(table.entries())
    assert "earlier" in entries_to_srt(table.entries())
    table.set_entries([main])
    assert table.btn_review.isHidden()
    table.close()


def test_warning_follows_original_ocr_gate_after_restore_and_playback(qapp):
    from types import SimpleNamespace

    from subtitle_ocr.core.timeline import render
    from subtitle_ocr.models import OcrSettings

    role = RoiRole.MAIN
    settings = OcrSettings(min_confidence=.75)
    events = [
        SimpleNamespace(start_sec=i, end_sec=i + 1, review_note="空格")
        for i in range(4)
    ]
    events[3].ownership_note = "归属存疑"
    values = {(role, i): (str(i), score, []) for i, score in enumerate((.75, .999, .749, .99))}
    pending = []
    accepted = render({role: events}, values, settings, 4, pending=pending)
    assert [e.text for e in accepted] == ["0", "1"]
    assert [e.review_note for e in pending] == ["置信度低于本次识别阈值 75%", "归属存疑"]
    settings.min_confidence = .99
    table = SubtitleTableWidget()
    table.set_entries(accepted)
    table.set_pending_review(pending)
    table._restore_candidates({0, 1})
    table.set_active_playback_rows([0, 1, 2, 3])
    table.clear_active_playback_rows()
    for row in range(4):
        expected = table._low_conf_brush if row == 2 else QtGui.QBrush()
        for col in range(table.table.columnCount()):
            assert table.table.item(row, col).background() == expected
        conf = table.table.item(row, table.COL_CONF)
        if row == 2:
            assert conf.text() == "<75%" and "75%" in conf.toolTip()
        else:
            assert not conf.toolTip()
    table.close()
