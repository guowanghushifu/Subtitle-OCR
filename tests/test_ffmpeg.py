"""Tests for FFmpeg discovery, video probing, ROI frame streaming, and cancellation."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from subtitle_ocr.core.ffmpeg import (
    extract_single_frame,
    extract_window_frames,
    find_ffmpeg,
    probe_video,
    stream_roi_frames,
)
from subtitle_ocr.models import RoiRole


def _make_dummy_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def test_find_ffmpeg_priority_custom_over_app_and_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_ff = _make_dummy_executable(tmp_path / "custom" / "ffmpeg")
    app_dir = tmp_path / "app_dir"
    _make_dummy_executable(app_dir / "ffmpeg")

    monkeypatch.setattr(sys, "executable", str(app_dir / "python"))
    monkeypatch.chdir(tmp_path)

    assert find_ffmpeg(str(custom_ff)) == custom_ff.resolve()
    assert find_ffmpeg(None) == (app_dir / "ffmpeg").resolve()


def test_find_ffmpeg_macos_app_sibling_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform != "darwin":
        pytest.skip("macOS .app bundle layout check")

    dist_dir = tmp_path / "dist"
    exe = dist_dir / "SubtitleOCR.app" / "Contents" / "MacOS" / "SubtitleOCR"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("", encoding="utf-8")

    sibling_ff = _make_dummy_executable(dist_dir / "ffmpeg")
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.chdir(tmp_path)

    assert find_ffmpeg(None) == sibling_ff.resolve()


def test_probe_and_stream_single_and_dual_roi(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None, "ffmpeg must be installed locally for ffmpeg tests"

    sample_mp4 = tmp_path / "probe_test.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=25:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    meta = probe_video(sample_mp4, ff)
    assert meta.width == 640
    assert meta.height == 360
    assert abs(meta.fps - 25.0) < 0.2
    assert 1.8 <= meta.duration_sec <= 2.2

    # Fallback probing without ffprobe
    meta_no_probe = probe_video(sample_mp4, ff, ffprobe_path=None)
    assert meta_no_probe.width == 640
    assert meta_no_probe.height == 360

    # Single ROI stream
    single_frames = list(
        stream_roi_frames(
            video_path=sample_mp4,
            roi_pixel_rects={RoiRole.MAIN: (40, 260, 560, 80)},
            sample_fps=2.0,
            ffmpeg_path=ff,
        )
    )
    assert len(single_frames) >= 3
    assert single_frames[0][1][RoiRole.MAIN].shape == (80, 560, 3)

    # Dual ROI vstack stream with mismatched widths
    dual_frames = list(
        stream_roi_frames(
            video_path=sample_mp4,
            roi_pixel_rects={
                RoiRole.MAIN: (40, 260, 560, 80),
                RoiRole.TOP_NOTE: (80, 16, 400, 50),
            },
            sample_fps=2.0,
            ffmpeg_path=ff,
        )
    )
    assert len(dual_frames) >= 3
    assert dual_frames[0][1][RoiRole.MAIN].shape == (80, 560, 3)
    assert dual_frames[0][1][RoiRole.TOP_NOTE].shape == (50, 400, 3)

    # Cancellation stops streaming promptly
    cancel = threading.Event()
    collected = []
    for ts, frame_map in stream_roi_frames(
        video_path=sample_mp4,
        roi_pixel_rects={RoiRole.MAIN: (0, 0, 120, 60)},
        sample_fps=10.0,
        ffmpeg_path=ff,
        cancel_event=cancel,
    ):
        collected.append(ts)
        if len(collected) == 2:
            cancel.set()
    assert len(collected) == 2

    # Single frame extract
    one = extract_single_frame(sample_mp4, 0.5, ff, frame_size=(640, 360))
    assert one is not None and one.shape == (360, 640, 3)


def test_odd_dimension_roi_stream_and_window_alignment(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None, "ffmpeg must be installed locally for ffmpeg tests"

    sample_mp4 = tmp_path / "odd_roi_test.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            (
                "color=c=black:s=640x360:r=25:d=4,"
                "drawbox=x=0:y=210:w=640:h=20:color=lime:t=fill,"
                "drawbox=x=0:y=280:w=640:h=20:color=blue:t=fill"
            ),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    meta = probe_video(sample_mp4, ff)
    odd_main = (15, 201, 301, 101)
    odd_top = (15, 11, 201, 51)

    def _assert_green_bar_unshifted(roi_img: object) -> None:
        arr = roi_img  # np.ndarray (101, 301, 3)
        assert arr.shape == (101, 301, 3)  # type: ignore[attr-defined]
        assert float(arr[12:26, :, 1].mean()) > 150.0  # type: ignore[index]
        assert float(arr[0:6, :, 1].mean()) < 25.0  # type: ignore[index]
        assert float(arr[35:70, :, 1].mean()) < 25.0  # type: ignore[index]

    single_frames = list(
        stream_roi_frames(
            video_path=sample_mp4,
            roi_pixel_rects={RoiRole.MAIN: odd_main},
            sample_fps=5.0,
            ffmpeg_path=ff,
        )
    )
    assert len(single_frames) == 20
    for _, frame_map in single_frames:
        assert frame_map[RoiRole.MAIN].shape == (101, 301, 3)
    _assert_green_bar_unshifted(single_frames[-1][1][RoiRole.MAIN])

    dual_frames = list(
        stream_roi_frames(
            video_path=sample_mp4,
            roi_pixel_rects={RoiRole.MAIN: odd_main, RoiRole.TOP_NOTE: odd_top},
            sample_fps=5.0,
            ffmpeg_path=ff,
        )
    )
    assert len(dual_frames) == 20
    for _, frame_map in dual_frames:
        assert frame_map[RoiRole.MAIN].shape == (101, 301, 3)
        assert frame_map[RoiRole.TOP_NOTE].shape == (51, 201, 3)
    _assert_green_bar_unshifted(dual_frames[-1][1][RoiRole.MAIN])

    one = extract_single_frame(sample_mp4, 1.0, ff, crop_rect=odd_main)
    assert one is not None
    _assert_green_bar_unshifted(one)

    win_frames = extract_window_frames(
        video_path=sample_mp4,
        meta=meta,
        crop_rect=odd_main,
        start_sec=1.05,
        end_sec=1.60,
        ffmpeg_path=ff,
    )
    assert len(win_frames) >= 13
    assert win_frames[0][0] == pytest.approx(1.04, abs=1e-6)
    for i in range(len(win_frames) - 1):
        assert (win_frames[i + 1][0] - win_frames[i][0]) == pytest.approx(0.04, abs=1e-6)
    _assert_green_bar_unshifted(win_frames[-1][1])
