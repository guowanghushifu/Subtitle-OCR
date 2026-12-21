"""Tests for HDR-to-SDR tone mapping and VideoPlayerWidget proxy QVideoSink integration."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtCore, QtMultimedia, QtWidgets

if sys.platform != "win32":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from subtitle_ocr.core.ffmpeg import find_ffmpeg, probe_video  # noqa: E402
from subtitle_ocr.models import VideoMeta  # noqa: E402
from subtitle_ocr.ui.hdr_tonemap import (  # noqa: E402
    convert_hdr_video_frame_to_rgb,
    is_hdr_video_frame,
    presentation_size_for_frame,
    rgb_to_qimage,
    tonemap_yuv_planes_to_rgb,
)
from subtitle_ocr.ui.video_player import VideoPlayerWidget  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    inst = QtWidgets.QApplication.instance()
    if inst is None:
        inst = QtWidgets.QApplication(["subtitle-ocr-hdr-test"])
    return inst


def _pq_oetf(nits: float) -> float:
    m1 = 2610.0 / 16384.0
    m2 = (2523.0 / 4096.0) * 128.0
    c1 = 3424.0 / 4096.0
    c2 = (2413.0 / 4096.0) * 32.0
    c3 = (2392.0 / 4096.0) * 32.0
    y = (max(0.0, nits) / 10000.0) ** m1
    return ((c1 + c2 * y) / (1.0 + c3 * y)) ** m2


def _make_neutral_hdr_frame(
    width: int,
    height: int,
    pixel_format: QtMultimedia.QVideoFrameFormat.PixelFormat,
    *,
    y_val_10bit: int = 720,
    color_transfer: QtMultimedia.QVideoFrameFormat.ColorTransfer = (
        QtMultimedia.QVideoFrameFormat.ColorTransfer.ColorTransfer_ST2084
    ),
    color_space: QtMultimedia.QVideoFrameFormat.ColorSpace = (
        QtMultimedia.QVideoFrameFormat.ColorSpace.ColorSpace_BT2020
    ),
    rotation: QtMultimedia.QtVideo.Rotation = QtMultimedia.QtVideo.Rotation.None_,
    scan_direction: QtMultimedia.QVideoFrameFormat.Direction = (
        QtMultimedia.QVideoFrameFormat.Direction.TopToBottom
    ),
    mirrored: bool = False,
) -> QtMultimedia.QVideoFrame:
    fmt = QtMultimedia.QVideoFrameFormat(QtCore.QSize(width, height), pixel_format)
    fmt.setColorSpace(color_space)
    fmt.setColorTransfer(color_transfer)
    fmt.setColorRange(QtMultimedia.QVideoFrameFormat.ColorRange.ColorRange_Video)
    fmt.setRotation(rotation)
    fmt.setScanLineDirection(scan_direction)
    fmt.setMirrored(mirrored)

    frame = QtMultimedia.QVideoFrame(fmt)
    assert frame.map(QtMultimedia.QVideoFrame.MapMode.WriteOnly)
    try:
        pf = QtMultimedia.QVideoFrameFormat.PixelFormat
        uv_h = (height + 1) // 2
        uv_w = (width + 1) // 2

        if pixel_format in (pf.Format_P010, pf.Format_P016):
            y_arr = np.frombuffer(frame.bits(0), dtype=np.uint16).reshape(
                height, frame.bytesPerLine(0) // 2
            )
            y_arr[:, :width] = np.uint16(y_val_10bit << 6)
            uv_arr = np.frombuffer(frame.bits(1), dtype=np.uint16).reshape(
                uv_h, frame.bytesPerLine(1) // 2
            )
            uv_arr[:, : uv_w * 2] = np.uint16(512 << 6)
        elif pixel_format == pf.Format_YUV420P10:
            y_arr = np.frombuffer(frame.bits(0), dtype=np.uint16).reshape(
                height, frame.bytesPerLine(0) // 2
            )
            y_arr[:, :width] = np.uint16(y_val_10bit)
            for p in (1, 2):
                c_arr = np.frombuffer(frame.bits(p), dtype=np.uint16).reshape(
                    uv_h, frame.bytesPerLine(p) // 2
                )
                c_arr[:, :uv_w] = np.uint16(512)
        elif pixel_format in (pf.Format_NV12, pf.Format_NV21):
            y8 = y_val_10bit >> 2
            y_arr = np.frombuffer(frame.bits(0), dtype=np.uint8).reshape(
                height, frame.bytesPerLine(0)
            )
            y_arr[:, :width] = y8
            uv_arr = np.frombuffer(frame.bits(1), dtype=np.uint8).reshape(
                uv_h, frame.bytesPerLine(1)
            )
            uv_arr[:, : uv_w * 2] = 128
        elif pixel_format in (pf.Format_YUV420P, pf.Format_YV12):
            y8 = y_val_10bit >> 2
            y_arr = np.frombuffer(frame.bits(0), dtype=np.uint8).reshape(
                height, frame.bytesPerLine(0)
            )
            y_arr[:, :width] = y8
            for p in (1, 2):
                c_arr = np.frombuffer(frame.bits(p), dtype=np.uint8).reshape(
                    uv_h, frame.bytesPerLine(p)
                )
                c_arr[:, :uv_w] = 128
        else:
            raise AssertionError(f"Unsupported test format: {pixel_format}")
    finally:
        frame.unmap()
    return frame


def test_tonemap_pq_and_hlg_luminance_curves() -> None:
    def eval_pq_nits(nits: float) -> int:
        y8 = int(round(16.0 + 219.0 * _pq_oetf(nits)))
        rgb = tonemap_yuv_planes_to_rgb(
            np.full((1, 1), y8, dtype=np.uint8),
            np.full((1, 1), 128, dtype=np.uint8),
            np.full((1, 1), 128, dtype=np.uint8),
            transfer="smpte2084",
            bt2020=True,
            full_range=False,
        )
        assert abs(int(rgb[0, 0, 0]) - int(rgb[0, 0, 1])) <= 1
        assert abs(int(rgb[0, 0, 1]) - int(rgb[0, 0, 2])) <= 1
        return int(rgb[0, 0, 1])

    s0 = eval_pq_nits(0.0)
    s18 = eval_pq_nits(18.0)
    s100 = eval_pq_nits(100.0)
    s203 = eval_pq_nits(203.0)
    s1000 = eval_pq_nits(1000.0)

    assert s0 == 0
    assert 78 <= s18 <= 92
    assert 178 <= s100 <= 194
    assert 220 <= s203 <= 236
    assert 250 <= s1000 <= 255
    assert s0 < s18 < s100 < s203 < s1000

    def eval_hlg_v(v: float) -> int:
        y8 = int(round(16.0 + 219.0 * v))
        rgb = tonemap_yuv_planes_to_rgb(
            np.full((1, 1), y8, dtype=np.uint8),
            np.full((1, 1), 128, dtype=np.uint8),
            np.full((1, 1), 128, dtype=np.uint8),
            transfer="arib-std-b67",
            bt2020=True,
            full_range=False,
        )
        return int(rgb[0, 0, 1])

    h0 = eval_hlg_v(0.0)
    h50 = eval_hlg_v(0.5)
    h75 = eval_hlg_v(0.75)
    h100 = eval_hlg_v(1.0)
    assert h0 == 0
    assert 130 <= h50 <= 145
    assert 220 <= h75 <= 236
    assert h100 == 255
    assert h0 < h50 < h75 < h100


def test_tonemap_bt2020_saturated_primaries_no_wraparound() -> None:
    # Saturated red, green, blue in limited BT.2020 YUV
    cases = [
        ("red", 90, 90, 230, 0),
        ("green", 145, 50, 45, 1),
        ("blue", 45, 235, 115, 2),
    ]
    for name, yv, uv, vv, dom_idx in cases:
        rgb = tonemap_yuv_planes_to_rgb(
            np.full((2, 2), yv, dtype=np.uint8),
            np.full((2, 2), uv, dtype=np.uint8),
            np.full((2, 2), vv, dtype=np.uint8),
            transfer="smpte2084",
            bt2020=True,
            full_range=False,
        )
        assert rgb.dtype == np.uint8
        pixel = rgb[0, 0]
        assert int(pixel[dom_idx]) > 100, f"{name} dominant channel too dim: {pixel}"
        for idx in range(3):
            if idx != dom_idx:
                assert int(pixel[dom_idx]) > int(pixel[idx]), f"{name} channel ordering invalid: {pixel}"


@pytest.mark.parametrize(
    "pixel_format",
    [
        QtMultimedia.QVideoFrameFormat.PixelFormat.Format_P010,
        QtMultimedia.QVideoFrameFormat.PixelFormat.Format_YUV420P10,
        QtMultimedia.QVideoFrameFormat.PixelFormat.Format_NV12,
        QtMultimedia.QVideoFrameFormat.PixelFormat.Format_YUV420P,
    ],
)
def test_convert_hdr_video_frame_formats_and_downscale(
    qapp: QtWidgets.QApplication,
    pixel_format: QtMultimedia.QVideoFrameFormat.PixelFormat,
) -> None:
    del qapp
    # 10-bit code for ~1000 nits in PQ limited range: (16 + 219 * 0.7518) * 4 ≈ 723
    frame = _make_neutral_hdr_frame(320, 180, pixel_format, y_val_10bit=723)
    assert is_hdr_video_frame(frame) is True

    scaled = convert_hdr_video_frame_to_rgb(frame, max_width=160)
    assert scaled is not None
    assert scaled.shape == (90, 160, 3)
    assert int(scaled[45, 80, 0]) >= 245

    full = convert_hdr_video_frame_to_rgb(frame, max_width=None)
    assert full is not None
    assert full.shape == (180, 320, 3)
    assert int(full[90, 160, 0]) >= 245

    qimg = rgb_to_qimage(scaled)
    assert not qimg.isNull()
    assert qimg.size() == QtCore.QSize(160, 90)


def test_hdr_frame_detection_and_geometry_transforms(qapp: QtWidgets.QApplication) -> None:
    del qapp
    pf = QtMultimedia.QVideoFrameFormat.PixelFormat.Format_P010
    ct = QtMultimedia.QVideoFrameFormat.ColorTransfer

    sdr = _make_neutral_hdr_frame(32, 16, pf, color_transfer=ct.ColorTransfer_BT709)
    assert is_hdr_video_frame(sdr) is False
    assert is_hdr_video_frame(sdr, "smpte2084") is False

    unknown = _make_neutral_hdr_frame(32, 16, pf, color_transfer=ct.ColorTransfer_Unknown)
    assert is_hdr_video_frame(unknown) is False
    assert is_hdr_video_frame(unknown, "smpte2084") is True

    hlg = _make_neutral_hdr_frame(32, 16, pf, color_transfer=ct.ColorTransfer_STD_B67)
    assert is_hdr_video_frame(hlg) is True

    # Build a P010 frame bright only in top-left quadrant, test Clockwise90 + BottomToTop + mirror
    rot_frame = _make_neutral_hdr_frame(
        32,
        16,
        pf,
        y_val_10bit=64,
        rotation=QtMultimedia.QtVideo.Rotation.Clockwise90,
        scan_direction=QtMultimedia.QVideoFrameFormat.Direction.BottomToTop,
        mirrored=True,
    )
    assert rot_frame.map(QtMultimedia.QVideoFrame.MapMode.WriteOnly)
    try:
        y_arr = np.frombuffer(rot_frame.bits(0), dtype=np.uint16).reshape(
            16, rot_frame.bytesPerLine(0) // 2
        )
        y_arr[:8, :16] = np.uint16(723 << 6)
    finally:
        rot_frame.unmap()

    assert presentation_size_for_frame(rot_frame) == QtCore.QSizeF(16.0, 32.0)
    rgb = convert_hdr_video_frame_to_rgb(rot_frame, max_width=None)
    assert rgb is not None
    assert rgb.shape == (32, 16, 3)
    # After BottomToTop flip -> bottom-left; Clockwise90 -> top-left; horizontal mirror -> top-right!
    assert int(rgb[4, 12, 0]) >= 245
    assert int(rgb[4, 4, 0]) <= 10


def test_player_widget_hdr_intercept_and_sdr_passthrough(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    player = VideoPlayerWidget()
    player.resize(640, 400)
    player.show()
    qapp.processEvents()

    pf = QtMultimedia.QVideoFrameFormat.PixelFormat.Format_P010
    ct = QtMultimedia.QVideoFrameFormat.ColorTransfer

    # 1) Feed HDR P010 frame via proxy QVideoSink -> activates SDR preview item and hides video_item
    hdr_frame = _make_neutral_hdr_frame(320, 180, pf, y_val_10bit=723, color_transfer=ct.ColorTransfer_ST2084)
    player._video_sink.setVideoFrame(hdr_frame)
    qapp.processEvents()

    assert player.canvas.is_sdr_preview_active() is True
    assert player.canvas.video_item.isVisible() is False
    assert player.canvas._sdr_frame_item.isVisible() is True
    assert player.canvas._scene.sceneRect() == QtCore.QRectF(0.0, 0.0, 320.0, 180.0)

    bgr = player.grab_current_frame_bgr()
    assert bgr is not None
    assert bgr.shape == (180, 320, 3)
    assert int(bgr[90, 160, 1]) >= 245

    # 2) Feed SDR frame -> deactivates SDR preview item and forwards to video_item.videoSink()
    sdr_frame = _make_neutral_hdr_frame(320, 180, pf, y_val_10bit=512, color_transfer=ct.ColorTransfer_BT709)
    player._video_sink.setVideoFrame(sdr_frame)
    qapp.processEvents()

    assert player.canvas.is_sdr_preview_active() is False
    assert player.canvas.video_item.isVisible() is True
    inner_sink = player.canvas.video_item.videoSink()
    assert inner_sink is not None
    assert inner_sink.videoFrame().isValid() is True

    # 3) Back to HDR then stop_playback() -> clears SDR preview cleanly
    player._video_sink.setVideoFrame(hdr_frame)
    qapp.processEvents()
    assert player.canvas.is_sdr_preview_active() is True

    player.stop_playback()
    qapp.processEvents()
    assert player.canvas.is_sdr_preview_active() is False
    assert player._last_hdr_frame is None

    # 4) End-to-end real HDR10 clip playback via FFmpeg if libx265 is available
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is not None:
        clip_path = tmp_path / "hdr10_sample.mp4"
        cmd = [
            str(ffmpeg_bin),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0xD0D0D0:s=160x90:d=0.5:r=24",
            "-vf",
            "format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc",
            "-c:v",
            "libx265",
            "-x265-params",
            "hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
            "-tag:v",
            "hvc1",
            str(clip_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if proc.returncode == 0 and clip_path.is_file():
            meta: VideoMeta = probe_video(clip_path, ffmpeg_bin)
            assert meta.is_hdr is True

            player.load_video(meta)
            loop = QtCore.QEventLoop()
            got_frame = False

            def _check_frame(frame: QtMultimedia.QVideoFrame) -> None:
                nonlocal got_frame
                if player.canvas.is_sdr_preview_active():
                    got_frame = True
                    loop.quit()
                elif (
                    sys.platform == "win32"
                    and frame.isValid()
                    and frame.surfaceFormat().colorTransfer()
                    == QtMultimedia.QVideoFrameFormat.ColorTransfer.ColorTransfer_BT709
                ):
                    # Qt Multimedia FFmpeg backend on Windows may tone-map HDR10 to BT.709 natively.
                    got_frame = True
                    loop.quit()

            player._video_sink.videoFrameChanged.connect(_check_frame)
            QtCore.QTimer.singleShot(3000, loop.quit)
            player.player.play()
            loop.exec()

            assert got_frame is True
            e2e_bgr = player.grab_current_frame_bgr()
            assert e2e_bgr is not None
            assert e2e_bgr.shape == (90, 160, 3)
            player.stop_playback()
            player.player.setSource(QtCore.QUrl())
    player.close()
