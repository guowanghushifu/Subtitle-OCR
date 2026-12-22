"""Tests for FFmpeg discovery, video probing, ROI frame streaming, and cancellation."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from subtitle_ocr.core.ffmpeg import (
    _resolve_window_grid_step,
    apply_hdr_lut,
    build_hdr_to_sdr_lut,
    extract_fast_keyframe_crop,
    extract_single_frame,
    extract_window_frames,
    find_ffmpeg,
    probe_video,
    stream_roi_frames,
    stream_roi_frames_sharded,
)
from subtitle_ocr.models import RoiRole


def test_fast_seek_excludes_keyframes_outside_sample_window(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None
    video = tmp_path / "keyframes.mp4"
    subprocess.run(
        [
            str(ff), "-v", "error", "-f", "lavfi", "-i",
            "color=black:s=64x32:r=10:d=2[head];color=white:s=64x32:r=10:d=2[body];"
            "[head][body]concat=n=2:v=1:a=0",
            "-c:v", "libx264", "-g", "20", "-sc_threshold", "0", str(video),
        ],
        check=True,
    )
    # Seeking to 1 s lands on the black keyframe at 0 s. The next one is at 2 s.
    args = (video, 1.0, ff, (0, 0, 64, 32))
    frame = extract_fast_keyframe_crop(*args, sample_window=(1.0, 3.0))
    assert frame is not None and frame.mean() > 240
    assert extract_fast_keyframe_crop(*args, sample_window=(1.0, 1.9)) is None


def _make_dummy_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def test_find_ffmpeg_priority_custom_over_app_and_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    custom_ff = _make_dummy_executable(tmp_path / "custom" / bin_name)
    app_dir = tmp_path / "app_dir"
    _make_dummy_executable(app_dir / bin_name)

    monkeypatch.setattr(sys, "executable", str(app_dir / "python"))
    monkeypatch.chdir(tmp_path)

    assert find_ffmpeg(str(custom_ff)) == custom_ff.resolve()
    assert find_ffmpeg(None) == (app_dir / bin_name).resolve()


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


def test_hdr_lut_pq_hlg_monotonic_and_apply() -> None:
    assert build_hdr_to_sdr_lut("") is None
    assert build_hdr_to_sdr_lut("bt709") is None
    assert build_hdr_to_sdr_lut("unknown") is None

    pq_lut = build_hdr_to_sdr_lut("smpte2084")
    assert pq_lut is not None
    assert pq_lut.shape == (256,)
    assert pq_lut.dtype == np.uint8
    assert int(pq_lut[0]) == 0
    assert int(pq_lut[255]) == 255
    assert bool(np.all(np.diff(pq_lut.astype(np.int32)) >= 0))
    assert int(pq_lut[145]) >= 210
    assert np.array_equal(build_hdr_to_sdr_lut("SMPTE2084"), pq_lut)

    hlg_lut = build_hdr_to_sdr_lut("arib-std-b67")
    assert hlg_lut is not None
    assert hlg_lut.shape == (256,)
    assert hlg_lut.dtype == np.uint8
    assert int(hlg_lut[0]) == 0
    assert int(hlg_lut[255]) == 255
    assert bool(np.all(np.diff(hlg_lut.astype(np.int32)) >= 0))
    assert int(hlg_lut[145]) > 145
    assert int(hlg_lut[191]) >= 220

    img = np.full((8, 16, 3), 145, dtype=np.uint8)
    assert apply_hdr_lut(img, None) is img
    mapped = apply_hdr_lut(img, pq_lut)
    assert mapped.shape == img.shape
    assert mapped.dtype == np.uint8
    assert int(mapped[0, 0, 0]) >= 210

    big = np.full((20, 30, 3), 145, dtype=np.uint8)
    non_contig_mapped = apply_hdr_lut(big[4:12, 5:21], pq_lut)
    assert non_contig_mapped.shape == (8, 16, 3)
    assert int(non_contig_mapped[0, 0, 0]) >= 210

    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert apply_hdr_lut(empty, pq_lut).size == 0


def test_hdr_metadata_probing_and_lut_decoding(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None, "ffmpeg must be installed locally for ffmpeg tests"

    pq_mp4 = tmp_path / "pq_hdr.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#919191:s=320x180:r=25:d=1",
            "-vf",
            "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p10le",
            str(pq_mp4),
        ],
        check=True,
    )

    meta = probe_video(pq_mp4, ff)
    assert meta.is_hdr is True
    assert meta.color_transfer == "smpte2084"
    assert meta.color_primaries == "bt2020"
    assert meta.pix_fmt == "yuv420p10le"

    lut = build_hdr_to_sdr_lut(meta.color_transfer)
    assert lut is not None

    roi = {RoiRole.MAIN: (20, 20, 120, 60)}
    raw_frames = list(
        stream_roi_frames(
            video_path=pq_mp4,
            roi_pixel_rects=roi,
            sample_fps=2.0,
            ffmpeg_path=ff,
            hdr_lut=None,
        )
    )
    lut_frames = list(
        stream_roi_frames(
            video_path=pq_mp4,
            roi_pixel_rects=roi,
            sample_fps=2.0,
            ffmpeg_path=ff,
            hdr_lut=lut,
        )
    )
    assert len(raw_frames) == len(lut_frames) >= 2
    assert float(raw_frames[0][1][RoiRole.MAIN].mean()) < 160.0
    assert float(lut_frames[0][1][RoiRole.MAIN].mean()) >= 210.0

    one_raw = extract_single_frame(pq_mp4, 0.2, ff, crop_rect=(20, 20, 120, 60))
    one_lut = extract_single_frame(pq_mp4, 0.2, ff, crop_rect=(20, 20, 120, 60), hdr_lut=lut)
    assert one_raw is not None and one_lut is not None
    assert float(one_raw.mean()) < 160.0
    assert float(one_lut.mean()) >= 210.0

    win_lut = extract_window_frames(
        video_path=pq_mp4,
        meta=meta,
        crop_rect=(20, 20, 120, 60),
        start_sec=0.1,
        end_sec=0.5,
        ffmpeg_path=ff,
        hdr_lut=lut,
    )
    assert len(win_lut) >= 5
    assert float(win_lut[0][1].mean()) >= 210.0

    sdr_mp4 = tmp_path / "sdr.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#919191:s=320x180:r=25:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sdr_mp4),
        ],
        check=True,
    )
    sdr_meta = probe_video(sdr_mp4, ff)
    assert sdr_meta.is_hdr is False
    assert build_hdr_to_sdr_lut(sdr_meta.color_transfer) is None


def test_stream_roi_frames_sharded_ordered_unordered_and_cancel(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None, "ffmpeg must be installed locally for ffmpeg tests"

    sample_mp4 = tmp_path / "sharded_test.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=25:d=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    roi = {RoiRole.MAIN: (20, 80, 200, 60)}
    baseline = list(
        stream_roi_frames(
            video_path=sample_mp4,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=ff,
            start_sec=0.0,
            end_sec=6.0,
        )
    )
    assert len(baseline) == 30

    sharded_ordered = list(
        stream_roi_frames_sharded(
            video_path=sample_mp4,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=ff,
            start_sec=0.0,
            end_sec=6.0,
            duration_sec=6.0,
            max_shards=4,
            ordered=True,
            min_shard_span_sec=1.5,
        )
    )
    assert len(sharded_ordered) == 30
    assert [idx for idx, _, _ in sharded_ordered] == list(range(30))
    for (idx, ts, frame_map), (base_ts, base_map) in zip(sharded_ordered, baseline, strict=True):
        assert ts == base_ts
        assert ts == pytest.approx(base_ts, abs=1e-6)
        assert ts == pytest.approx((idx + 0.5) * 0.2, abs=1e-6)
        assert frame_map[RoiRole.MAIN].shape == base_map[RoiRole.MAIN].shape == (60, 200, 3)

    sharded_unordered = list(
        stream_roi_frames_sharded(
            video_path=sample_mp4,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=ff,
            start_sec=0.0,
            end_sec=6.0,
            duration_sec=6.0,
            max_shards=4,
            ordered=False,
            min_shard_span_sec=1.5,
        )
    )
    assert len(sharded_unordered) == 30
    unordered_sorted = sorted(sharded_unordered, key=lambda item: item[0])
    assert [idx for idx, _, _ in unordered_sorted] == list(range(30))
    for idx, ts, frame_map in unordered_sorted:
        assert ts == pytest.approx((idx + 0.5) * 0.2, abs=1e-6)
        assert frame_map[RoiRole.MAIN].shape == (60, 200, 3)

    # Non-zero start/end range alignment
    sub_sharded = list(
        stream_roi_frames_sharded(
            video_path=sample_mp4,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=ff,
            start_sec=0.4,
            end_sec=5.6,
            duration_sec=6.0,
            max_shards=4,
            ordered=True,
            min_shard_span_sec=1.5,
        )
    )
    assert len(sub_sharded) == 26
    assert [idx for idx, _, _ in sub_sharded] == list(range(26))
    for idx, ts, _ in sub_sharded:
        assert ts == pytest.approx(0.4 + (idx + 0.5) * 0.2, abs=1e-6)

    # Single-stream fallback path (max_shards=1)
    single_fallback = list(
        stream_roi_frames_sharded(
            video_path=sample_mp4,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=ff,
            start_sec=0.0,
            end_sec=6.0,
            duration_sec=6.0,
            max_shards=1,
            ordered=True,
            min_shard_span_sec=1.5,
        )
    )
    assert [idx for idx, _, _ in single_fallback] == list(range(30))

    # Cancellation for both ordered=True and ordered=False
    for ordered_flag in (True, False):
        cancel = threading.Event()
        collected: list[int] = []
        for idx, _ts, _frame_map in stream_roi_frames_sharded(
            video_path=sample_mp4,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=ff,
            start_sec=0.0,
            end_sec=6.0,
            duration_sec=6.0,
            cancel_event=cancel,
            max_shards=4,
            ordered=ordered_flag,
            min_shard_span_sec=1.5,
        ):
            collected.append(idx)
            if len(collected) == 5:
                cancel.set()
        assert len(collected) == 5

    # Error propagation on missing video path
    with pytest.raises(RuntimeError):
        list(
            stream_roi_frames_sharded(
                video_path=tmp_path / "does_not_exist.mp4",
                roi_pixel_rects=roi,
                sample_fps=5.0,
                ffmpeg_path=ff,
                start_sec=0.0,
                end_sec=6.0,
                duration_sec=6.0,
                max_shards=4,
                ordered=True,
                min_shard_span_sec=1.5,
            )
        )

    # Dual-ROI + duration_sec (end_sec=None) + hdr_lut sharded check
    lut = build_hdr_to_sdr_lut("smpte2084")
    dual_roi = {
        RoiRole.MAIN: (20, 80, 200, 60),
        RoiRole.TOP_NOTE: (10, 10, 120, 40),
    }
    dual_sharded = list(
        stream_roi_frames_sharded(
            video_path=sample_mp4,
            roi_pixel_rects=dual_roi,
            sample_fps=5.0,
            ffmpeg_path=ff,
            duration_sec=6.0,
            hdr_lut=lut,
            max_shards=4,
            ordered=True,
            min_shard_span_sec=1.5,
        )
    )
    assert len(dual_sharded) == 30
    assert dual_sharded[0][2][RoiRole.MAIN].shape == (60, 200, 3)
    assert dual_sharded[0][2][RoiRole.TOP_NOTE].shape == (40, 120, 3)


def test_stream_roi_frames_sharded_zero_hol_blocking_and_platform_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    import subtitle_ocr.core.ffmpeg as ff_mod

    dummy_video = tmp_path / "dummy.mp4"
    dummy_ff = tmp_path / "ffmpeg"
    roi = {RoiRole.MAIN: (0, 0, 16, 16)}

    def _fake_stream(
        video_path: Path,
        roi_pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
        sample_fps: float,
        ffmpeg_path: Path,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        cancel_event: threading.Event | None = None,
        use_hwaccel: bool = True,
        hdr_lut: np.ndarray | None = None,
    ):
        if start_sec < 0.5:
            time.sleep(0.15)
        span = (end_sec or 4.0) - start_sec
        count = int(round(span * sample_fps))
        for j in range(count):
            if cancel_event is not None and cancel_event.is_set():
                break
            ts = start_sec + (j + 0.5) / sample_fps
            arr = np.full((16, 16, 3), int(round(start_sec * 10 + j)), dtype=np.uint8)
            yield ts, {RoiRole.MAIN: arr}

    monkeypatch.setattr(ff_mod, "stream_roi_frames", _fake_stream)
    monkeypatch.setattr(sys, "platform", "darwin")

    # ordered=False emits fast shard 1 before slow shard 0 finishes (zero HOL blocking)
    unordered_items = list(
        stream_roi_frames_sharded(
            video_path=dummy_video,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=dummy_ff,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            max_shards=2,
            ordered=False,
            min_shard_span_sec=1.5,
        )
    )
    unordered_indices = [idx for idx, _, _ in unordered_items]
    assert len(unordered_indices) == 20
    assert sorted(unordered_indices) == list(range(20))
    assert unordered_indices[0] >= 10  # shard 1 arrived before delayed shard 0

    # ordered=True reorders strictly despite shard 0 delay
    ordered_items = list(
        stream_roi_frames_sharded(
            video_path=dummy_video,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=dummy_ff,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            max_shards=2,
            ordered=True,
            min_shard_span_sec=1.5,
        )
    )
    assert [idx for idx, _, _ in ordered_items] == list(range(20))

    # Windows also supports sharded concurrent decoding
    monkeypatch.setattr(sys, "platform", "win32")
    win_items = list(
        stream_roi_frames_sharded(
            video_path=dummy_video,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=dummy_ff,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            max_shards=2,
            ordered=False,
            min_shard_span_sec=1.5,
        )
    )
    assert sorted(idx for idx, _, _ in win_items) == list(range(20))
    assert win_items[0][0] >= 10

    # Non-macOS/Windows platform falls back cleanly to single-stream
    monkeypatch.setattr(sys, "platform", "linux")
    fallback_items = list(
        stream_roi_frames_sharded(
            video_path=dummy_video,
            roi_pixel_rects=roi,
            sample_fps=5.0,
            ffmpeg_path=dummy_ff,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            max_shards=4,
            ordered=False,
            min_shard_span_sec=1.5,
        )
    )
    assert [idx for idx, _, _ in fallback_items] == list(range(20))


def test_shard_queue_maxsize_respects_4k_byte_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import queue as queue_mod
    import subtitle_ocr.core.ffmpeg as ff_mod

    # 4K MAIN ROI ~3 MB (3072 x 323 x 3 = 2,976,768 bytes)
    large_roi = {RoiRole.MAIN: (384, 1750, 3072, 323)}
    frame_bytes = 3072 * 323 * 3
    budget = 192 * 1024 * 1024

    ordered_max = ff_mod._compute_shard_queue_maxsize(large_roi, n_shards=4, ordered=True)
    unordered_max = ff_mod._compute_shard_queue_maxsize(large_roi, n_shards=4, ordered=False)
    assert ordered_max == max(4, min(64, budget // (frame_bytes * 4)))
    assert ordered_max == 16
    assert ordered_max * 4 * frame_bytes <= budget
    assert unordered_max == 64

    # Huge ROI (~12 MB) clamps both modes safely below budget
    huge_roi = {RoiRole.MAIN: (0, 0, 3840, 1080)}
    huge_ordered = ff_mod._compute_shard_queue_maxsize(huge_roi, n_shards=4, ordered=True)
    huge_unordered = ff_mod._compute_shard_queue_maxsize(huge_roi, n_shards=4, ordered=False)
    assert huge_ordered == 4
    assert huge_unordered == 16

    # Verify stream_roi_frames_sharded passes the computed maxsize into queue.Queue
    observed_maxsizes: list[int] = []
    real_queue = queue_mod.Queue

    def _spy_queue(maxsize: int = 0) -> queue_mod.Queue[object]:
        observed_maxsizes.append(maxsize)
        return real_queue(maxsize=maxsize)

    monkeypatch.setattr(ff_mod.queue, "Queue", _spy_queue)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        ff_mod,
        "stream_roi_frames",
        lambda **_kwargs: iter([]),
    )

    list(
        stream_roi_frames_sharded(
            video_path=tmp_path / "dummy.mp4",
            roi_pixel_rects=large_roi,
            sample_fps=5.0,
            ffmpeg_path=tmp_path / "ffmpeg",
            start_sec=0.0,
            end_sec=240.0,
            duration_sec=240.0,
            max_shards=4,
            ordered=True,
            min_shard_span_sec=60.0,
            max_buffer_bytes=budget,
        )
    )
    assert observed_maxsizes == [16, 16, 16, 16]

    observed_maxsizes.clear()
    list(
        stream_roi_frames_sharded(
            video_path=tmp_path / "dummy.mp4",
            roi_pixel_rects=huge_roi,
            sample_fps=5.0,
            ffmpeg_path=tmp_path / "ffmpeg",
            start_sec=0.0,
            end_sec=240.0,
            duration_sec=240.0,
            max_shards=4,
            ordered=False,
            min_shard_span_sec=60.0,
            max_buffer_bytes=budget,
        )
    )
    assert observed_maxsizes == [16]


@pytest.mark.parametrize("rate,origin", [("25", 0.0), ("24000/1001", 0.373)])
def test_extract_window_frames_keep_ranges(tmp_path: Path, rate: str, origin: float) -> None:
    ff = find_ffmpeg()
    assert ff is not None, "ffmpeg must be installed locally for ffmpeg tests"

    sample_mp4 = tmp_path / "keep_ranges_test.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=320x180:r={rate}:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    meta = probe_video(sample_mp4, ff)
    crop = (20, 20, 120, 60)
    full_frames = extract_window_frames(
        video_path=sample_mp4,
        meta=meta,
        crop_rect=crop,
        start_sec=origin,
        end_sec=2.0,
        ffmpeg_path=ff,
    )
    assert len(full_frames) >= (40 if origin == 0 else 35)

    assert (
        extract_window_frames(
            video_path=sample_mp4,
            meta=meta,
            crop_rect=crop,
            start_sec=origin,
            end_sec=2.0,
            ffmpeg_path=ff,
            keep_ranges=[],
        )
        == []
    )

    # Unsorted + overlapping ranges -> merged to [(0.60, 1.02), (1.30, 1.46)]
    ranges = [(0.80, 1.02), (0.60, 0.88), (1.30, 1.46)]
    kept_frames = extract_window_frames(
        video_path=sample_mp4,
        meta=meta,
        crop_rect=crop,
        start_sec=origin,
        end_sec=2.0,
        ffmpeg_path=ff,
        keep_ranges=ranges,
    )
    expected = [
        (ts, frame)
        for ts, frame in full_frames
        if (0.60 <= ts <= 1.02) or (1.30 <= ts <= 1.46)
    ]
    assert len(kept_frames) == len(expected) > 0
    for (got_ts, got_arr), (exp_ts, exp_arr) in zip(kept_frames, expected, strict=True):
        assert got_ts == pytest.approx(exp_ts, abs=1e-9)
        assert np.array_equal(got_arr, exp_arr)


def test_resolve_window_grid_step_standard_framerates() -> None:
    assert _resolve_window_grid_step(24000 / 1001, 24000 / 1001) == 1
    assert _resolve_window_grid_step(24.0, 24.0) == 1
    assert _resolve_window_grid_step(25.0, 25.0) == 1
    assert _resolve_window_grid_step(30000 / 1001, 25.0) == 5
    assert _resolve_window_grid_step(30.0, 25.0) == 5
    assert _resolve_window_grid_step(50.0, 25.0) == 1
    assert _resolve_window_grid_step(60000 / 1001, 25.0) == 5
    assert _resolve_window_grid_step(60.0, 25.0) == 5
    assert _resolve_window_grid_step(10.0, 15.0) == 3
    # Beat cadence larger than 0.25s falls back to 1
    assert _resolve_window_grid_step(29.0, 25.0) == 1


def test_extract_window_frames_chunk_start_invariance_all_framerates(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None, "ffmpeg must be installed locally for ffmpeg tests"

    w, h = 32, 32
    crop = (0, 0, w, h)
    specs = [
        ("23.976", "24000/1001", 24000 / 1001),
        ("24", "24", 24.0),
        ("25", "25", 25.0),
        ("30", "30", 30.0),
        ("60", "60", 60.0),
    ]
    for label, rate_str, fps_val in specs:
        n_src = int(round(4.0 * fps_val))
        vid = tmp_path / f"invariance_{label}.mp4"
        proc = subprocess.Popen(
            [
                str(ff),
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                rate_str,
                "-i",
                "-",
                "-c:v",
                "libx264rgb",
                "-crf",
                "0",
                "-g",
                "24",
                str(vid),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        for idx in range(n_src):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[:, :, 0] = idx % 256
            frame[:, :, 1] = (idx // 256) % 256
            frame[:, :, 2] = 128
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0

        meta = probe_video(vid, ff)
        frames_a = extract_window_frames(
            video_path=vid,
            meta=meta,
            crop_rect=crop,
            start_sec=0.0,
            end_sec=3.6,
            ffmpeg_path=ff,
        )
        frames_b = extract_window_frames(
            video_path=vid,
            meta=meta,
            crop_rect=crop,
            start_sec=1.23,
            end_sec=3.6,
            ffmpeg_path=ff,
        )
        ov_a = [(ts, arr) for ts, arr in frames_a if 1.5 <= ts <= 3.2]
        ov_b = [(ts, arr) for ts, arr in frames_b if 1.5 <= ts <= 3.2]
        assert len(ov_a) == len(ov_b) >= 35, f"Unexpected overlap count at {label}fps"
        assert [ts for ts, _ in ov_a] == [ts for ts, _ in ov_b], f"Timestamp drift at {label}fps"
        for (_, arr_a), (_, arr_b) in zip(ov_a, ov_b, strict=True):
            assert np.array_equal(arr_a, arr_b), f"Frame content mismatch at {label}fps"


@pytest.mark.parametrize("mode", ["partial", "nonzero"])
def test_decode_cannot_publish_a_successful_prefix(mode):
    from subtitle_ocr.core.ffmpeg import _decoded_frames

    program = (
        "import sys; sys.stdout.buffer.write(b'123456'); sys.stdout.flush(); "
        "sys.stderr.write('x' * 200000 + 'damaged'); "
        + ("sys.exit(7)" if mode == "nonzero" else "sys.stdout.buffer.write(b'12')")
    )
    stream = _decoded_frames([sys.executable, "-c", program], 6, 4096, None)
    assert next(stream) == b"123456"
    with pytest.raises(RuntimeError, match="damaged" if mode == "nonzero" else "最后一帧"):
        next(stream)


def test_cpu_ocr_preserves_videotoolbox_and_reports_fallback(tmp_path, monkeypatch):
    from subtitle_ocr.core import adaptive, ffmpeg
    from subtitle_ocr.models import OcrSettings, VideoMeta

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(adaptive.exposures, "index_video", lambda *a, **kw: None)
    meta = VideoMeta(tmp_path / "video.mp4", 320, 240, 25, 2)
    commands = []
    requests = []
    hw_args = ffmpeg._hwaccel_args

    def audit(enabled, **kwargs):
        requests.append(enabled)
        return hw_args(enabled, **kwargs)

    def decode(cmd, frame_bytes, *_):
        commands.append(cmd)
        if "videotoolbox" in cmd:
            raise RuntimeError("hardware decoder unavailable")
        yield bytes(frame_bytes)

    def scan(*args, frames, **kwargs):
        assert list(frames(None))
        return None

    monkeypatch.setattr(ffmpeg, "_hwaccel_args", audit)
    monkeypatch.setattr(ffmpeg, "_decoded_frames", decode)
    monkeypatch.setattr(adaptive.scan, "detect_samples", scan)
    adaptive.scan_video(
        None, tmp_path / "ffmpeg", meta.path, meta, {RoiRole.MAIN: (0, 0, 32, 16)},
        OcrSettings(use_gpu=False, sample_fps=10), 0, 2, None, None, None, adaptive.ScanStats(),
    )
    assert requests == [True, False]
    assert "videotoolbox" in commands[0] and "-hwaccel" not in commands[1]


def test_window_retries_from_scratch_then_propagates_failure(tmp_path, monkeypatch):
    from subtitle_ocr.core import ffmpeg
    from subtitle_ocr.models import VideoMeta

    calls = []

    def fail(**kwargs):
        calls.append(kwargs["use_hwaccel"])
        raise RuntimeError("bad frame")

    monkeypatch.setattr(ffmpeg.sys, "platform", "darwin")
    monkeypatch.setattr(ffmpeg, "_extract_window_frames_once", fail)
    path = tmp_path / "sample.mp4"
    meta = VideoMeta(path, 320, 240, 25, 15)
    with pytest.raises(RuntimeError, match="bad frame"):
        extract_window_frames(path, meta, (0, 0, 100, 100), 0, 1, tmp_path / "ffmpeg")
    assert calls == [True, False]
