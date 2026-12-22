"""Unit and E2E tests for automatic primary subtitle ROI detection."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from subtitle_ocr.core import roi_detector
from subtitle_ocr.core.measurements import BoxVisualStats, DetBox
from subtitle_ocr.core.ffmpeg import find_ffmpeg
from subtitle_ocr.core.ocr_engine import OcrEngine
from subtitle_ocr.core.roi_detector import (
    DEFAULT_PASS1_SAMPLES,
    PASS2_TRIGGER_MIN_HITS,
    detect_main_subtitle_roi,
    estimate_main_roi_from_detections,
    plan_sample_timestamps,
)
from subtitle_ocr.models import VideoMeta

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_sample_video import generate_sample_video  # noqa: E402


def _stable_hash(tag: str) -> int:
    return int.from_bytes(hashlib.blake2b(tag.encode("utf-8"), digest_size=8).digest(), "big")


def _make_det_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    tag: str = "cue",
    edge_hash: int | None = None,
    angle_deg: float = 0.0,
    p05: float = 12.0,
    p50: float = 42.0,
    p95: float = 225.0,
    grad95: float = 420.0,
    outline_score: float = 0.80,
    fg_bgr: tuple[float, float, float] = (230.0, 230.0, 230.0),
) -> DetBox:
    px1, py1, px2, py2 = x1 * 960.0, y1 * 480.0, x2 * 960.0, y2 * 480.0
    pts = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float32)
    fg = np.array(fg_bgr, dtype=np.float32)
    samples = np.tile(np.clip(fg, 0, 255).astype(np.uint8), (32, 1))
    vis = BoxVisualStats(
        p95=p95,
        p05=p05,
        p50=p50,
        contrast=max(0.0, p95 - p05),
        grad95=grad95,
        light_fg_bgr=fg,
        dark_fg_bgr=np.array([15.0, 15.0, 15.0], dtype=np.float32),
        pixel_samples=samples,
        v_p95=p95,
        outline_score=outline_score,
        edge_hash=_stable_hash(tag) if edge_hash is None else edge_hash,
    )
    return DetBox(
        box=pts,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        cx=0.5 * (x1 + x2),
        cy=0.5 * (y1 + y2),
        bh=max(1e-4, y2 - y1),
        bw=max(1e-4, x2 - x1),
        angle_deg=angle_deg,
        visual=vis,
    )


def test_plan_sample_timestamps_across_durations() -> None:
    assert DEFAULT_PASS1_SAMPLES == 64
    assert PASS2_TRIGGER_MIN_HITS == 12

    p1_0, p2_0, iv_0 = plan_sample_timestamps(0.0)
    assert p1_0 == [] and p2_0 == [] and iv_0 == 2.0

    p1_tiny, p2_tiny, iv_tiny = plan_sample_timestamps(1.5)
    assert len(p1_tiny) == 3
    assert p2_tiny == []
    assert iv_tiny == 0.5
    assert all(0.0 < t < 1.5 for t in p1_tiny)

    p1_short, p2_short, iv_short = plan_sample_timestamps(10.0)
    assert iv_short == 0.5
    assert 15 <= len(p1_short) <= 22
    assert all(0.5 <= t <= 9.5 + 1e-6 for t in p1_short)
    assert len(p2_short) >= 10

    p1_25, p2_25, iv_25 = plan_sample_timestamps(25.0)
    assert iv_25 == 0.5
    assert 45 <= len(p1_25) <= 52
    assert len(p2_25) >= 40

    p1_med, p2_med, iv_med = plan_sample_timestamps(300.0)
    assert iv_med == 4.0
    assert 60 <= len(p1_med) <= 68
    assert p1_med[0] == 15.0 and p1_med[-1] <= 285.0
    assert len(p2_med) >= 60

    p1_45m, p2_45m, iv_45m = plan_sample_timestamps(2700.0)
    assert iv_45m == 34.0
    assert 60 <= len(p1_45m) <= 68
    assert len(p2_45m) >= 60

    p1_2h, p2_2h, iv_2h = plan_sample_timestamps(7200.0)
    assert iv_2h == 90.0
    assert 60 <= len(p1_2h) <= 68
    assert len(p2_2h) >= 60


@pytest.mark.parametrize("duration, margin", [(30, 1.5), (599, 29.95), (600, 60), (7200, 720)])
@pytest.mark.parametrize("samples", [DEFAULT_PASS1_SAMPLES, 24])
def test_sampling_margins_for_both_passes_and_full_search(duration, margin, samples) -> None:
    first, second, interval = plan_sample_timestamps(duration, target_samples=samples)
    assert first[0] == pytest.approx(margin)
    assert all(margin <= t <= duration - margin for t in first + second)
    assert max(first + second) >= duration - margin - interval


@pytest.mark.parametrize("duration, start, end", [(0, 0, None), (29, 0, None), (30, 1.5, 28.5), (90, 4.5, 85.5)])
def test_stream_sampling_margins(monkeypatch, duration, start, end) -> None:
    def stream(**kwargs):
        assert kwargs["start_sec"] == start
        assert kwargs["end_sec"] == end
        return iter(())

    monkeypatch.setattr(roi_detector, "stream_roi_frames", stream)
    roi_detector._sample_stream_frames(
        Path("test.mkv"), Path("ffmpeg"), duration,
        crop_rect=(0, 0, 64, 32), output_size=(64, 32), hdr_lut=None,
    )


def test_estimate_single_line_centered_and_safe_width() -> None:
    timestamps = [10.0 + i * 10.0 for i in range(16)]
    frames: list[list[DetBox]] = []
    for i in range(16):
        w = 0.25 + 0.03 * (i % 6)  # 0.25 .. 0.40
        frames.append(
            [_make_det_box(0.5 - 0.5 * w, 0.84, 0.5 + 0.5 * w, 0.91, tag=f"line-{i}")]
        )

    res = estimate_main_roi_from_detections(frames, timestamps, 180.0)
    assert res.detected is True
    assert res.rect is not None
    assert res.align_mode == "center"
    assert res.band_count == 1
    assert res.rect.w >= 0.85 - 1e-6
    assert abs((res.rect.x + 0.5 * res.rect.w) - 0.50) <= 0.01
    assert abs(res.rect.y - 0.84) < 1e-6
    assert abs((res.rect.y + res.rect.h) - 0.91) < 1e-6
    assert abs(res.rect.h - 0.07) < 1e-6


def test_estimate_extra_wide_centered_expands_safely() -> None:
    timestamps = [5.0 + i * 10.0 for i in range(12)]
    frames: list[list[DetBox]] = []
    for i in range(12):
        w = 0.40 if i % 2 else 0.88  # reaches x=0.06..0.94
        frames.append(
            [_make_det_box(0.5 - 0.5 * w, 0.85, 0.5 + 0.5 * w, 0.91, tag=f"wide-{i}")]
        )

    res = estimate_main_roi_from_detections(frames, timestamps, 140.0)
    assert res.detected is True
    assert res.rect is not None
    assert res.align_mode == "center"
    assert res.rect.w > 0.85
    assert res.rect.x <= 0.05 and (res.rect.x + res.rect.w) >= 0.95


def test_estimate_bilingual_two_line_rejects_left_opening_credits() -> None:
    timestamps = [10.0 + i * 18.0 for i in range(16)]
    frames: list[list[DetBox]] = []
    for i in range(16):
        fb: list[DetBox] = []
        if i in {1, 2, 3}:
            # Left opening credits positioned higher than main dialogue
            fb.append(_make_det_box(0.20, 0.77, 0.48, 0.84, tag=f"credit-{i}"))
        cn_w = 0.24 + 0.03 * (i % 5)
        en_w = 0.30 + 0.04 * (i % 5)
        fb.append(
            _make_det_box(
                0.5 - 0.5 * cn_w,
                0.87,
                0.5 + 0.5 * cn_w,
                0.93,
                tag=f"cn-{i}",
                fg_bgr=(240.0, 240.0, 240.0),
            )
        )
        fb.append(
            _make_det_box(
                0.5 - 0.5 * en_w,
                0.94,
                0.5 + 0.5 * en_w,
                0.985,
                tag=f"en-{i}",
                fg_bgr=(80.0, 215.0, 240.0),
            )
        )
        frames.append(fb)

    res = estimate_main_roi_from_detections(frames, timestamps, 300.0)
    assert res.detected is True
    assert res.rect is not None
    assert res.band_count == 2
    assert res.align_mode == "center"
    assert abs(res.rect.y - 0.87) < 1e-6
    assert abs((res.rect.y + res.rect.h) - 0.985) < 1e-6


def test_estimate_centered_dialogue_beats_left_opening_theme_lyrics() -> None:
    timestamps = [15.0 + i * 9.0 for i in range(30)]
    frames: list[list[DetBox]] = []
    for i, ts in enumerate(timestamps):
        if ts <= 85.0:
            # Localized left-aligned opening theme song lyrics
            w = 0.10 + 0.02 * (i % 4)
            frames.append([_make_det_box(0.10, 0.815, 0.10 + w, 0.895, tag=f"lyric-{i}")])
        elif ts >= 110.0:
            # Spread centered dialogue throughout remainder of episode
            w = 0.18 + 0.03 * (i % 6)
            frames.append(
                [
                    _make_det_box(
                        0.50 - 0.5 * w, 0.843, 0.50 + 0.5 * w, 0.910, tag=f"dlg-{i}"
                    )
                ]
            )
        else:
            frames.append([])

    res = estimate_main_roi_from_detections(frames, timestamps, 300.0)
    assert res.detected is True
    assert res.rect is not None
    assert res.align_mode == "center"
    cy = res.rect.y + 0.5 * res.rect.h
    assert 0.855 <= cy <= 0.895
    assert res.rect.w >= 0.85 - 1e-6


def test_estimate_left_and_right_aligned_subtitles() -> None:
    timestamps = [10.0 + i * 10.0 for i in range(14)]
    left_frames = [
        [_make_det_box(0.08, 0.84, 0.18 + 0.04 * (i % 5), 0.90, tag=f"left-{i}")]
        for i in range(14)
    ]
    res_left = estimate_main_roi_from_detections(left_frames, timestamps, 160.0)
    assert res_left.detected is True
    assert res_left.rect is not None
    assert res_left.align_mode == "left"
    assert res_left.rect.x <= 0.06
    assert res_left.rect.w >= 0.85 - 1e-6

    right_frames = [
        [_make_det_box(0.82 - 0.04 * (i % 5), 0.84, 0.92, 0.90, tag=f"right-{i}")]
        for i in range(14)
    ]
    res_right = estimate_main_roi_from_detections(right_frames, timestamps, 160.0)
    assert res_right.detected is True
    assert res_right.rect is not None
    assert res_right.align_mode == "right"
    assert (res_right.rect.x + res_right.rect.w) >= 0.94
    assert res_right.rect.w >= 0.85 - 1e-6


def test_estimate_free_and_offcenter_subtitles_meet_85pct_min_width() -> None:
    timestamps = [5.0 + i * 8.0 for i in range(10)]
    # Varying left/right positions across frames force "free" alignment fallback
    free_frames = [
        [_make_det_box(0.15 + 0.05 * i, 0.84, 0.35 + 0.05 * i, 0.90, tag=f"free-{i}")]
        for i in range(10)
    ]
    res_free = estimate_main_roi_from_detections(free_frames, timestamps, 100.0)
    assert res_free.detected is True
    assert res_free.rect is not None
    assert res_free.align_mode == "free"
    assert res_free.rect.w >= 0.85 - 1e-6

    # Shifted centered subtitle near right side still meets >= 85% total frame width
    offcenter_frames = [
        [_make_det_box(0.65 - 0.02 * (i % 3), 0.84, 0.85 + 0.02 * (i % 3), 0.90, tag=f"oc-{i}")]
        for i in range(10)
    ]
    res_oc = estimate_main_roi_from_detections(offcenter_frames, timestamps, 100.0)
    assert res_oc.detected is True
    assert res_oc.rect is not None
    assert res_oc.rect.w >= 0.85 - 1e-6


def test_estimate_alternating_one_and_two_line_wrapped_subtitles() -> None:
    timestamps = [10.0 + i * 10.0 for i in range(10)]
    frames: list[list[DetBox]] = []
    for i in range(10):
        if i < 6:
            # 1-line centered at cy=0.89
            w = 0.25 + 0.03 * (i % 4)
            frames.append(
                [_make_det_box(0.5 - 0.5 * w, 0.8625, 0.5 + 0.5 * w, 0.9175, tag=f"1l-{i}")]
            )
        else:
            # 2-line centered at cy=0.85 and cy=0.93
            w1 = 0.34 + 0.02 * (i % 3)
            w2 = 0.28 + 0.02 * (i % 3)
            frames.append(
                [
                    _make_det_box(0.5 - 0.5 * w1, 0.8225, 0.5 + 0.5 * w1, 0.8775, tag=f"2la-{i}"),
                    _make_det_box(0.5 - 0.5 * w2, 0.9025, 0.5 + 0.5 * w2, 0.9575, tag=f"2lb-{i}"),
                ]
            )

    res = estimate_main_roi_from_detections(frames, timestamps, 120.0)
    assert res.detected is True
    assert res.rect is not None
    assert res.band_count == 3
    assert abs(res.rect.y - 0.8225) < 1e-6
    assert abs((res.rect.y + res.rect.h) - 0.9575) < 1e-6


def test_estimate_transient_single_cue_second_line_vs_static_watermark() -> None:
    timestamps = [1.0 + i * 1.0 for i in range(16)]
    same_hash = _stable_hash("single-second-line")

    # 1) Transient 1-cluster second line spanning 2.0s inside prim_kept, absent outside
    frames_transient: list[list[DetBox]] = []
    for i in range(16):
        if i < 12:
            w = 0.22 + 0.03 * (i % 4)
            fb = [_make_det_box(0.5 - 0.5 * w, 0.80, 0.5 + 0.5 * w, 0.86, tag=f"p-{i}")]
            if i in {3, 4, 5}:
                fb.append(_make_det_box(0.36, 0.88, 0.64, 0.93, edge_hash=same_hash))
            frames_transient.append(fb)
        else:
            frames_transient.append([])

    res_ok = estimate_main_roi_from_detections(frames_transient, timestamps, 16.0)
    assert res_ok.detected is True and res_ok.rect is not None
    assert res_ok.band_count == 2
    assert (res_ok.rect.y + res_ok.rect.h) >= 0.93 - 1e-6

    # 2a) Static watermark also appearing outside prim_kept -> rejected
    frames_outside = [list(fb) for fb in frames_transient]
    frames_outside[13].append(_make_det_box(0.36, 0.88, 0.64, 0.93, edge_hash=same_hash))
    res_wm_out = estimate_main_roi_from_detections(frames_outside, timestamps, 16.0)
    assert res_wm_out.detected is True and res_wm_out.rect is not None
    assert res_wm_out.band_count == 1
    assert (res_wm_out.rect.y + res_wm_out.rect.h) < 0.89

    # 2b) Persistent 1-cluster band spanning > 6.0s inside prim_kept -> rejected
    frames_long: list[list[DetBox]] = []
    for i in range(16):
        if i < 12:
            w = 0.22 + 0.03 * (i % 4)
            fb = [_make_det_box(0.5 - 0.5 * w, 0.80, 0.5 + 0.5 * w, 0.86, tag=f"pl-{i}")]
            if 1 <= i <= 9:  # 8.0s > 6.0s
                fb.append(_make_det_box(0.36, 0.88, 0.64, 0.93, edge_hash=same_hash))
            frames_long.append(fb)
        else:
            frames_long.append([])
    res_wm_long = estimate_main_roi_from_detections(frames_long, timestamps, 16.0)
    assert res_wm_long.detected is True and res_wm_long.rect is not None
    assert res_wm_long.band_count == 1
    assert (res_wm_long.rect.y + res_wm_long.rect.h) < 0.89


def test_estimate_rejects_static_watermark_and_semitransparent_watermark() -> None:
    timestamps = [5.0 + i * 10.0 for i in range(12)]
    wm_hash = _stable_hash("static-logo")

    # Pure static watermark (identical edge_hash across all frames) -> rejected
    wm_only = [[_make_det_box(0.35, 0.85, 0.65, 0.91, edge_hash=wm_hash)] for _ in range(10)]
    res_wm = estimate_main_roi_from_detections(wm_only, timestamps[:10], 110.0)
    assert res_wm.detected is False

    # Varying edge_hash semi-transparent watermark (top candidate #1) vs real subtitles (#2)
    mixed_frames: list[list[DetBox]] = []
    for i in range(12):
        w_wm = 0.24 + 0.02 * (i % 3)
        fb = [
            _make_det_box(
                0.5 - 0.5 * w_wm, 0.88, 0.5 + 0.5 * w_wm, 0.94, tag=f"anim-wm-{i}"
            )
        ]
        if i < 6:
            w = 0.24 + 0.03 * (i % 4)
            fb.append(
                _make_det_box(0.5 - 0.5 * w, 0.80, 0.5 + 0.5 * w, 0.86, tag=f"real-sub-{i}")
            )
        mixed_frames.append(fb)

    verify_calls: list[float] = []

    def _verify_band(by_frame: dict[int, DetBox]) -> tuple[bool, list[str]]:
        avg_cy = float(np.mean([b.cy for b in by_frame.values()]))
        verify_calls.append(avg_cy)
        if avg_cy > 0.87:
            return False, ["频道LOGO", "频道LOGO"]
        return True, ["第一句台词", "第二句台词"]

    res_fallback = estimate_main_roi_from_detections(
        mixed_frames,
        timestamps,
        130.0,
        verify_band_fn=_verify_band,
    )
    assert len(verify_calls) >= 2
    assert verify_calls[0] > 0.87 and verify_calls[-1] < 0.86
    assert res_fallback.detected is True
    assert res_fallback.rect is not None
    assert res_fallback.band_count == 1
    assert (res_fallback.rect.y + res_fallback.rect.h) < 0.88
    assert res_fallback.sample_texts == ("第一句台词", "第二句台词")


def test_estimate_no_subtitles_returns_not_detected() -> None:
    timestamps = [1.0 + i * 2.0 for i in range(10)]
    assert estimate_main_roi_from_detections([], [], 20.0).detected is False
    assert estimate_main_roi_from_detections([[] for _ in range(10)], timestamps, 20.0).detected is False

    noisy_frames = [
        [
            _make_det_box(0.30, 0.80, 0.50, 0.86, tag=f"tilt-{i}", angle_deg=18.0),
            _make_det_box(0.40, 0.84, 0.60, 0.90, tag=f"dim-{i}", p05=90.0, p95=110.0, grad95=40.0),
        ]
        for i in range(10)
    ]
    assert estimate_main_roi_from_detections(noisy_frames, timestamps, 20.0).detected is False


@pytest.mark.parametrize("start", [0, 46, 92])
def test_local_text_cannot_establish_main_roi_even_with_dense_sampling(start: int) -> None:
    times = [float(i) for i in range(100)]
    frames = [
        [_make_det_box(.35, .70, .65, .75, tag=f"title-{i}")] if start <= i < start + 8 else []
        for i in range(100)
    ]
    result = estimate_main_roi_from_detections(frames, times, 100)
    assert not result.detected and result.rect is None


def test_two_title_sequences_do_not_outvote_sparse_dialogue() -> None:
    times = [float(i) for i in range(100)]
    frames = [
        [_make_det_box(.25, .86, .75, .91, tag=f"title-{i}")] if i < 8 or i >= 92 else []
        for i in range(100)
    ]
    assert not estimate_main_roi_from_detections(frames, times, 100).detected
    for i in (23, 42, 79):
        frames[i].append(_make_det_box(.15, .66, .17 + i / 300, .70, tag=f"cue-{i}"))
    result = estimate_main_roi_from_detections(frames, times, 100)
    assert result.detected and result.rect is not None
    assert result.matched_frames == 3 and result.rect.y == pytest.approx(.66)


@pytest.mark.parametrize("columns,rows", [(1, 6), (2, 2)])
def test_lists_cannot_seed_roi_but_separate_dialogue_on_same_frames_can(
    columns: int, rows: int
) -> None:
    times = [i * 10. for i in range(10)]
    frames = [
        [
            _make_det_box(.30 + .25 * col, .56 + .045 * row,
                          .45 + .25 * col, .60 + .045 * row, tag=f"{i}-{row}-{col}")
            for row in range(rows) for col in range(columns)
        ]
        for i in range(len(times))
    ]
    assert not estimate_main_roi_from_detections(frames, times, 100).detected
    for i, boxes in enumerate(frames):
        boxes.append(_make_det_box(.28, .86, .72, .92, tag=f"dialogue-{i}"))
    result = estimate_main_roi_from_detections(frames, times, 100)
    assert result.detected and result.rect is not None and result.band_count == 1
    assert result.rect.y == pytest.approx(.86)


def test_auto_roi_requires_readable_evidence_in_separate_periods(monkeypatch) -> None:
    # A few unrelated boxes line up with two dense sequences. Only the
    # middle frame can confirm or disprove recurrence within the OCR budget.
    times = [*range(1, 10), 50, *range(91, 100)]
    frames = [(t * 2., np.full((480, 960, 3), t, np.uint8)) for t in times]
    boxes = [[_make_det_box(.35, .80, .65, .88, tag=str(t))] for t in times]
    monkeypatch.setattr(roi_detector, "_sample_fast_frames", lambda *a, **kw: (frames, len(frames)))
    monkeypatch.setattr(roi_detector, "_sample_accurate_frames", lambda *a, **kw: frames)
    monkeypatch.setattr(roi_detector, "_detect_frames_to_full_boxes", lambda *a, **kw: boxes)

    class Engine:
        readable = False

        def recognize(self, crop, min_confidence):
            value = int(crop[0, 0, 0])
            if value == 50 and not self.readable:
                return "", 0.
            return f"cue {value}", .99

    engine = Engine()
    meta = VideoMeta(Path("test.mkv"), 960, 480, 25., 200.)
    result = detect_main_subtitle_roi(meta.path, Path("ffmpeg"), engine, meta=meta)
    assert not result.detected and result.rect is None
    engine.readable = True
    assert detect_main_subtitle_roi(meta.path, Path("ffmpeg"), engine, meta=meta).detected


def test_detect_main_subtitle_roi_e2e_sample_video_and_blank_video(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None, "ffmpeg must be installed locally"
    engine = OcrEngine(use_gpu=True)

    sample_mp4 = tmp_path / "sample_bilingual.mp4"
    generate_sample_video(sample_mp4, ffmpeg_bin=str(ff))
    res = detect_main_subtitle_roi(sample_mp4, ff, engine)
    assert res.detected is True
    assert res.rect is not None
    assert res.band_count == 2
    assert res.align_mode == "center"
    assert res.rect.w >= 0.85 - 1e-6
    assert res.rect.y <= 0.79
    assert (res.rect.y + res.rect.h) >= 0.925

    blank_mp4 = tmp_path / "blank_noise.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=25:d=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(blank_mp4),
        ],
        check=True,
    )
    blank_res = detect_main_subtitle_roi(blank_mp4, ff, engine)
    assert blank_res.detected is False
