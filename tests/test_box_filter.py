"""Tests for adaptive video-level SubtitleProfile filtering of background scene text."""

from __future__ import annotations

import numpy as np

from subtitle_ocr.core.box_filter import (
    BoxFeature,
    BoxVisualStats,
    SubtitleProfile,
    VerticalBand,
    extract_box_visual_stats,
    fit_subtitle_profile,
    profile_matched_min_confidence,
)
from subtitle_ocr.models import RoiRole


def _make_feat(
    text: str,
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    conf: float = 0.99,
    angle_deg: float = 0.0,
    p95: float = 148.0,
    p05: float = 6.0,
    p50: float = 40.0,
    grad95: float = 430.0,
    fg_bgr: tuple[float, float, float] = (140.0, 141.0, 140.0),
    sample_bgr: tuple[float, float, float] | None = None,
    match_ratio: float = 0.25,
    roi_w: int = 1000,
    roi_h: int = 200,
) -> BoxFeature:
    px1, px2 = x1 * roi_w, x2 * roi_w
    py1, py2 = y1 * roi_h, y2 * roi_h
    pts = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float32)

    fg_arr = np.array(fg_bgr, dtype=np.float32)
    other_arr = np.array(sample_bgr if sample_bgr is not None else (20.0, 20.0, 20.0), dtype=np.float32)
    n_tot = 64
    n_match = max(0, min(n_tot, int(round(n_tot * match_ratio))))
    samples = np.empty((n_tot, 3), dtype=np.uint8)
    if n_match > 0:
        samples[:n_match] = np.clip(fg_arr, 0, 255).astype(np.uint8)
    if n_match < n_tot:
        samples[n_match:] = np.clip(other_arr, 0, 255).astype(np.uint8)

    vis = BoxVisualStats(
        p95=p95,
        p05=p05,
        p50=p50,
        contrast=max(0.0, p95 - p05),
        grad95=grad95,
        light_fg_bgr=fg_arr,
        dark_fg_bgr=np.array([15.0, 15.0, 15.0], dtype=np.float32),
        pixel_samples=samples,
    )
    return BoxFeature(
        box=pts,
        text=text,
        confidence=conf,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        cx=0.5 * (x1 + x2),
        cy=0.5 * (y1 + y2),
        bh=y2 - y1,
        bw=x2 - x1,
        angle_deg=angle_deg,
        visual=vis,
    )


def test_single_line_profile_filters_high_conf_background_keeps_real_subtitles() -> None:
    frames: list[list[BoxFeature]] = []
    for i in range(14):
        w = 0.16 + 0.02 * (i % 6)
        x1 = 0.47 - 0.5 * w
        x2 = 0.47 + 0.5 * w
        frames.append(
            [_make_feat(f"第{i}句台词", x1, x2, 0.12, 0.90)]
        )

    # Inject realistic high-confidence background scene text
    off_center_sign = _make_feat("发证机关：海南省旅游", 0.72, 0.96, 0.60, 0.95, conf=1.0)
    location_card = _make_feat("中国台湾", 0.38, 0.56, 0.04, 0.62, conf=1.0)
    tilted_prop = _make_feat("Canera 03", 0.40, 0.54, 0.12, 0.90, conf=0.95, angle_deg=24.0)
    blurry_sign = _make_feat(
        "北市", 0.22, 0.30, 0.12, 0.92, conf=0.995, p95=68.0, p05=43.0, grad95=109.0, match_ratio=0.0
    )
    offcolor_sign = _make_feat(
        "OLICE",
        0.41,
        0.49,
        0.04,
        0.74,
        conf=0.998,
        p95=99.0,
        p05=32.0,
        grad95=200.0,
        fg_bgr=(40.0, 50.0, 120.0),
        sample_bgr=(40.0, 50.0, 120.0),
        match_ratio=0.0,
    )

    frames[2].append(off_center_sign)
    frames[3].append(blurry_sign)
    frames[4].append(tilted_prop)
    frames[5].append(offcolor_sign)
    frames.append([location_card])  # Standalone title card (not co-occurring with primary)

    profile = fit_subtitle_profile(RoiRole.MAIN, frames)
    assert profile is not None
    assert profile.align_mode == "center"
    assert len(profile.bands) == 1

    # Distractors filtered cleanly
    assert profile.filter_frame_boxes(frames[2], 0.60)[0] == "第2句台词"
    assert profile.filter_frame_boxes(frames[3], 0.60)[0] == "第3句台词"
    assert profile.filter_frame_boxes(frames[4], 0.60)[0] == "第4句台词"
    assert profile.filter_frame_boxes(frames[5], 0.60)[0] == "第5句台词"
    assert profile.filter_frame_boxes([location_card], 0.60) == ("", 0.0)

    # One-char cue, bright-backdrop cue ('对了' m45=0.094), and crisp yellow cue kept
    single_char = [_make_feat("沈", 0.45, 0.49, 0.10, 0.92, p95=160.0, grad95=540.0)]
    bright_backdrop = [_make_feat("对了", 0.43, 0.51, 0.06, 0.96, p95=135.0, p05=25.0, match_ratio=0.094)]
    yellow_speaker = [
        _make_feat(
            "旁白",
            0.43,
            0.51,
            0.12,
            0.90,
            p95=150.0,
            p05=10.0,
            grad95=450.0,
            fg_bgr=(80.0, 210.0, 230.0),
            sample_bgr=(80.0, 210.0, 230.0),
            match_ratio=0.0,
        )
    ]
    assert profile.filter_frame_boxes(single_char, 0.60)[0] == "沈"
    assert profile.filter_frame_boxes(bright_backdrop, 0.60)[0] == "对了"
    assert profile.filter_frame_boxes(yellow_speaker, 0.60)[0] == "旁白"

    # Two centered CJK boxes split by a wide space remain intact after line-level alignment check
    split_spaced = [
        _make_feat("你好", 0.28, 0.44, 0.12, 0.90),
        _make_feat("世界", 0.50, 0.66, 0.12, 0.90),
    ]
    assert profile.filter_frame_boxes(split_spaced, 0.60)[0] == "你好 世界"


def test_bilingual_cooccurring_band_and_left_align_and_sparse_fallback() -> None:
    # Bilingual two-line centered subtitles + one stray blurry sign
    bilingual_frames: list[list[BoxFeature]] = []
    for i in range(8):
        bilingual_frames.append(
            [
                _make_feat(f"中文第{i}句", 0.30, 0.70, 0.12, 0.46),
                _make_feat(f"English line {i}", 0.25, 0.75, 0.52, 0.84),
            ]
        )
    stray = _make_feat(
        "EXIT", 0.05, 0.18, 0.60, 0.92, p95=70.0, p05=35.0, grad95=90.0, match_ratio=0.0
    )
    bilingual_frames[3].append(stray)

    bi_prof = fit_subtitle_profile(RoiRole.MAIN, bilingual_frames)
    assert bi_prof is not None
    assert len(bi_prof.bands) == 2
    txt, _ = bi_prof.filter_frame_boxes(bilingual_frames[3], 0.60)
    assert txt == "中文第3句\nEnglish line 3"

    # Left-aligned subtitles should preserve short left-anchored lines while dropping right watermark
    left_frames: list[list[BoxFeature]] = []
    for i in range(12):
        w = 0.12 + 0.06 * (i % 5)
        left_frames.append([_make_feat(f"左对齐{i}", 0.10, 0.10 + w, 0.15, 0.88)])
    watermark = _make_feat("角落水印", 0.78, 0.94, 0.15, 0.88, conf=0.98)
    left_frames[1].append(watermark)
    left_prof = fit_subtitle_profile(RoiRole.MAIN, left_frames)
    assert left_prof is not None
    assert left_prof.align_mode == "left"
    assert left_prof.filter_frame_boxes(left_frames[1], 0.60)[0] == "左对齐1"

    # Too few samples -> returns None cleanly without overfitting
    assert fit_subtitle_profile(RoiRole.TOP_NOTE, left_frames[:3]) is None


def test_2d_sampling_avoids_row_stride_aliasing_and_preserves_hdr_crisp_cues() -> None:
    # ch=96 divides _MAX_PIXEL_SAMPLES=192: old 1D sampling only sampled columns 0 and 768
    img = np.zeros((96, 1536, 3), dtype=np.uint8)
    img[18:78, 100:650] = (130, 130, 130)
    img[18:78, 850:1450] = (130, 130, 130)

    vis = extract_box_visual_stats(img, 0.0, 0.0, 1536.0, 96.0)
    med_fg = np.array([128.5, 130.0, 129.5], dtype=np.float32)
    diff = vis.pixel_samples.astype(np.float32) - med_fg[None, :]
    m45 = float(np.mean(np.linalg.norm(diff, axis=-1) <= 45.0))
    assert m45 >= 0.15

    profile = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.50, bh=0.35, count=20)],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=153.0,
        med_p05=0.0,
        med_con=138.0,
        med_grad95=445.0,
        med_fg_bgr=med_fg,
    )
    hdr_dark_scene_cue = _make_feat(
        "暗场台词",
        0.35,
        0.65,
        0.32,
        0.68,
        p95=125.0,
        p05=0.0,
        grad95=450.0,
        match_ratio=0.0,
    )
    blurry_offcolor_sign = _make_feat(
        "背景标志",
        0.35,
        0.65,
        0.32,
        0.68,
        p95=99.0,
        p05=32.0,
        grad95=200.0,
        match_ratio=0.0,
    )
    assert profile.matches_box(hdr_dark_scene_cue) is True
    assert profile.matches_box(blurry_offcolor_sign) is False


def test_profile_matched_confidence_margin_recovers_short_subtitle_rejects_noise() -> None:
    assert profile_matched_min_confidence(0.60) == 0.60
    assert profile_matched_min_confidence(0.80) == 0.80
    assert profile_matched_min_confidence(0.95) == 0.87
    assert profile_matched_min_confidence(1.00) == 1.00

    frames: list[list[BoxFeature]] = []
    for i in range(10):
        frames.append(
            [
                _make_feat(f"中文字幕{i}", 0.40, 0.60, 0.20, 0.55, p95=254.0, p05=14.0, grad95=700.0),
                _make_feat(f"English line {i}", 0.25, 0.75, 0.60, 0.90, p95=252.0, p05=14.0, grad95=750.0),
            ]
        )
    prof = fit_subtitle_profile(RoiRole.MAIN, frames)
    assert prof is not None

    # Profile-matched short Chinese cue at 0.91 recovered alongside English line at min_confidence=0.95
    bilingual = [
        _make_feat("千万别吐", 0.42, 0.58, 0.20, 0.55, conf=0.91, p95=254.0, p05=14.0, grad95=700.0),
        _make_feat(
            "Whatever you do, don't throw up.",
            0.22,
            0.78,
            0.60,
            0.90,
            conf=0.998,
            p95=252.0,
            p05=14.0,
            grad95=750.0,
        ),
    ]
    txt, conf = prof.filter_frame_boxes(bilingual, min_confidence=0.95)
    assert txt == "千万别吐\nWhatever you do, don't throw up."
    assert conf > 0.95

    # Profile-matched cue below margin floor (0.82 < 0.87) is still dropped
    too_low = [
        _make_feat("低分字", 0.42, 0.58, 0.20, 0.55, conf=0.82, p95=254.0, p05=14.0, grad95=700.0),
    ]
    assert prof.filter_frame_boxes(too_low, min_confidence=0.95) == ("", 0.0)

    # Background noise at 0.92 still rejected by profile rules
    noise = [
        _make_feat("角落标志", 0.78, 0.96, 0.20, 0.55, conf=0.92, p95=254.0, p05=14.0, grad95=700.0),
        _make_feat("模糊背景", 0.42, 0.58, 0.20, 0.55, conf=0.92, p95=68.0, p05=43.0, grad95=109.0, match_ratio=0.0),
        _make_feat(
            "偏色标牌",
            0.42,
            0.58,
            0.20,
            0.55,
            conf=0.92,
            p95=99.0,
            p05=32.0,
            grad95=200.0,
            fg_bgr=(40.0, 50.0, 120.0),
            sample_bgr=(40.0, 50.0, 120.0),
            match_ratio=0.0,
        ),
    ]
    assert prof.filter_frame_boxes(noise, min_confidence=0.95) == ("", 0.0)
