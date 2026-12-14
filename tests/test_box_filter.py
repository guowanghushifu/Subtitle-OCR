"""Tests for adaptive video-level SubtitleProfile filtering of background scene text."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core.box_filter import (
    BoxFeature,
    BoxVisualStats,
    DetBox,
    SubtitleProfile,
    VerticalBand,
    _collect_distinct_hash_samples,
    apply_watermark_zones,
    build_det_box,
    detect_static_watermark_zones,
    edge_hash_distance,
    extract_box_visual_stats,
    filter_moving_scene_boxes,
    filter_post_rec_watermarks,
    fit_subtitle_profile,
    fit_visual_subtitle_profile,
    join_same_line_segments,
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


def test_bilingual_white_cn_and_warm_yellow_en_both_orders() -> None:
    # White Chinese top line + warm golden-yellow English bottom line (#E6A500 -> BGR ~(10, 165, 230))
    white_bgr = (245.0, 245.0, 245.0)
    gold_bgr = (10.0, 155.0, 225.0)

    frames_cn_primary: list[list[BoxFeature]] = []
    for i in range(8):
        frames_cn_primary.append(
            [
                _make_feat(
                    f"第{i}句中文台词",
                    0.30,
                    0.70,
                    0.12,
                    0.46,
                    p95=245.0,
                    p05=10.0,
                    grad95=520.0,
                    fg_bgr=white_bgr,
                ),
                _make_feat(
                    f"Golden line {i}",
                    0.26,
                    0.74,
                    0.56,
                    0.82,
                    p95=158.0,
                    p05=12.0,
                    grad95=440.0,
                    fg_bgr=gold_bgr,
                ),
            ]
        )

    prof = fit_subtitle_profile(RoiRole.MAIN, frames_cn_primary)
    assert prof is not None
    assert len(prof.bands) == 2

    # Bilingual frame, CN-only frame, EN-only frame, and yellow over bright wall (m45 >= 0.08)
    cn_only = [
        _make_feat("仅中文台词", 0.34, 0.66, 0.12, 0.46, p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr)
    ]
    en_only = [
        _make_feat("Only yellow English", 0.28, 0.72, 0.56, 0.82, p95=158.0, p05=12.0, grad95=440.0, fg_bgr=gold_bgr)
    ]
    # Note: make sample_bgr white wall and fg_bgr gold with 12% gold pixels in samples
    yellow_wall_samples = _make_feat(
        "Bright wall",
        0.30,
        0.70,
        0.56,
        0.82,
        p95=240.0,
        p05=20.0,
        grad95=430.0,
        fg_bgr=gold_bgr,
        sample_bgr=(240.0, 240.0, 240.0),
        match_ratio=0.12,
    )
    # Force light_fg_bgr shifted by bright wall so color_match relies on m45 >= 0.08
    yellow_wall_samples.visual.light_fg_bgr = np.array([230.0, 235.0, 240.0], dtype=np.float32)

    offcolor_at_en_band = [
        _make_feat(
            "BLUE SIGN",
            0.30,
            0.70,
            0.56,
            0.82,
            p95=115.0,
            p05=35.0,
            grad95=220.0,
            fg_bgr=(210.0, 110.0, 40.0),
            sample_bgr=(210.0, 110.0, 40.0),
            match_ratio=0.0,
        )
    ]
    dim_at_cn_band = [
        _make_feat(
            "背景牌匾",
            0.34,
            0.66,
            0.12,
            0.46,
            p95=120.0,
            p05=30.0,
            grad95=210.0,
            fg_bgr=(120.0, 120.0, 120.0),
            sample_bgr=(120.0, 120.0, 120.0),
            match_ratio=0.0,
        )
    ]

    assert prof.filter_frame_boxes(frames_cn_primary[0], 0.60)[0] == "第0句中文台词\nGolden line 0"
    assert prof.filter_frame_boxes(cn_only, 0.60)[0] == "仅中文台词"
    assert prof.filter_frame_boxes(en_only, 0.60)[0] == "Only yellow English"
    assert prof.filter_frame_boxes([yellow_wall_samples], 0.60)[0] == "Bright wall"
    assert prof.filter_frame_boxes(offcolor_at_en_band, 0.60) == ("", 0.0)
    assert prof.filter_frame_boxes(dim_at_cn_band, 0.60) == ("", 0.0)

    # Reverse order: golden-yellow EN dominates primary band, white CN is secondary band
    frames_en_primary: list[list[BoxFeature]] = []
    for i in range(10):
        row = [
            _make_feat(
                f"Primary EN {i}",
                0.26,
                0.74,
                0.56,
                0.82,
                p95=158.0,
                p05=12.0,
                grad95=500.0,
                fg_bgr=gold_bgr,
            )
        ]
        if i < 6:
            row.append(
                _make_feat(
                    f"副带中文{i}",
                    0.32,
                    0.68,
                    0.12,
                    0.46,
                    p95=245.0,
                    p05=10.0,
                    grad95=450.0,
                    fg_bgr=white_bgr,
                )
            )
        frames_en_primary.append(row)

    rev_prof = fit_subtitle_profile(RoiRole.MAIN, frames_en_primary)
    assert rev_prof is not None
    assert len(rev_prof.bands) == 2
    assert rev_prof.filter_frame_boxes(frames_en_primary[0], 0.60)[0] == "副带中文0\nPrimary EN 0"
    assert rev_prof.filter_frame_boxes(cn_only, 0.60)[0] == "仅中文台词"


def test_alignment_selection_right_align_wide_spacing_and_row_watermark() -> None:
    # 1) Narrow-width left-aligned cues centered near 0.48 -> must pick "left", NOT "center"
    left_near_mid: list[list[BoxFeature]] = []
    widths = [0.12, 0.16, 0.20, 0.24, 0.28, 0.14, 0.18, 0.22, 0.26, 0.12]
    for i, w in enumerate(widths):
        left_near_mid.append([_make_feat(f"左行{i}", 0.38, 0.38 + w, 0.20, 0.85)])
    left_prof = fit_subtitle_profile(RoiRole.MAIN, left_near_mid)
    assert left_prof is not None
    assert left_prof.align_mode == "left"

    # 2) Right-aligned cues drop left corner watermark
    right_frames: list[list[BoxFeature]] = []
    for i, w in enumerate(widths):
        row = [_make_feat(f"右对齐{i}", 0.90 - w, 0.90, 0.20, 0.85)]
        if i < 6:
            # Persistent left-side watermark on the exact same row
            row.insert(0, _make_feat("TV LOGO", 0.06, 0.18, 0.20, 0.85))
        right_frames.append(row)
    right_prof = fit_subtitle_profile(RoiRole.MAIN, right_frames)
    assert right_prof is not None
    assert right_prof.align_mode == "right"
    assert right_prof.filter_frame_boxes(right_frames[0], 0.60)[0] == "右对齐0"

    # 3) Wide-spaced centered cue (gap = 0.20 > 0.08) rescued by whole-line center check,
    #    while persistent same-row corner watermark is excluded during learning and dropped in filtering
    center_frames: list[list[BoxFeature]] = []
    for i in range(10):
        w = 0.18 + 0.03 * (i % 4)
        row = [_make_feat(f"居中台词{i}", 0.50 - 0.5 * w, 0.50 + 0.5 * w, 0.20, 0.85)]
        if i < 6:
            row.append(_make_feat("CORNER88", 0.84, 0.96, 0.20, 0.85))
        center_frames.append(row)
    c_prof = fit_subtitle_profile(RoiRole.MAIN, center_frames)
    assert c_prof is not None
    assert c_prof.align_mode == "center"
    assert abs(c_prof.align_anchor - 0.50) <= 0.02
    assert c_prof.filter_frame_boxes(center_frames[0], 0.60)[0] == "居中台词0"

    wide_spaced = [
        _make_feat("你好", 0.20, 0.40, 0.20, 0.85),
        _make_feat("世界", 0.60, 0.80, 0.20, 0.85),
    ]
    assert c_prof.filter_frame_boxes(wide_spaced, 0.60)[0] == "你好 世界"


def test_static_dedup_and_watermark_immunity() -> None:
    # Single cue repeated 20 times (distinct objects or identical list refs) -> must return None
    single_cue_frames = [[_make_feat("唯一台词", 0.35, 0.65, 0.20, 0.85)] for _ in range(20)]
    assert fit_subtitle_profile(RoiRole.MAIN, single_cue_frames) is None

    shared_frame = [_make_feat("唯一台词", 0.35, 0.65, 0.20, 0.85)]
    assert fit_subtitle_profile(RoiRole.MAIN, [shared_frame] * 20) is None

    # 40-frame constant static watermark at cy=0.20 cannot outvote 6 distinct dialogue cues at cy=0.75
    # and cannot become a secondary band either
    frames: list[list[BoxFeature]] = []
    for i in range(40):
        row = [
            _make_feat(
                "CCTV-6",
                0.76,
                0.94,
                0.08,
                0.32,
                p95=245.0,
                p05=10.0,
                grad95=560.0,
            )
        ]
        if i < 6:
            row.append(
                _make_feat(
                    f"第{i}句真正台词",
                    0.30,
                    0.70,
                    0.62,
                    0.88,
                    p95=240.0,
                    p05=10.0,
                    grad95=480.0,
                )
            )
        frames.append(row)

    prof = fit_subtitle_profile(RoiRole.MAIN, frames)
    assert prof is not None
    assert len(prof.bands) == 1
    assert abs(prof.bands[0].cy - 0.75) <= 0.05
    assert prof.filter_frame_boxes(frames[0], 0.60)[0] == "第0句真正台词"
    assert prof.filter_frame_boxes(frames[10], 0.60) == ("", 0.0)


def test_symmetric_wrap_four_line_bilingual_tilt_dark_polarity_and_highlight_rejection() -> None:
    # 1) Symmetric 2-line wrap (1-line cues at cy=0.50, 2-line wrapped cues at cy=0.28 and cy=0.72)
    sym_frames: list[list[BoxFeature]] = []
    for i in range(6):
        sym_frames.append([_make_feat(f"单行台词{i}", 0.30, 0.70, 0.35, 0.65)])
    for i in range(4):
        sym_frames.append(
            [
                _make_feat(f"双行上半句{i}", 0.28, 0.72, 0.14, 0.42),
                _make_feat(f"双行下半句{i}", 0.28, 0.72, 0.58, 0.86),
            ]
        )
    # Standalone 1-frame title card should NOT become a band
    sym_frames.append([_make_feat("地点：上海", 0.38, 0.62, 0.20, 0.50)])
    sym_prof = fit_subtitle_profile(RoiRole.MAIN, sym_frames)
    assert sym_prof is not None
    assert len(sym_prof.bands) == 3
    assert sym_prof.filter_frame_boxes(sym_frames[6], 0.60)[0] == "双行上半句0\n双行下半句0"

    # Single-char tilt tolerance (px_aspect < 1.8, len <= 2, angle=14 deg kept; multi-char tilted rejected)
    tilted_one_char = [_make_feat("好", 0.48, 0.52, 0.35, 0.65, angle_deg=14.0, roi_w=1000, roi_h=200)]
    tilted_two_char_too_steep = [_make_feat("嗯啊", 0.46, 0.54, 0.35, 0.65, angle_deg=25.0, roi_w=1000, roi_h=200)]
    tilted_prop = [_make_feat("Store03", 0.40, 0.60, 0.35, 0.65, angle_deg=14.0, roi_w=1000, roi_h=200)]
    assert sym_prof.filter_frame_boxes(tilted_one_char, 0.60)[0] == "好"
    assert sym_prof.filter_frame_boxes(tilted_two_char_too_steep, 0.60) == ("", 0.0)
    assert sym_prof.filter_frame_boxes(tilted_prop, 0.60) == ("", 0.0)

    # Stray 5% white highlight on off-color blurry sign must be rejected (requires m45 >= 0.08 if fg_dist > 65)
    stray_white_sign = [
        _make_feat(
            "EXIT",
            0.40,
            0.60,
            0.35,
            0.65,
            p95=150.0,
            p05=30.0,
            grad95=200.0,
            fg_bgr=(40.0, 50.0, 120.0),
            sample_bgr=(40.0, 50.0, 120.0),
            match_ratio=0.05,
        )
    ]
    assert sym_prof.filter_frame_boxes(stray_white_sign, 0.60) == ("", 0.0)

    # 2) 4-line bilingual wrap (2 CN bands + 2 EN bands = 4 bands total)
    four_line_frames: list[list[BoxFeature]] = []
    for i in range(6):
        four_line_frames.append(
            [
                _make_feat(f"中文第一行{i}", 0.28, 0.72, 0.04, 0.24),
                _make_feat(f"中文第二行{i}", 0.28, 0.72, 0.28, 0.48),
                _make_feat(f"English line A {i}", 0.24, 0.76, 0.54, 0.72, p95=162.0, fg_bgr=(10.0, 160.0, 230.0)),
                _make_feat(f"English line B {i}", 0.24, 0.76, 0.76, 0.94, p95=162.0, fg_bgr=(10.0, 160.0, 230.0)),
            ]
        )
    four_prof = fit_subtitle_profile(RoiRole.MAIN, four_line_frames)
    assert four_prof is not None
    assert len(four_prof.bands) == 4
    assert four_prof.filter_frame_boxes(four_line_frames[0], 0.60)[0] == (
        "中文第一行0\n中文第二行0\nEnglish line A 0\nEnglish line B 0"
    )

    # 3) Light-gray-bar dark polarity (p50=170, p95=185, p05=15)
    dark_frames: list[list[BoxFeature]] = []
    for i in range(8):
        feat = _make_feat(
            f"黑字台词{i}",
            0.30,
            0.70,
            0.20,
            0.80,
            p95=185.0,
            p05=15.0,
            p50=170.0,
            grad95=450.0,
            fg_bgr=(175.0, 175.0, 175.0),
            sample_bgr=(170.0, 170.0, 170.0),
            match_ratio=0.0,
        )
        feat.visual.dark_fg_bgr = np.array([15.0, 15.0, 15.0], dtype=np.float32)
        feat.visual.pixel_samples[:16] = np.array([15, 15, 15], dtype=np.uint8)
        dark_frames.append([feat])

    dark_prof = fit_subtitle_profile(RoiRole.MAIN, dark_frames)
    assert dark_prof is not None
    assert dark_prof.polarity == "dark"
    white_on_dark_noise = _make_feat(
        "WHITE SIGN",
        0.30,
        0.70,
        0.20,
        0.80,
        p95=240.0,
        p05=115.0,
        p50=140.0,
        grad95=220.0,
        fg_bgr=(240.0, 240.0, 240.0),
        sample_bgr=(140.0, 140.0, 140.0),
        match_ratio=0.0,
    )
    assert dark_prof.filter_frame_boxes(dark_frames[0], 0.60)[0] == "黑字台词0"
    assert dark_prof.filter_frame_boxes([white_on_dark_noise], 0.60) == ("", 0.0)


def _distinct_edge_hash(idx: int) -> int:
    """Generate deterministic 64-bit edge hashes with >= 24-bit pairwise Hamming distance."""
    # Walsh-like 8-bit spread across 8 bytes guarantees large separation across indices
    patterns = (
        0x0F0F0F0F0F0F0F0F,
        0xF0F0F0F00F0F0F0F,
        0x33333333CCCCCCCC,
        0xCCCCCCCC33333333,
        0x5555AAAA5555AAAA,
        0xAAAA5555AAAA5555,
        0x00FF00FF00FF00FF,
        0xFF00FF00FF00FF00,
        0x0000FFFFFFFF0000,
        0xFFFF00000000FFFF,
        0x0F0FF0F00F0FF0F0,
        0xF0F00F0FF0F00F0F,
        0x33CC33CC33CC33CC,
        0xCC33CC33CC33CC33,
        0x5A5A5A5AA5A5A5A5,
        0xA5A5A5A55A5A5A5A,
        0x123456789ABCDEF0,
        0xFEDCBA9876543210,
        0x0123456789ABCDEF,
        0x1122334455667788,
    )
    if idx < len(patterns):
        return patterns[idx]
    val = ((idx + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    return val


def _make_det(
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    edge_hash: int = 0,
    angle_deg: float = 0.0,
    p95: float = 148.0,
    p05: float = 6.0,
    p50: float = 40.0,
    grad95: float = 430.0,
    fg_bgr: tuple[float, float, float] = (140.0, 141.0, 140.0),
    sample_bgr: tuple[float, float, float] | None = None,
    match_ratio: float = 0.25,
    outline_score: float = 0.75,
    roi_w: int = 1000,
    roi_h: int = 200,
) -> DetBox:
    px1, px2 = x1 * roi_w, x2 * roi_w
    py1, py2 = y1 * roi_h, y2 * roi_h
    pts = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float32)

    fg_arr = np.array(fg_bgr, dtype=np.float32)
    other_arr = np.array(
        sample_bgr if sample_bgr is not None else (20.0, 20.0, 20.0), dtype=np.float32
    )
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
        outline_score=outline_score,
        edge_hash=edge_hash,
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


def _render_tight_text(text: str, bg: int = 20, fg: int = 240, outline: bool = True) -> np.ndarray:
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.load_default()
    for p in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).exists():
            font = ImageFont.truetype(p, 40)
            break
    canvas = Image.new("RGB", (900, 120), (bg, bg, bg))
    draw = ImageDraw.Draw(canvas)
    sw = 3 if outline else 0
    x1, y1, x2, y2 = draw.textbbox((24, 24), text, font=font, stroke_width=sw)
    draw.text(
        (24, 24),
        text,
        font=font,
        fill=(fg, fg, fg),
        stroke_width=sw,
        stroke_fill=(0, 0, 0),
    )
    arr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    return arr[max(0, y1) : y2, max(0, x1) : x2]


def test_box_visual_stats_outline_edge_hash_and_det_box() -> None:
    crop_a = _render_tight_text("今天天气真好", bg=20, fg=245, outline=True)
    crop_a_bg = _render_tight_text("今天天气真好", bg=90, fg=245, outline=True)
    crop_b = _render_tight_text("コーヒーを飲みます", bg=20, fg=245, outline=True)
    blurred = cv2.GaussianBlur(crop_a, (11, 11), 3.5)
    flat = np.full((48, 200, 3), 120, dtype=np.uint8)

    vis_a = extract_box_visual_stats(crop_a, 0, 0, crop_a.shape[1], crop_a.shape[0])
    vis_a_bg = extract_box_visual_stats(crop_a_bg, 0, 0, crop_a_bg.shape[1], crop_a_bg.shape[0])
    vis_b = extract_box_visual_stats(crop_b, 0, 0, crop_b.shape[1], crop_b.shape[0])
    vis_blur = extract_box_visual_stats(blurred, 0, 0, blurred.shape[1], blurred.shape[0])
    vis_flat = extract_box_visual_stats(flat, 0, 0, flat.shape[1], flat.shape[0])

    assert vis_a.outline_score > vis_blur.outline_score > vis_flat.outline_score == 0.0
    assert 0 <= vis_a.edge_hash < (1 << 64)
    assert vis_flat.edge_hash == 0
    assert edge_hash_distance(vis_a.edge_hash, vis_a_bg.edge_hash) <= 8
    assert edge_hash_distance(vis_a.edge_hash, vis_b.edge_hash) > 10

    quad = np.array([[100, 20], [500, 20], [500, 100], [100, 100]], dtype=np.float32)
    det = build_det_box(quad, roi_width=1000, roi_height=200, visual=vis_a)
    assert det is not None
    assert abs(det.cx - 0.30) < 1e-5
    assert abs(det.cy - 0.30) < 1e-5
    assert abs(det.bw - 0.40) < 1e-5
    assert abs(det.bh - 0.40) < 1e-5
    assert build_det_box(np.zeros((2, 2), dtype=np.float32), 1000, 200, vis_a) is None


def test_dim1_filter_moving_scene_boxes_drops_panning_preserves_stationary() -> None:
    # 5 frames at 5fps:
    # - panning horizontal street sign (0.20 -> 0.28 across 5 frames)
    # - vertically scrolling T-shirt text (0.15 -> 0.31 across 5 frames)
    # - stationary burnt-in subtitle with tiny +/-0.001 jitter (frames 0..4)
    # - brief 1-frame stationary subtitle on frame 2
    # - oscillating stationary sign (+0.008 / -0.008)
    frames: list[list[DetBox]] = []
    timestamps = [0.0, 0.2, 0.4, 0.6, 0.8]
    for i in range(5):
        jitter = 0.001 if i % 2 == 0 else -0.001
        osc = 0.008 if i % 2 == 0 else 0.0
        row = [
            # Panning street sign
            _make_det(0.15 + 0.02 * i, 0.25 + 0.02 * i, 0.15, 0.40, edge_hash=_distinct_edge_hash(0)),
            # Scrolling vertical sign
            _make_det(0.75, 0.88, 0.10 + 0.04 * i, 0.22 + 0.04 * i, edge_hash=_distinct_edge_hash(1)),
            # Stationary burnt-in subtitle
            _make_det(0.35 + jitter, 0.65 + jitter, 0.62, 0.90, edge_hash=_distinct_edge_hash(2)),
            # Non-monotonic jittering sign (not monotonic drift)
            _make_det(0.05 + osc, 0.12 + osc, 0.50, 0.65, edge_hash=_distinct_edge_hash(3)),
        ]
        if i == 2:
            # Brief 1-frame stationary subtitle must NEVER be dropped
            row.append(_make_det(0.42, 0.58, 0.30, 0.55, edge_hash=_distinct_edge_hash(4)))
        frames.append(row)

    filtered = filter_moving_scene_boxes(frames, timestamps)
    assert len(filtered) == 5
    for i in range(5):
        kept_hashes = {b.visual.edge_hash for b in filtered[i]}
        assert _distinct_edge_hash(0) not in kept_hashes
        assert _distinct_edge_hash(1) not in kept_hashes
        assert _distinct_edge_hash(2) in kept_hashes
        assert _distinct_edge_hash(3) in kept_hashes
        if i == 2:
            assert _distinct_edge_hash(4) in kept_hashes

    # Left-aligned changing dialogue expanding right edge (x1 pinned) must NOT be dropped
    left_expand = [
        [_make_det(0.10, 0.16, 0.55, 0.85, edge_hash=_distinct_edge_hash(5))],
        [_make_det(0.10, 0.30, 0.55, 0.85, edge_hash=_distinct_edge_hash(6))],
        [_make_det(0.10, 0.48, 0.55, 0.85, edge_hash=_distinct_edge_hash(7))],
    ]
    kept_expand = filter_moving_scene_boxes(left_expand, [0.0, 0.2, 0.4])
    assert [len(fb) for fb in kept_expand] == [1, 1, 1]


def test_dim2_detect_and_apply_static_watermark_zones() -> None:
    # 50 frames at 0.5s step = 25s total:
    # - Top-right corner watermark at (0.78..0.95, 0.08..0.28) with constant edge_hash (dist <= 2)
    # - Fixed subtitle region at (0.30..0.70, 0.55..0.88) cycling through 5 distinct edge_hash clusters
    frames: list[list[DetBox]] = []
    timestamps = [0.5 * i for i in range(50)]
    wm_base = _distinct_edge_hash(0)
    for i in range(50):
        wm_hash = wm_base ^ (0b11 if i % 2 else 0)  # Hamming dist <= 2
        dlg_hash = _distinct_edge_hash(1 + (i // 10))  # 5 distinct clusters
        jx = 0.002 if i % 2 else 0.0
        frames.append(
            [
                _make_det(0.78 + jx, 0.95 + jx, 0.08, 0.28, edge_hash=wm_hash),
                _make_det(0.30, 0.70, 0.55, 0.88, edge_hash=dlg_hash),
            ]
        )

    zones = detect_static_watermark_zones(frames, timestamps)
    assert len(zones) == 1
    zx1, zy1, zx2, zy2 = zones[0]
    assert 0.75 <= zx1 <= 0.81 and 0.92 <= zx2 <= 0.98

    cleaned = apply_watermark_zones(frames, zones)
    assert all(len(fb) == 1 for fb in cleaned)
    assert all(fb[0].cx < 0.60 for fb in cleaned)

    # Short cue (< 20s and < 40 frames) must NOT be flagged even at 100% coverage
    short_frames = [
        [_make_det(0.30, 0.70, 0.55, 0.88, edge_hash=wm_base)] for _ in range(20)
    ]
    assert detect_static_watermark_zones(short_frames, [0.2 * i for i in range(20)]) == []

    # High-coverage (>= 0.35) with >= 40 frames AND covered_dur >= 20s IS flagged even with flicker
    cov_frames: list[list[DetBox]] = []
    for i in range(130):
        row = [_make_det(0.30, 0.70, 0.55, 0.88, edge_hash=_distinct_edge_hash(1 + (i // 13)))]
        if i % 5 != 0:  # 104 frames (20.8s >= 20s), coverage = 0.80 >= 0.35, max unbroken run = 0.8s
            row.append(_make_det(0.04, 0.18, 0.08, 0.25, edge_hash=wm_base))
        cov_frames.append(row)
    cov_zones = detect_static_watermark_zones(cov_frames, [0.2 * i for i in range(130)])
    assert len(cov_zones) == 1
    assert cov_zones[0][2] < 0.25

    # Repro cases from Dim 2 audit:
    # (1) 9s wide cue (bw=0.62) + 4x 3s short centered replies (bw=0.16..0.22) in 25s -> 0 removed
    # (2) 12s wide cue + 4x 4s short centered replies in 28s -> 0 removed
    for long_sec, reply_sec in ((9.0, 3.0), (12.0, 4.0)):
        n_long = int(round(long_sec * 5))
        n_rep = int(round(reply_sec * 5))
        seq: list[list[DetBox]] = []
        for _ in range(n_long):
            seq.append([_make_det(0.19, 0.81, 0.58, 0.88, edge_hash=_distinct_edge_hash(0))])
        for r_idx in range(4):
            bw = 0.16 + 0.02 * r_idx
            x1 = 0.50 - 0.5 * bw
            x2 = 0.50 + 0.5 * bw
            for _ in range(n_rep):
                seq.append([_make_det(x1, x2, 0.58, 0.88, edge_hash=_distinct_edge_hash(1 + r_idx))])
        ts_seq = [0.2 * i for i in range(len(seq))]
        z_seq = detect_static_watermark_zones(seq, ts_seq)
        assert z_seq == []
        out_seq = apply_watermark_zones(seq, z_seq)
        assert sum(len(fb) for fb in out_seq) == len(seq)

    # (3) 22s wide cue (bw=0.62) + 4x 4s short centered replies in 38s:
    # wide cue may flag its own wide zone, but mutual match MUST keep all 80 short replies
    seq_22: list[list[DetBox]] = []
    for _ in range(110):
        seq_22.append([_make_det(0.19, 0.81, 0.58, 0.88, edge_hash=_distinct_edge_hash(0))])
    for r_idx in range(4):
        bw = 0.16 + 0.02 * r_idx
        x1 = 0.50 - 0.5 * bw
        x2 = 0.50 + 0.5 * bw
        for _ in range(20):
            seq_22.append([_make_det(x1, x2, 0.58, 0.88, edge_hash=_distinct_edge_hash(1 + r_idx))])
    ts_22 = [0.2 * i for i in range(len(seq_22))]
    z_22 = detect_static_watermark_zones(seq_22, ts_22)
    out_22 = apply_watermark_zones(seq_22, z_22)
    assert sum(len(fb) for fb in out_22[110:]) == 80


def test_dim3_visual_profile_cn_en_cn_jp_furigana_and_det_filtering() -> None:
    white_bgr = (245.0, 245.0, 245.0)
    gold_bgr = (10.0, 155.0, 225.0)

    # 1) CN (white) + EN (warm yellow) bilingual + 40-frame constant corner watermark
    bi_frames: list[list[DetBox]] = []
    for i in range(40):
        row = [
            _make_det(0.78, 0.96, 0.08, 0.30, edge_hash=_distinct_edge_hash(0), p95=245.0, p05=10.0, grad95=540.0, fg_bgr=white_bgr)
        ]
        if i < 8:
            row.extend(
                [
                    _make_det(0.30, 0.70, 0.14, 0.44, edge_hash=_distinct_edge_hash(1 + i), p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr),
                    _make_det(0.26, 0.74, 0.56, 0.84, edge_hash=_distinct_edge_hash(10 + i), p95=158.0, p05=12.0, grad95=450.0, fg_bgr=gold_bgr),
                ]
            )
        bi_frames.append(row)

    prof = fit_visual_subtitle_profile(RoiRole.MAIN, bi_frames, [0.2 * i for i in range(40)])
    assert prof is not None
    assert len(prof.bands) == 2
    assert prof.align_mode == "center"

    # match_band_index works on DetBox and respects near-square 1-2 char angle relaxation
    cn_box = _make_det(0.32, 0.68, 0.14, 0.44, edge_hash=_distinct_edge_hash(1), p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr)
    en_box = _make_det(0.28, 0.72, 0.56, 0.84, edge_hash=_distinct_edge_hash(10), p95=158.0, p05=12.0, grad95=450.0, fg_bgr=gold_bgr)
    tilted_one_char = _make_det(0.48, 0.52, 0.14, 0.44, angle_deg=14.0, p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr)
    tilted_prop = _make_det(0.35, 0.65, 0.14, 0.44, angle_deg=14.0, p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr)
    offcolor_noise = _make_det(
        0.30, 0.70, 0.56, 0.84, p95=105.0, p05=35.0, grad95=200.0, fg_bgr=(210.0, 100.0, 30.0), sample_bgr=(210.0, 100.0, 30.0), match_ratio=0.0
    )

    assert prof.match_band_index(cn_box) == 0
    assert prof.match_band_index(en_box) == 1
    assert prof.match_band_index(tilted_one_char) == 0
    assert prof.match_band_index(tilted_prop) is None
    assert prof.match_band_index(offcolor_noise) is None

    # filter_det_boxes keeps bilingual bands, drops off-center watermark, rescues wide-spaced centered cue
    grouped = prof.filter_det_boxes([cn_box, en_box, bi_frames[0][0], offcolor_noise])
    assert list(grouped.keys()) == [0, 1]
    assert grouped[0] == [cn_box]
    assert grouped[1] == [en_box]

    wide_left = _make_det(0.20, 0.40, 0.14, 0.44, p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr)
    wide_right = _make_det(0.60, 0.80, 0.14, 0.44, p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr)
    rescued = prof.filter_det_boxes([wide_left, wide_right])
    assert len(rescued[0]) == 2

    # 2) CN + JP bilingual with tiny furigana above JP (bh = 0.10 < 0.35 * 0.40) -> furigana rejected
    jp_frames: list[list[DetBox]] = []
    for i in range(8):
        jp_frames.append(
            [
                # Tiny furigana boxes (2 per frame, bh=0.10)
                _make_det(0.32, 0.40, 0.04, 0.14, edge_hash=_distinct_edge_hash(20 + i), p95=240.0, p05=10.0, grad95=500.0, fg_bgr=white_bgr),
                _make_det(0.54, 0.62, 0.04, 0.14, edge_hash=_distinct_edge_hash(30 + i), p95=240.0, p05=10.0, grad95=500.0, fg_bgr=white_bgr),
                # Main Japanese band (bh=0.40)
                _make_det(0.28, 0.72, 0.18, 0.58, edge_hash=_distinct_edge_hash(i), p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr),
                # Secondary Chinese/English band (bh=0.28)
                _make_det(0.32, 0.68, 0.64, 0.92, edge_hash=_distinct_edge_hash(10 + i), p95=245.0, p05=10.0, grad95=500.0, fg_bgr=white_bgr),
            ]
        )

    jp_prof = fit_visual_subtitle_profile(RoiRole.MAIN, jp_frames)
    assert jp_prof is not None
    assert len(jp_prof.bands) == 2
    assert all(b.bh >= 0.25 for b in jp_prof.bands)
    kept_jp = jp_prof.filter_det_boxes(jp_frames[0])
    assert len(kept_jp) == 2
    assert sum(len(v) for v in kept_jp.values()) == 2  # Both furigana boxes dropped

    # Realistic 0.45x furigana ruby sitting directly above main JP kanji (bh=0.18 vs 0.40)
    ruby_frames: list[list[DetBox]] = []
    for i in range(8):
        ruby_frames.append(
            [
                _make_det(0.34, 0.48, 0.14, 0.32, edge_hash=_distinct_edge_hash(20 + i), p95=240.0, p05=10.0, grad95=500.0, fg_bgr=white_bgr),
                _make_det(0.28, 0.72, 0.36, 0.76, edge_hash=_distinct_edge_hash(i), p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr),
            ]
        )
    ruby_prof = fit_visual_subtitle_profile(RoiRole.MAIN, ruby_frames)
    assert ruby_prof is not None
    assert len(ruby_prof.bands) == 1
    kept_ruby = ruby_prof.filter_det_boxes(ruby_frames[0])
    assert sum(len(v) for v in kept_ruby.values()) == 1

    # Single-cluster static data returns None
    static_only = [[_make_det(0.30, 0.70, 0.20, 0.80, edge_hash=_distinct_edge_hash(0))] for _ in range(15)]
    assert fit_visual_subtitle_profile(RoiRole.MAIN, static_only) is None

    # 3) JP + EN where smaller EN dominates primary (10 frames) and JP (6 frames) + furigana (6 frames) co-occur
    jp_en_frames: list[list[DetBox]] = []
    for i in range(10):
        row = [
            _make_det(0.26, 0.74, 0.62, 0.88, edge_hash=_distinct_edge_hash(i), p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr)
        ]
        if i < 6:
            row.extend(
                [
                    _make_det(0.30, 0.70, 0.16, 0.56, edge_hash=_distinct_edge_hash(12 + i), p95=245.0, p05=10.0, grad95=520.0, fg_bgr=white_bgr),
                    _make_det(0.35, 0.45, 0.03, 0.13, edge_hash=_distinct_edge_hash(20 + i), p95=240.0, p05=10.0, grad95=500.0, fg_bgr=white_bgr),
                ]
            )
        jp_en_frames.append(row)
    jp_en_prof = fit_visual_subtitle_profile(RoiRole.MAIN, jp_en_frames)
    assert jp_en_prof is not None
    assert len(jp_en_prof.bands) == 2
    assert len(jp_en_prof.filter_det_boxes(jp_en_frames[0])) == 2

    # 4) Symmetric 1/2-line wrap via DetBox
    sym_det: list[list[DetBox]] = []
    for i in range(6):
        sym_det.append([_make_det(0.30, 0.70, 0.35, 0.65, edge_hash=_distinct_edge_hash(i))])
    for i in range(4):
        sym_det.append(
            [
                _make_det(0.28, 0.72, 0.14, 0.42, edge_hash=_distinct_edge_hash(10 + 2 * i)),
                _make_det(0.28, 0.72, 0.58, 0.86, edge_hash=_distinct_edge_hash(11 + 2 * i)),
            ]
        )
    sym_det_prof = fit_visual_subtitle_profile(RoiRole.MAIN, sym_det)
    assert sym_det_prof is not None
    assert len(sym_det_prof.bands) == 3

    # 5) Dark-on-light polarity via DetBox
    dark_det: list[list[DetBox]] = []
    for i in range(8):
        d = _make_det(
            0.30,
            0.70,
            0.20,
            0.80,
            edge_hash=_distinct_edge_hash(i),
            p95=185.0,
            p05=15.0,
            p50=170.0,
            grad95=450.0,
            fg_bgr=(175.0, 175.0, 175.0),
            sample_bgr=(170.0, 170.0, 170.0),
            match_ratio=0.0,
        )
        d.visual.dark_fg_bgr = np.array([15.0, 15.0, 15.0], dtype=np.float32)
        d.visual.pixel_samples[:16] = np.array([15, 15, 15], dtype=np.uint8)
        dark_det.append([d])
    dark_det_prof = fit_visual_subtitle_profile(RoiRole.MAIN, dark_det)
    assert dark_det_prof is not None
    assert dark_det_prof.polarity == "dark"


def test_dim4_filter_post_rec_watermarks() -> None:
    prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.50, bh=0.35, count=10)],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.10,
        polarity="light",
        med_p95=240.0,
        med_p05=10.0,
        med_con=230.0,
        med_grad95=500.0,
    )

    events: list[tuple[tuple[float, float, float, float], str]] = []
    for i in range(8):
        events.append(((0.30, 0.20, 0.70, 0.80), f"第{i}句正常台词"))
    for i in range(6):
        events.append(((0.78, 0.05, 0.96, 0.22), "CCTV-6"))

    dropped_with_prof = filter_post_rec_watermarks(events, profile=prof)
    dropped_no_prof = filter_post_rec_watermarks(events, profile=None)
    assert dropped_with_prof == set(range(8, 14))
    assert dropped_no_prof == set(range(8, 14))

    # Centered repeated subtitle on anchor is NEVER flagged
    centered_repeats = [((0.30, 0.20, 0.70, 0.80), f"台词{i}") for i in range(8)] + [
        ((0.44, 0.20, 0.56, 0.80), "谢谢") for _ in range(6)
    ]
    assert filter_post_rec_watermarks(centered_repeats, profile=prof) == set()
    assert filter_post_rec_watermarks(centered_repeats, profile=None) == set()

    # Fewer than 5 repeats -> not flagged; < 35% (5 of 20) -> not flagged
    few_corner = events[:8] + events[8:12]
    assert filter_post_rec_watermarks(few_corner, profile=prof) == set()
    low_ratio = [((0.30, 0.20, 0.70, 0.80), f"台词{i}") for i in range(15)] + [
        ((0.78, 0.05, 0.96, 0.22), "CCTV-6") for _ in range(5)
    ]
    assert filter_post_rec_watermarks(low_ratio, profile=prof) == set()

    # Left-aligned short repeated cue with profile=None must NOT be misclassified as corner watermark
    left_dialogue = [((0.10, 0.20, 0.45 + 0.03 * i, 0.80), f"左对齐台词{i}") for i in range(8)] + [
        ((0.10, 0.20, 0.18, 0.80), "是的") for _ in range(6)
    ]
    assert filter_post_rec_watermarks(left_dialogue, profile=None) == set()


def test_join_same_line_segments_japanese_chinese_english() -> None:
    # Compact Japanese Hiragana + Katakana + Kanji when gap < 0.22 * avg_h (e.g. 0.18 * 40 = 7.2)
    assert join_same_line_segments([(0.0, 120.0, 40.0, "コーヒーを"), (127.0, 240.0, 40.0, "飲みます")]) == "コーヒーを飲みます"
    assert join_same_line_segments([(0.0, 80.0, 40.0, "減塩"), (87.0, 200.0, 40.0, "しょうゆ")]) == "減塩しょうゆ"
    assert join_same_line_segments([(0.0, 30.0, 40.0, "「"), (36.0, 90.0, 40.0, "はい"), (96.0, 120.0, 40.0, "」")]) == "「はい」"

    # Wide speaker space preserved when gap >= 0.22 * avg_h (e.g. 0.30 * 40 = 12.0)
    assert join_same_line_segments([(0.0, 140.0, 40.0, "こんにちは"), (152.0, 220.0, 40.0, "世界")]) == "こんにちは 世界"
    assert join_same_line_segments([(0.0, 80.0, 40.0, "你好"), (92.0, 172.0, 40.0, "世界")]) == "你好 世界"

    # English & mixed JP/CN + ASCII
    assert join_same_line_segments([(0.0, 80.0, 32.0, "Hello"), (92.0, 180.0, 32.0, "World")]) == "Hello World"
    assert join_same_line_segments([(0.0, 80.0, 32.0, "すごい"), (81.0, 95.0, 32.0, "!")]) == "すごい!"
    assert join_same_line_segments([(0.0, 60.0, 40.0, "100"), (62.0, 95.0, 40.0, "円")]) == "100円"
    assert join_same_line_segments([(0.0, 120.0, 40.0, "你好世界"), (135.0, 210.0, 40.0, "Hello")]) == "你好世界 Hello"


def test_4d_filters_scale_linearly_on_13500_frames() -> None:
    rng = np.random.default_rng(42)
    n_frames = 13500
    sub_hashes_top = [int(v) for v in rng.integers(1, (1 << 63) - 1, size=n_frames // 20, dtype=np.uint64)]
    sub_hashes_bot = [int(v) for v in rng.integers(1, (1 << 63) - 1, size=n_frames // 20, dtype=np.uint64)]
    wm_hash = int(rng.integers(1, (1 << 63) - 1, size=1, dtype=np.uint64)[0])
    noise_cys = rng.uniform(0.05, 0.95, size=(n_frames, 4))
    noise_cxs = rng.uniform(0.08, 0.92, size=(n_frames, 4))
    noise_hashes = rng.integers(1, (1 << 63) - 1, size=(n_frames, 4), dtype=np.uint64)

    sub_top = [
        _make_det(0.30, 0.70, 0.18, 0.44, edge_hash=h) for h in sub_hashes_top
    ]
    sub_bot = [
        _make_det(0.28, 0.72, 0.58, 0.84, edge_hash=h) for h in sub_hashes_bot
    ]
    wm_box = _make_det(0.82, 0.96, 0.05, 0.22, edge_hash=wm_hash)

    scene_fg = np.array([60.0, 80.0, 140.0], dtype=np.float32)
    dark_fg = np.array([15.0, 15.0, 15.0], dtype=np.float32)
    scene_samples = np.full((64, 3), 60, dtype=np.uint8)
    white_vis = _make_det(0.10, 0.20, 0.10, 0.20, edge_hash=1).visual

    def _noise_det(cx: float, cy: float, h: int, *, crisp_white: bool = False) -> DetBox:
        x1 = max(0.0, cx - 0.06)
        x2 = min(1.0, cx + 0.06)
        y1 = max(0.0, cy - 0.08)
        y2 = min(1.0, cy + 0.08)
        pts = np.array([[x1 * 1000, y1 * 200], [x2 * 1000, y1 * 200], [x2 * 1000, y2 * 200], [x1 * 1000, y2 * 200]], dtype=np.float32)
        if crisp_white:
            vis = BoxVisualStats(
                p95=white_vis.p95,
                p05=white_vis.p05,
                p50=white_vis.p50,
                contrast=white_vis.contrast,
                grad95=white_vis.grad95,
                light_fg_bgr=white_vis.light_fg_bgr,
                dark_fg_bgr=dark_fg,
                pixel_samples=white_vis.pixel_samples,
                v_p95=white_vis.v_p95,
                outline_score=white_vis.outline_score,
                edge_hash=h,
            )
        else:
            vis = BoxVisualStats(
                p95=72.0,
                p05=36.0,
                p50=52.0,
                contrast=36.0,
                grad95=120.0,
                light_fg_bgr=scene_fg,
                dark_fg_bgr=dark_fg,
                pixel_samples=scene_samples,
                v_p95=80.0,
                outline_score=0.15,
                edge_hash=h,
            )
        return DetBox(box=pts, x1=x1, y1=y1, x2=x2, y2=y2, cx=cx, cy=cy, bh=y2 - y1, bw=x2 - x1, angle_deg=0.0, visual=vis)

    frames_scene = [
        [
            sub_top[i // 20],
            sub_bot[i // 20],
            _noise_det(float(noise_cxs[i, 0]), float(noise_cys[i, 0]), int(noise_hashes[i, 0])),
            _noise_det(float(noise_cxs[i, 1]), float(noise_cys[i, 1]), int(noise_hashes[i, 1])),
            _noise_det(float(noise_cxs[i, 2]), float(noise_cys[i, 2]), int(noise_hashes[i, 2])),
            _noise_det(float(noise_cxs[i, 3]), float(noise_cys[i, 3]), int(noise_hashes[i, 3])),
        ]
        for i in range(n_frames)
    ]
    for i in range(125):
        frames_scene[i].append(wm_box)
    timestamps = [0.2 * i for i in range(n_frames)]

    t0 = time.perf_counter()
    f1 = filter_moving_scene_boxes(frames_scene, timestamps)
    zones = detect_static_watermark_zones(f1, timestamps)
    f2 = apply_watermark_zones(f1, zones)
    prof = fit_visual_subtitle_profile(RoiRole.MAIN, f2, timestamps)
    elapsed_scene = time.perf_counter() - t0

    assert len(zones) == 1
    assert prof is not None
    assert len(prof.bands) == 2
    assert elapsed_scene < 2.0, f"13500-frame 4D pipeline took too long: {elapsed_scene:.2f}s"

    # Stress Pass A + alignment clustering with 54,000 high-contrast unique-hash noise boxes
    frames_hard = [
        [
            sub_top[i // 20],
            sub_bot[i // 20],
            _noise_det(float(noise_cxs[i, 0]), float(noise_cys[i, 0]), int(noise_hashes[i, 0]), crisp_white=True),
            _noise_det(float(noise_cxs[i, 1]), float(noise_cys[i, 1]), int(noise_hashes[i, 1]), crisp_white=True),
            _noise_det(float(noise_cxs[i, 2]), float(noise_cys[i, 2]), int(noise_hashes[i, 2]), crisp_white=True),
            _noise_det(float(noise_cxs[i, 3]), float(noise_cys[i, 3]), int(noise_hashes[i, 3]), crisp_white=True),
        ]
        for i in range(n_frames)
    ]
    t1 = time.perf_counter()
    prof_hard = fit_visual_subtitle_profile(RoiRole.MAIN, frames_hard, timestamps)
    elapsed_hard = time.perf_counter() - t1
    assert prof_hard is not None
    assert len(prof_hard.bands) >= 2
    assert elapsed_hard < 2.0, f"13500-frame fit_visual_subtitle_profile took too long: {elapsed_hard:.2f}s"


def test_dim_hdr_white_crisp_highlight_grad_threshold() -> None:
    med_fg = np.array([160.0, 160.0, 160.0], dtype=np.float32)
    profile = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.50, bh=0.35, count=20)],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=160.0,
        med_p05=5.0,
        med_con=155.0,
        med_grad95=450.0,
        med_fg_bgr=med_fg,
    )

    # Dimmer HDR white subtitle: fg_dist ~ 58 (<= 65.0), grad95 = 0.60 * med_grad95 (270.0),
    # contrast = 125.0 (>= 0.72 * 155.0), luma_ok = True, match_ratio = 0.0 -> accepted
    dimmer_hdr_white = _make_feat(
        "暗白字幕",
        0.35,
        0.65,
        0.32,
        0.68,
        p95=130.0,
        p05=5.0,
        grad95=270.0,
        fg_bgr=(126.5, 126.5, 126.5),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    assert profile.matches_box(dimmer_hdr_white) is True

    # Mismatched-color box (fg_dist > 70) with 0.60 * med_grad95 must still be rejected
    mismatched_color = _make_feat(
        "偏色牌匾",
        0.35,
        0.65,
        0.32,
        0.68,
        p95=140.0,
        p05=10.0,
        grad95=270.0,
        fg_bgr=(90.0, 140.0, 210.0),
        sample_bgr=(90.0, 140.0, 210.0),
        match_ratio=0.0,
    )
    assert profile.matches_box(mismatched_color) is False

    # Low-contrast background box (fg_dist ~ 58, contrast < 0.72 * med_con) must still be rejected
    low_contrast_bg = _make_feat(
        "低对比背景",
        0.35,
        0.65,
        0.32,
        0.68,
        p95=130.0,
        p05=50.0,
        grad95=270.0,
        fg_bgr=(126.5, 126.5, 126.5),
        sample_bgr=(50.0, 50.0, 50.0),
        match_ratio=0.0,
    )
    assert profile.matches_box(low_contrast_bg) is False


def _render_padded_line(
    text: str, *, bg: int = 24, fg: tuple[int, int, int] = (235, 175, 25), width: int = 800, height: int = 68
) -> np.ndarray:
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.load_default()
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ):
        if Path(p).exists():
            font = ImageFont.truetype(p, 28)
            break
    canvas = Image.new("RGB", (width, height), (bg, bg, bg))
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 18), text, font=font, fill=fg, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def test_edge_hash_dhash_discriminates_padded_english_sentences_and_dim2_preserves_them() -> None:
    crop1 = _render_padded_line("Some people are just natural-born worriers.", bg=24)
    crop1_alt_bg = _render_padded_line("Some people are just natural-born worriers.", bg=92)
    crop2 = _render_padded_line("One of the most prolific scientists of the 20th century.", bg=24)
    crop3 = _render_padded_line("Well, you're kind of dressed like you kidnapped yourself.", bg=24)
    crop4 = _render_padded_line("I'm trying to block out sensory input.", bg=24)

    v1 = extract_box_visual_stats(crop1, 0, 0, crop1.shape[1], crop1.shape[0])
    v1_bg = extract_box_visual_stats(crop1_alt_bg, 0, 0, crop1_alt_bg.shape[1], crop1_alt_bg.shape[0])
    v2 = extract_box_visual_stats(crop2, 0, 0, crop2.shape[1], crop2.shape[0])
    v3 = extract_box_visual_stats(crop3, 0, 0, crop3.shape[1], crop3.shape[0])
    v4 = extract_box_visual_stats(crop4, 0, 0, crop4.shape[1], crop4.shape[0])

    assert edge_hash_distance(v1.edge_hash, v1_bg.edge_hash) <= 8
    assert edge_hash_distance(v1.edge_hash, v2.edge_hash) > 12

    hashes = [v1.edge_hash, v2.edge_hash, v3.edge_hash, v4.edge_hash]
    frames: list[list[DetBox]] = []
    for i in range(120):
        h = hashes[(i // 15) % len(hashes)]
        frames.append([_make_det(0.32, 0.68, 0.68, 0.92, edge_hash=h)])
    zones = detect_static_watermark_zones(frames, [0.2 * i for i in range(120)])
    assert zones == []


def test_pass_a_alignment_gate_drops_left_cast_credits_keeps_centered_bilingual() -> None:
    yellow_fg = (40.0, 157.0, 220.0)
    frames: list[list[DetBox]] = []
    for i in range(24):
        cn_w = 0.24 + 0.04 * (i % 4)
        en_w = 0.28 + 0.04 * (i % 4)
        row: list[DetBox] = [
            _make_det(
                0.50 - 0.5 * cn_w,
                0.50 + 0.5 * cn_w,
                0.30,
                0.66,
                edge_hash=_distinct_edge_hash(i),
                p95=220.0,
                grad95=690.0,
                fg_bgr=(215.0, 216.0, 217.0),
            ),
            _make_det(
                0.50 - 0.5 * en_w,
                0.50 + 0.5 * en_w,
                0.66,
                0.94,
                edge_hash=_distinct_edge_hash(100 + i),
                p95=172.0,
                grad95=420.0,
                fg_bgr=yellow_fg,
                sample_bgr=yellow_fg,
            ),
        ]
        if 4 <= i < 14:
            # Left-anchored cast credits (1 wider credit reaching cx=0.43, rest left-side cx<=0.335)
            cx2 = 0.71 if i == 10 else 0.52
            row.append(
                _make_det(
                    0.15,
                    cx2,
                    0.02,
                    0.36,
                    edge_hash=_distinct_edge_hash(200 + (i // 3)),
                    p95=235.0,
                    grad95=760.0,
                    fg_bgr=(220.0, 224.0, 226.0),
                )
            )
        frames.append(row)

    prof = fit_visual_subtitle_profile(RoiRole.MAIN, frames)
    assert prof is not None
    assert prof.align_mode == "center"
    assert len(prof.bands) == 2
    assert all(b.cy >= 0.35 for b in prof.bands)

    wider_credit = _make_det(0.15, 0.71, 0.02, 0.36, edge_hash=_distinct_edge_hash(201), p95=235.0, grad95=760.0)
    kept = prof.filter_det_boxes([frames[5][0], frames[5][1], wider_credit])
    assert len(kept) == 2


def test_hdr_bimodal_luminance_crisp_achromatic_rescue_vs_flame_glare() -> None:
    white_cyan_hdr = np.array([250.5, 249.0, 197.2], dtype=np.float32)
    fire_prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.386, bh=0.485, count=30)],
        align_mode="center",
        align_anchor=0.499,
        align_tol=0.09,
        polarity="light",
        med_p95=236.0,
        med_p05=0.0,
        med_con=207.0,
        med_grad95=666.0,
        med_fg_bgr=white_cyan_hdr,
    )

    dark_scene_167 = _make_feat(
        "氨气泄漏会发生爆炸的",
        0.36,
        0.64,
        0.15,
        0.62,
        p95=167.0,
        p05=0.0,
        grad95=591.4,
        fg_bgr=(166.5, 166.3, 166.1),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    dark_scene_179 = _make_feat(
        "今晚23时37分左右",
        0.36,
        0.64,
        0.15,
        0.62,
        p95=179.0,
        p05=0.0,
        grad95=697.0,
        fg_bgr=(174.8, 176.2, 176.5),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    assert fire_prof.matches_box(dark_scene_167) is True
    assert fire_prof.matches_box(dark_scene_179) is True

    flame_glare = _make_feat(
        "FLAME",
        0.38,
        0.62,
        0.16,
        0.60,
        p95=232.0,
        p05=153.0,
        grad95=206.0,
        fg_bgr=(255.0, 253.5, 177.2),
        sample_bgr=(255.0, 253.5, 177.2),
        match_ratio=0.0,
    )
    mid_con_glare = _make_feat(
        "SMOKE",
        0.38,
        0.62,
        0.16,
        0.60,
        p95=220.0,
        p05=100.0,
        grad95=183.9,
        fg_bgr=(220.0, 220.0, 220.0),
        sample_bgr=(100.0, 100.0, 100.0),
        match_ratio=0.0,
    )
    colored_sign = _make_feat(
        "EXIT",
        0.38,
        0.62,
        0.16,
        0.60,
        p95=167.0,
        p05=0.0,
        grad95=591.4,
        fg_bgr=(90.0, 140.0, 210.0),
        sample_bgr=(90.0, 140.0, 210.0),
        match_ratio=0.0,
    )
    assert fire_prof.matches_box(flame_glare) is False
    assert fire_prof.matches_box(mid_con_glare) is False
    assert fire_prof.matches_box(colored_sign) is False

    yellow_band_prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.79, bh=0.29, count=25)],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=210.0,
        med_p05=5.0,
        med_con=195.0,
        med_grad95=550.0,
        med_fg_bgr=np.array([35.0, 165.0, 235.0], dtype=np.float32),
    )
    white_in_yellow_band = _make_feat(
        "WHITE NOISE",
        0.35,
        0.65,
        0.65,
        0.93,
        p95=155.0,
        p05=0.0,
        grad95=500.0,
        fg_bgr=(155.0, 155.0, 155.0),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    assert yellow_band_prof.matches_box(white_in_yellow_band) is False

    # Short 2-3 char HDR white cues ('岳父啊', '林琪') when primary median is 229 / grad95=764.4
    jifeng_prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.265, bh=0.502, count=120)],
        align_mode="center",
        align_anchor=0.499,
        align_tol=0.09,
        polarity="light",
        med_p95=229.0,
        med_p05=0.0,
        med_con=200.0,
        med_grad95=764.4,
        med_fg_bgr=np.array([228.0, 228.3, 228.1], dtype=np.float32),
    )
    cue_short_yuefu = _make_feat(
        "岳父啊",
        0.44,
        0.56,
        0.02,
        0.54,
        p95=167.0,
        p05=0.0,
        grad95=421.0,
        fg_bgr=(163.7, 164.0, 164.4),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    cue_short_linqi = _make_feat(
        "林琪",
        0.45,
        0.55,
        0.02,
        0.56,
        p95=167.0,
        p05=0.0,
        grad95=450.0,
        fg_bgr=(160.7, 161.7, 161.7),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    dim_scene_noise = _make_feat(
        "背景招牌",
        0.42,
        0.58,
        0.02,
        0.56,
        p95=95.0,
        p05=27.0,
        grad95=160.7,
        fg_bgr=(86.0, 94.0, 92.7),
        sample_bgr=(86.0, 94.0, 92.7),
        match_ratio=0.0,
    )
    assert jifeng_prof.matches_box(cue_short_yuefu) is True
    assert jifeng_prof.matches_box(cue_short_linqi) is True
    assert jifeng_prof.matches_box(dim_scene_noise) is False


def test_greedily_append_bands_filters_tiny_credit_cluster_when_primary_dense() -> None:
    frames: list[list[DetBox]] = []
    for i in range(150):
        row = [
            _make_det(
                0.35,
                0.65,
                0.30,
                0.66,
                edge_hash=_distinct_edge_hash(i % 25),
                p95=220.0,
                grad95=690.0,
                fg_bgr=(215.0, 216.0, 217.0),
            )
        ]
        if i % 4 == 0:
            row.append(
                _make_det(
                    0.35,
                    0.65,
                    0.68,
                    0.94,
                    edge_hash=_distinct_edge_hash(100 + (i % 12)),
                    p95=175.0,
                    grad95=510.0,
                    fg_bgr=(40.0, 157.0, 220.0),
                    sample_bgr=(40.0, 157.0, 220.0),
                )
            )
        if i in (20, 40, 60):
            # Only 3 centered overlapping credits (< 3% of 150) must not form a 3rd band
            row.append(
                _make_det(
                    0.30,
                    0.70,
                    0.02,
                    0.32,
                    edge_hash=_distinct_edge_hash(300 + i),
                    p95=215.0,
                    grad95=650.0,
                    fg_bgr=(210.0, 212.0, 215.0),
                )
            )
        frames.append(row)

    prof = fit_visual_subtitle_profile(RoiRole.MAIN, frames)
    assert prof is not None
    assert len(prof.bands) == 2
    assert all(b.cy >= 0.35 for b in prof.bands)


def test_dense_bilingual_tight_roi_avoids_phantom_duplicate_band() -> None:
    # Simulate long-video dense tight-ROI bilingual distribution (>256 unique hashes saturating
    # _cluster_by_edge_hash), where a fringe bin near 0.71 or 0.87 previously split English into
    # two ~2px-apart bands.
    white_bgr = (240.0, 240.0, 240.0)
    frames: list[list[DetBox]] = []
    for i in range(1600):
        h_cn = _distinct_edge_hash(100 + (i // 2))
        h_en = _distinct_edge_hash(5000 + (i // 2))
        cn_w = 0.24 + 0.03 * (i % 4)
        en_w = 0.30 + 0.04 * (i % 5)
        cn_box = _make_det(
            0.50 - 0.5 * cn_w,
            0.50 + 0.5 * cn_w,
            0.00,
            0.575,
            edge_hash=h_cn,
            p95=255.0,
            p05=2.0,
            grad95=896.0,
            fg_bgr=white_bgr,
        )
        if i % 40 == 0:
            # Sparse upper fringe outliers around cy=0.71, bh=0.48
            en_box = _make_det(
                0.50 - 0.5 * en_w,
                0.50 + 0.5 * en_w,
                0.470,
                0.950,
                edge_hash=h_en,
                p95=255.0,
                p05=9.0,
                grad95=874.0,
                fg_bgr=white_bgr,
            )
        elif i % 40 == 20:
            # Sparse lower fringe outliers around cy=0.87, bh=0.26
            en_box = _make_det(
                0.50 - 0.5 * en_w,
                0.50 + 0.5 * en_w,
                0.740,
                1.000,
                edge_hash=h_en,
                p95=255.0,
                p05=9.0,
                grad95=886.0,
                fg_bgr=white_bgr,
            )
        elif i % 3 == 0:
            # Secondary jitter mode around cy=0.800, bh=0.400
            en_box = _make_det(
                0.50 - 0.5 * en_w,
                0.50 + 0.5 * en_w,
                0.600,
                1.000,
                edge_hash=h_en,
                p95=255.0,
                p05=9.0,
                grad95=886.0,
                fg_bgr=white_bgr,
            )
        else:
            # Dominant English mode around cy=0.779, bh=0.442
            en_box = _make_det(
                0.50 - 0.5 * en_w,
                0.50 + 0.5 * en_w,
                0.558,
                1.000,
                edge_hash=h_en,
                p95=255.0,
                p05=9.0,
                grad95=874.0,
                fg_bgr=white_bgr,
            )
        frames.append([cn_box, en_box])

    prof = fit_visual_subtitle_profile(RoiRole.MAIN, frames)
    assert prof is not None
    assert len(prof.bands) == 2
    assert abs(prof.bands[0].cy - 0.2875) <= 0.02
    assert abs(prof.bands[1].cy - 0.785) <= 0.03


def test_hdr_full_episode_saturated_profile_keeps_dark_scene_subtitles() -> None:
    prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.56, bh=0.38, count=6000)],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=255.0,
        med_p05=0.0,
        med_con=255.0,
        med_grad95=855.0,
        med_fg_bgr=np.array([255.0, 255.0, 255.0], dtype=np.float32),
    )

    dark_cues = [
        _make_feat(
            "暗场台词一",
            0.36,
            0.64,
            0.37,
            0.75,
            p95=167.0,
            p05=0.0,
            grad95=625.0,
            fg_bgr=(166.5, 166.5, 166.5),
            match_ratio=0.0,
        ),
        _make_feat(
            "暗场台词二",
            0.36,
            0.64,
            0.37,
            0.75,
            p95=179.0,
            p05=0.0,
            grad95=704.0,
            fg_bgr=(178.0, 177.5, 177.0),
            match_ratio=0.0,
        ),
        _make_feat(
            "暗场台词三",
            0.36,
            0.64,
            0.37,
            0.75,
            p95=182.0,
            p05=0.0,
            grad95=646.5,
            fg_bgr=(174.0, 175.0, 175.0),
            match_ratio=0.0,
        ),
        _make_feat(
            "人少现在",
            0.44,
            0.56,
            0.37,
            0.75,
            p95=167.0,
            p05=0.0,
            grad95=405.0,
            fg_bgr=(155.0, 159.0, 159.0),
            match_ratio=0.0,
        ),
        _make_feat(
            "领完了",
            0.45,
            0.55,
            0.37,
            0.75,
            p95=172.0,
            p05=0.0,
            grad95=412.0,
            fg_bgr=(162.0, 180.0, 179.0),
            match_ratio=0.0,
        ),
        _make_feat(
            "身上才开始冒火",
            0.36,
            0.64,
            0.37,
            0.75,
            p95=214.0,
            p05=0.0,
            grad95=528.0,
            fg_bgr=(223.0, 212.0, 198.0),
            match_ratio=0.0,
        ),
    ]
    for cue in dark_cues:
        assert prof.matches_box(cue) is True

    blurry_white_on_black = _make_feat(
        "BLURRY PROP",
        0.36,
        0.64,
        0.37,
        0.75,
        p95=167.0,
        p05=0.0,
        grad95=240.0,
        fg_bgr=(167.0, 167.0, 167.0),
        match_ratio=0.0,
    )
    assert prof.matches_box(blurry_white_on_black) is False

    hazy_bg = _make_feat(
        "HAZY",
        0.36,
        0.64,
        0.37,
        0.75,
        p95=170.0,
        p05=40.0,
        grad95=500.0,
        fg_bgr=(170.0, 170.0, 170.0),
        sample_bgr=(40.0, 40.0, 40.0),
        match_ratio=0.0,
    )
    colored_sign = _make_feat(
        "EXIT",
        0.36,
        0.64,
        0.37,
        0.75,
        p95=167.0,
        p05=0.0,
        grad95=625.0,
        fg_bgr=(90.0, 140.0, 210.0),
        sample_bgr=(90.0, 140.0, 210.0),
        match_ratio=0.0,
    )
    flame_glare = _make_feat(
        "GLARE",
        0.36,
        0.64,
        0.37,
        0.75,
        p95=232.0,
        p05=153.0,
        grad95=206.0,
        fg_bgr=(255.0, 253.5, 177.2),
        sample_bgr=(255.0, 253.5, 177.2),
        match_ratio=0.0,
    )
    assert prof.matches_box(hazy_bg) is False
    assert prof.matches_box(colored_sign) is False
    assert prof.matches_box(flame_glare) is False


def test_dim1_filter_moving_scene_boxes_preserves_vertical_dbnet_jitter() -> None:
    # Case A (3-frame vertical DBNet jitter matching stationary dark-scene cue):
    # cy drifts slightly (-0.013, -0.012 => dy_c = 0.025) over a tall subtitle box (bh = 0.45)
    case_a = [
        [_make_det(0.359, 0.639, 0.351, 0.801, edge_hash=_distinct_edge_hash(0))],
        [_make_det(0.360, 0.640, 0.338, 0.788, edge_hash=_distinct_edge_hash(1))],
        [_make_det(0.358, 0.638, 0.326, 0.776, edge_hash=_distinct_edge_hash(2))],
    ]
    out_a = filter_moving_scene_boxes(case_a, [0.0, 0.2, 0.4])
    assert [len(fb) for fb in out_a] == [1, 1, 1]

    # Case B (4-frame vertical DBNet jitter): cy 0.545 -> 0.556 -> 0.563 -> 0.570, bh = 0.41
    case_b = [
        [_make_det(0.360, 0.640, 0.340, 0.750, edge_hash=_distinct_edge_hash(3))],
        [_make_det(0.361, 0.641, 0.351, 0.761, edge_hash=_distinct_edge_hash(4))],
        [_make_det(0.360, 0.640, 0.358, 0.768, edge_hash=_distinct_edge_hash(5))],
        [_make_det(0.359, 0.639, 0.365, 0.775, edge_hash=_distinct_edge_hash(6))],
    ]
    out_b = filter_moving_scene_boxes(case_b, [0.0, 0.2, 0.4, 0.6])
    assert [len(fb) for fb in out_b] == [1, 1, 1, 1]

    # Case C (real vertical scroll): bh = 0.12, cy 0.16 -> 0.20 -> 0.24 -> 0.28 (dy_c = 0.12 >= 0.06)
    case_c = [
        [_make_det(0.69, 0.81, 0.10 + 0.04 * i, 0.22 + 0.04 * i, edge_hash=_distinct_edge_hash(7 + i))]
        for i in range(4)
    ]
    out_c = filter_moving_scene_boxes(case_c, [0.0, 0.2, 0.4, 0.6])
    assert [len(fb) for fb in out_c] == [0, 0, 0, 0]

    # Case D (real diagonal drift): bh = 0.35, dx_c = 0.02 >= 0.015, disp = 0.0283 >= 0.025
    case_d = [
        [_make_det(0.12 + 0.01 * i, 0.28 + 0.01 * i, 0.325 + 0.01 * i, 0.675 + 0.01 * i, edge_hash=_distinct_edge_hash(11 + i))]
        for i in range(3)
    ]
    out_d = filter_moving_scene_boxes(case_d, [0.0, 0.2, 0.4])
    assert [len(fb) for fb in out_d] == [0, 0, 0]

    # Case E (moderate vertically scrolling credit line): bh = 0.24, dy_c = 0.036 (0.15 * bh >= 0.10 * bh)
    case_e = [
        [_make_det(0.47, 0.53, 0.60 + 0.018 * i, 0.84 + 0.018 * i, edge_hash=_distinct_edge_hash(14 + i))]
        for i in range(3)
    ]
    out_e = filter_moving_scene_boxes(case_e, [0.0, 0.2, 0.4])
    assert [len(fb) for fb in out_e] == [0, 0, 0]


def test_filter_det_boxes_splits_multiband_merged_short_bilingual_box() -> None:
    white_fg = np.array([250.0, 250.0, 250.0], dtype=np.float32)
    yellow_fg = np.array([20.0, 210.0, 240.0], dtype=np.float32)

    # 1) Standard monochrome 2-band bilingual profile (matches 走 / Go. geometry)
    prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[
            VerticalBand(
                cy=0.31,
                bh=0.58,
                count=120,
                polarity="light",
                med_p95=255.0,
                med_p05=0.0,
                med_v_p95=255.0,
                med_con=255.0,
                med_grad95=950.0,
                med_fg_bgr=white_fg,
            ),
            VerticalBand(
                cy=0.78,
                bh=0.41,
                count=120,
                polarity="light",
                med_p95=255.0,
                med_p05=0.0,
                med_v_p95=255.0,
                med_con=255.0,
                med_grad95=1000.0,
                med_fg_bgr=white_fg,
            ),
        ],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=255.0,
        med_p05=0.0,
        med_con=255.0,
        med_grad95=950.0,
        med_fg_bgr=white_fg,
        med_v_p95=255.0,
    )

    merged_short = _make_det(
        0.47, 0.53, 0.0, 1.0, p95=213.0, p05=0.0, grad95=800.0, fg_bgr=(210.0, 210.0, 210.0), match_ratio=0.10
    )
    split_res = prof.filter_det_boxes([merged_short], roi_height=275)
    assert set(split_res.keys()) == {0, 1}
    assert len(split_res[0]) == 1 and len(split_res[1]) == 1
    assert split_res[0][0].y2 == split_res[1][0].y1
    assert 0.54 <= split_res[0][0].y2 <= 0.62

    # 2) Dual-color bilingual profile (yellow top + white bottom) splits merged box matching one band
    dual_prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[
            VerticalBand(
                cy=0.30,
                bh=0.50,
                count=80,
                polarity="light",
                med_p95=240.0,
                med_p05=0.0,
                med_v_p95=245.0,
                med_con=240.0,
                med_grad95=700.0,
                med_fg_bgr=yellow_fg,
            ),
            VerticalBand(
                cy=0.76,
                bh=0.40,
                count=80,
                polarity="light",
                med_p95=245.0,
                med_p05=0.0,
                med_v_p95=245.0,
                med_con=245.0,
                med_grad95=720.0,
                med_fg_bgr=white_fg,
            ),
        ],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=240.0,
        med_p05=0.0,
        med_con=240.0,
        med_grad95=700.0,
        med_fg_bgr=yellow_fg,
    )
    merged_dual = _make_det(
        0.46, 0.54, 0.04, 0.96, p95=240.0, p05=0.0, grad95=620.0, fg_bgr=(240.0, 240.0, 240.0), match_ratio=0.10
    )
    assert set(dual_prof.filter_det_boxes([merged_dual], roi_height=200).keys()) == {0, 1}

    # 3) Off-center vertical street sign is rejected by alignment filter
    off_center_sign = _make_det(
        0.12, 0.18, 0.0, 1.0, p95=240.0, p05=0.0, grad95=800.0, fg_bgr=(240.0, 240.0, 240.0), match_ratio=0.10
    )
    assert prof.filter_det_boxes([off_center_sign], roi_height=275) == {}

    # 4) Blurry / low-contrast vertical prop is rejected by visual check
    blurry_prop = _make_det(
        0.47, 0.53, 0.0, 1.0, p95=75.0, p05=35.0, grad95=100.0, fg_bgr=(75.0, 75.0, 75.0), match_ratio=0.0
    )
    assert prof.filter_det_boxes([blurry_prop], roi_height=275) == {}

    # 5) Frame that already has overlapping single-band match does NOT duplicate/split
    normal_top = _make_det(
        0.45, 0.55, 0.02, 0.60, p95=255.0, p05=0.0, grad95=950.0, fg_bgr=(250.0, 250.0, 250.0), match_ratio=0.25
    )
    normal_bot = _make_det(
        0.46, 0.54, 0.58, 0.98, p95=255.0, p05=0.0, grad95=980.0, fg_bgr=(250.0, 250.0, 250.0), match_ratio=0.25
    )
    dup_res = prof.filter_det_boxes([normal_top, normal_bot, merged_short], roi_height=275)
    assert len(dup_res[0]) == 1 and len(dup_res[1]) == 1
    assert dup_res[0][0] is normal_top and dup_res[1][0] is normal_bot


def test_dim1_same_row_comotion_drops_merged_credit_singleton_preserves_stationary() -> None:
    timestamps = [0.0, 0.2, 0.4, 0.6, 0.8]
    frames: list[list[DetBox]] = []
    for i in range(5):
        y1 = 0.40 - 0.04 * i
        y2 = 0.60 - 0.04 * i
        row = [
            _make_det(0.10, 0.16, y1, y2, edge_hash=_distinct_edge_hash(10)),
            _make_det(0.22, 0.28, y1, y2, edge_hash=_distinct_edge_hash(11)),
        ]
        if i == 2:
            # 1-frame merged wide credit column on the same row (y=0.32..0.52)
            row.append(_make_det(0.40, 0.54, y1, y2, edge_hash=_distinct_edge_hash(12)))
        if 1 <= i <= 3:
            # Multi-frame stationary subtitle sitting on the exact same y-row on frame 2
            row.append(_make_det(0.70, 0.88, 0.32, 0.52, edge_hash=_distinct_edge_hash(13)))
        frames.append(row)

    filtered = filter_moving_scene_boxes(frames, timestamps)
    for i in range(5):
        kept_hashes = {b.visual.edge_hash for b in filtered[i]}
        assert _distinct_edge_hash(10) not in kept_hashes
        assert _distinct_edge_hash(11) not in kept_hashes
        if i == 2:
            assert _distinct_edge_hash(12) not in kept_hashes
        if 1 <= i <= 3:
            assert _distinct_edge_hash(13) in kept_hashes

    # With only ONE dropped vertical column on that row, the 1-frame singleton is preserved
    single_col_frames: list[list[DetBox]] = []
    for i in range(5):
        y1 = 0.40 - 0.04 * i
        y2 = 0.60 - 0.04 * i
        row = [_make_det(0.10, 0.16, y1, y2, edge_hash=_distinct_edge_hash(20))]
        if i == 2:
            row.append(_make_det(0.40, 0.54, y1, y2, edge_hash=_distinct_edge_hash(21)))
        single_col_frames.append(row)

    filtered_single = filter_moving_scene_boxes(single_col_frames, timestamps)
    assert any(b.visual.edge_hash == _distinct_edge_hash(21) for b in filtered_single[2])


def test_dim1_and_dim2_scale_cleanly_at_10fps() -> None:
    # Reproduce slow-drifting badge ("50X 19" pattern) at 10 fps (dt=0.10s) where 9->10 has <0.005 jitter dip
    cys = [0.391, 0.403, 0.444, 0.456, 0.472, 0.500, 0.532, 0.552, 0.585, 0.589, 0.617]
    ts_10 = [0.05 + 0.10 * i for i in range(len(cys))]
    frames_10: list[list[DetBox]] = []
    for i, cy in enumerate(cys):
        row = [
            _make_det(0.44, 0.49, cy - 0.14, cy + 0.14, edge_hash=_distinct_edge_hash(30)),
        ]
        # Co-occurring stationary 5-frame (0.40s) real subtitle must be kept intact
        if 3 <= i <= 7:
            row.append(_make_det(0.35, 0.65, 0.68, 0.96, edge_hash=_distinct_edge_hash(31)))
        frames_10.append(row)

    out_10 = filter_moving_scene_boxes(frames_10, ts_10)
    for i in range(len(cys)):
        kept_hashes = {b.visual.edge_hash for b in out_10[i]}
        assert _distinct_edge_hash(30) not in kept_hashes
        if 3 <= i <= 7:
            assert _distinct_edge_hash(31) in kept_hashes

    # Dim 2 at 10 fps: 40 frames (4.0s) < min_frames_eff (80) NOT flagged even with relaxed duration
    wm_short = [[_make_det(0.78, 0.95, 0.08, 0.28, edge_hash=_distinct_edge_hash(32))] for _ in range(40)]
    assert (
        detect_static_watermark_zones(
            wm_short, [0.1 * i for i in range(40)], min_duration_sec=3.5
        )
        == []
    )

    # Dim 2 at 10 fps: 220 frames (22s) with a single 0.10s dropout at frame 100 STILL detected
    wm_long = [
        ([] if i == 100 else [_make_det(0.78, 0.95, 0.08, 0.28, edge_hash=_distinct_edge_hash(33))])
        for i in range(220)
    ]
    zones_10 = detect_static_watermark_zones(wm_long, [0.1 * i for i in range(220)])
    assert len(zones_10) == 1


def test_dimensionless_self_normalized_sharpness_and_color_direction_generalizes() -> None:
    # 1) Lifted-black 16-235 / no-outline / drop-shadow white cues (p05 > 15) in HDR dark scenes
    lifted_prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.30, bh=0.40, count=60)],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=235.0,
        med_p05=18.0,
        med_con=217.0,
        med_grad95=720.0,
        med_fg_bgr=np.array([234.0, 235.0, 235.0], dtype=np.float32),
        med_v_p95=235.0,
    )
    lifted_dark_cue = _make_feat(
        "抬黑无描边暗场",
        0.36,
        0.64,
        0.10,
        0.50,
        p95=168.0,
        p05=24.0,
        grad95=360.0,
        fg_bgr=(166.0, 167.0, 168.0),
        sample_bgr=(24.0, 24.0, 24.0),
        match_ratio=0.0,
    )
    assert lifted_prof.matches_box(lifted_dark_cue) is True

    # 2) Bilingual HDR dark scene: white CN top band + yellow/orange EN bottom band
    bilingual_hdr_prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[
            VerticalBand(
                cy=0.30,
                bh=0.40,
                count=80,
                polarity="light",
                med_p95=235.0,
                med_p05=18.0,
                med_v_p95=235.0,
                med_con=217.0,
                med_grad95=720.0,
                med_fg_bgr=np.array([234.0, 235.0, 235.0], dtype=np.float32),
            ),
            VerticalBand(
                cy=0.76,
                bh=0.36,
                count=80,
                polarity="light",
                med_p95=175.0,
                med_p05=5.0,
                med_v_p95=235.0,
                med_con=170.0,
                med_grad95=520.0,
                med_fg_bgr=np.array([10.0, 165.0, 235.0], dtype=np.float32),
            ),
        ],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=235.0,
        med_p05=18.0,
        med_con=217.0,
        med_grad95=720.0,
        med_fg_bgr=np.array([234.0, 235.0, 235.0], dtype=np.float32),
        med_v_p95=235.0,
    )
    band0_dimmed_white = _make_feat(
        "暗场白色中文",
        0.36,
        0.64,
        0.10,
        0.50,
        p95=167.0,
        p05=18.0,
        grad95=410.0,
        fg_bgr=(166.0, 167.0, 168.0),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    band1_dimmed_yellow = _make_feat(
        "Dimmed yellow line",
        0.30,
        0.70,
        0.58,
        0.94,
        p95=110.0,
        p05=4.0,
        grad95=285.0,
        fg_bgr=(6.5, 107.2, 152.8),
        sample_bgr=(10.0, 10.0, 10.0),
        match_ratio=0.0,
    )
    assert bilingual_hdr_prof.matches_box(band0_dimmed_white) is True
    assert bilingual_hdr_prof.matches_box(band1_dimmed_yellow) is True

    # Deep orange track also survives HDR scaling
    orange_prof = SubtitleProfile(
        role=RoiRole.MAIN,
        bands=[VerticalBand(cy=0.76, bh=0.36, count=80)],
        align_mode="center",
        align_anchor=0.50,
        align_tol=0.09,
        polarity="light",
        med_p95=150.0,
        med_p05=3.0,
        med_con=147.0,
        med_grad95=450.0,
        med_fg_bgr=np.array([0.0, 128.0, 255.0], dtype=np.float32),
        med_v_p95=255.0,
    )
    dimmed_deep_orange = _make_feat(
        "Dimmed orange line",
        0.30,
        0.70,
        0.58,
        0.94,
        p95=98.0,
        p05=2.0,
        grad95=250.0,
        fg_bgr=(0.0, 83.0, 166.0),
        sample_bgr=(8.0, 8.0, 8.0),
        match_ratio=0.0,
    )
    assert orange_prof.matches_box(dimmed_deep_orange) is True

    # Distractors in Band 1 (yellow/orange track)
    white_noise_in_yellow = _make_feat(
        "WHITE NOISE",
        0.30,
        0.70,
        0.58,
        0.94,
        p95=125.0,
        p05=0.0,
        grad95=380.0,
        fg_bgr=(125.0, 125.0, 125.0),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    blue_sign_in_yellow = _make_feat(
        "BLUE SIGN",
        0.30,
        0.70,
        0.58,
        0.94,
        p95=115.0,
        p05=35.0,
        grad95=220.0,
        fg_bgr=(210.0, 110.0, 40.0),
        sample_bgr=(210.0, 110.0, 40.0),
        match_ratio=0.0,
    )
    blurry_dimmed_yellow = _make_feat(
        "Blurry yellow",
        0.30,
        0.70,
        0.58,
        0.94,
        p95=110.0,
        p05=4.0,
        grad95=140.0,
        fg_bgr=(6.5, 107.2, 152.8),
        sample_bgr=(10.0, 10.0, 10.0),
        match_ratio=0.0,
    )
    assert bilingual_hdr_prof.matches_box(white_noise_in_yellow) is False
    assert bilingual_hdr_prof.matches_box(blue_sign_in_yellow) is False
    assert bilingual_hdr_prof.matches_box(blurry_dimmed_yellow) is False

    # Distractors in Band 0 (white track)
    colored_sign_in_white = _make_feat(
        "EXIT",
        0.36,
        0.64,
        0.10,
        0.50,
        p95=167.0,
        p05=0.0,
        grad95=591.4,
        fg_bgr=(90.0, 140.0, 210.0),
        sample_bgr=(90.0, 140.0, 210.0),
        match_ratio=0.0,
    )
    low_contrast_haze_in_white = _make_feat(
        "HAZY",
        0.36,
        0.64,
        0.10,
        0.50,
        p95=170.0,
        p05=55.0,
        grad95=360.0,
        fg_bgr=(169.0, 170.0, 170.0),
        sample_bgr=(55.0, 55.0, 55.0),
        match_ratio=0.0,
    )
    blurry_white_in_white = _make_feat(
        "BLURRY",
        0.36,
        0.64,
        0.10,
        0.50,
        p95=167.0,
        p05=0.0,
        grad95=240.0,
        fg_bgr=(167.0, 167.0, 167.0),
        sample_bgr=(20.0, 20.0, 20.0),
        match_ratio=0.0,
    )
    assert bilingual_hdr_prof.matches_box(colored_sign_in_white) is False
    assert bilingual_hdr_prof.matches_box(low_contrast_haze_in_white) is False
    assert bilingual_hdr_prof.matches_box(blurry_white_in_white) is False

    # 3) Co-occurring lower-luma crisp orange/yellow Line 2 discovery when primary HDR white is clipped to 255
    cooccur_frames: list[list[BoxFeature]] = []
    for i in range(10):
        cooccur_frames.append(
            [
                _make_feat(
                    f"第{i}句亮白中文字幕",
                    0.28,
                    0.72,
                    0.12,
                    0.46,
                    p95=255.0,
                    p05=0.0,
                    grad95=855.0,
                    fg_bgr=(255.0, 255.0, 255.0),
                ),
                _make_feat(
                    f"Orange English line {i}",
                    0.24,
                    0.76,
                    0.56,
                    0.86,
                    p95=150.0,
                    p05=10.0,
                    grad95=310.0,
                    fg_bgr=(10.0, 155.0, 235.0),
                ),
            ]
        )
    # Inject a blurry low-contrast orange distractor at an extra band height -> must NOT form a 3rd band
    for i in range(6):
        cooccur_frames[i].append(
            _make_feat(
                f"BLUR SIGN {i}",
                0.35,
                0.65,
                0.01,
                0.10,
                p95=150.0,
                p05=10.0,
                grad95=150.0,
                fg_bgr=(10.0, 155.0, 235.0),
            )
        )
    fitted = fit_subtitle_profile(RoiRole.MAIN, cooccur_frames)
    assert fitted is not None
    assert len(fitted.bands) == 2
    assert abs(fitted.bands[0].cy - 0.29) <= 0.03
    assert abs(fitted.bands[1].cy - 0.71) <= 0.03


def test_10fps_hash_repeat_threshold_and_slow_velocity_prediction() -> None:
    # 1) _collect_distinct_hash_samples(..., min_repeat_hits=3) prioritizes >=3-hit stable cues
    #    over 2-hit transient flashes once >=64 stable repeated hashes exist.
    boxes_pool: list[DetBox] = []
    stable_hashes = {_distinct_edge_hash(1000 + i) for i in range(64)}
    flash_hashes = {_distinct_edge_hash(2000 + i) for i in range(64)}
    for h in sorted(stable_hashes):
        for _ in range(3):
            boxes_pool.append(_make_det(0.35, 0.65, 0.2, 0.5, edge_hash=h))
    for h in sorted(flash_hashes):
        for _ in range(2):
            boxes_pool.append(_make_det(0.35, 0.65, 0.2, 0.5, edge_hash=h))

    sampled_10 = _collect_distinct_hash_samples(
        boxes_pool, max_per_hash=2, max_unique=256, min_repeat_hits=3
    )
    sampled_hashes_10 = {b.visual.edge_hash for b in sampled_10}
    assert sampled_hashes_10 == stable_hashes
    assert sampled_hashes_10.isdisjoint(flash_hashes)

    # 2) Dim 1 at 10 fps: slow velocity prediction (0.004/frame >= 0.0025) preserves track direction
    #    past a slightly closer backward decoy, allowing the full slow drift to be dropped.
    ts = [round(0.1 * i, 1) for i in range(10)]
    h_drift = _distinct_edge_hash(3001)
    h_decoy = _distinct_edge_hash(3002)
    frames: list[list[DetBox]] = []
    for i in range(10):
        cx = 0.200 + 0.004 * i
        row = [_make_det(cx - 0.04, cx + 0.04, 0.15, 0.35, edge_hash=h_drift)]
        if i == 2:
            # Decoy closer in Euclidean distance to prev (0.204 - 0.0032 = 0.2008),
            # but opposite velocity direction -> predicted track continues to 0.208
            dcx = 0.2008
            row.append(_make_det(dcx - 0.04, dcx + 0.04, 0.15, 0.35, edge_hash=h_decoy))
        frames.append(row)

    out = filter_moving_scene_boxes(frames, ts)
    for f_idx, kept in enumerate(out):
        kept_hashes = {b.visual.edge_hash for b in kept}
        assert h_drift not in kept_hashes, f"Frame {f_idx} failed to drop slow 10fps drift"


def test_dim1_tracks_fast_vertical_scroll_with_roi_edge_clipping() -> None:
    # Fast vertically scrolling credit column at 10 fps (dy ~ -0.34/frame) entering from y2=1.0
    # and exiting at y1=0.0 alongside a stationary centered dialogue cue.
    ts = [round(0.1 * i, 1) for i in range(6)]
    scroll_boxes = [
        _make_det(0.166, 0.237, 0.705, 1.000, edge_hash=_distinct_edge_hash(4000)),
        _make_det(0.166, 0.237, 0.348, 0.969, edge_hash=_distinct_edge_hash(4001)),
        _make_det(0.165, 0.237, 0.008, 0.629, edge_hash=_distinct_edge_hash(4002)),
        _make_det(0.167, 0.234, 0.000, 0.189, edge_hash=_distinct_edge_hash(4003)),
    ]
    h_sub = _distinct_edge_hash(4010)
    frames: list[list[DetBox]] = []
    for i in range(6):
        row = [_make_det(0.36, 0.64, 0.20, 0.70, edge_hash=h_sub)]
        if i < len(scroll_boxes):
            row.append(scroll_boxes[i])
        frames.append(row)

    out = filter_moving_scene_boxes(frames, ts)
    for i in range(6):
        kept_hashes = {b.visual.edge_hash for b in out[i]}
        assert kept_hashes == {h_sub}, f"Unexpected boxes at frame {i}: {kept_hashes}"


def test_visual_alignment_learning_prioritizes_multiframe_cues_over_singletons() -> None:
    # 1) 10 multi-frame centered dialogue cues (>=3 frames each at 10fps) mixed with
    #    30 off-center 1-frame credit/noise singletons must stay align_mode=="center".
    frames: list[list[DetBox]] = []
    for i in range(10):
        w = 0.14 + 0.02 * (i % 5)
        h = _distinct_edge_hash(5000 + i)
        for _ in range(3):
            frames.append(
                [
                    _make_det(
                        0.50 - 0.5 * w,
                        0.50 + 0.5 * w,
                        0.32,
                        0.68,
                        edge_hash=h,
                        p95=215.0,
                        p05=0.0,
                        grad95=680.0,
                    )
                ]
            )
    for j in range(30):
        h_s = _distinct_edge_hash(5100 + j)
        cx = 0.16 if (j % 2 == 0) else 0.84
        frames.append(
            [
                _make_det(
                    cx - 0.06,
                    cx + 0.06,
                    0.32,
                    0.68,
                    edge_hash=h_s,
                    p95=215.0,
                    p05=0.0,
                    grad95=680.0,
                )
            ]
        )
    ts_10 = [round(0.1 * k, 1) for k in range(len(frames))]
    prof = fit_visual_subtitle_profile(RoiRole.MAIN, frames, timestamps=ts_10)
    assert prof is not None
    assert prof.align_mode == "center"
    assert abs(prof.align_anchor - 0.50) <= 0.03
    assert prof.align_tol <= 0.12

    # 2) Fallback: when all cues are single-frame (fewer than 6 repeated keys),
    #    alignment learning still succeeds from all observed extents.
    sparse_frames: list[list[DetBox]] = []
    for i in range(8):
        w = 0.14 + 0.02 * (i % 4)
        sparse_frames.append(
            [
                _make_det(
                    0.50 - 0.5 * w,
                    0.50 + 0.5 * w,
                    0.32,
                    0.68,
                    edge_hash=_distinct_edge_hash(5200 + i),
                    p95=215.0,
                    p05=0.0,
                    grad95=680.0,
                )
            ]
        )
    ts_5 = [round(0.2 * k, 1) for k in range(len(sparse_frames))]
    sparse_prof = fit_visual_subtitle_profile(RoiRole.MAIN, sparse_frames, timestamps=ts_5)
    assert sparse_prof is not None
    assert sparse_prof.align_mode == "center"
