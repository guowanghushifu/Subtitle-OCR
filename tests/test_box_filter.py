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
