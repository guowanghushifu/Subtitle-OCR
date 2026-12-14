"""Unit tests for visual stroke continuity, segmentation, and 1D changepoint refinement."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core.box_filter import DetBox, BoxVisualStats, build_det_box, extract_box_visual_stats
from subtitle_ocr.core.visual_tracker import (
    VisualFrameRecord,
    _sample_interior_timestamps,
    build_stroke_template,
    compute_visual_continuity,
    compute_window_gradients,
    extract_compact_gradients,
    is_vertically_scrolling_event,
    refine_boundary_changepoint,
    score_gradients_against_template,
    score_window_against_template,
    segment_visual_events,
)
from subtitle_ocr.models import RoiRole

_FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def _load_font(size: int = 38) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _render_roi_with_text(
    lines: list[tuple[str, int, tuple[int, int, int], tuple[int, int, int] | None]],
    bg_fn: np.ndarray | None = None,
    width: int = 1024,
    height: int = 160,
    font_size: int = 36,
) -> tuple[np.ndarray, dict[int, list[DetBox]], np.ndarray]:
    """Render an ROI frame with explicit per-band DetBoxes and a synthetic DB prob map."""
    if bg_fn is not None:
        base = bg_fn.copy()
    else:
        base = np.full((height, width, 3), 24, dtype=np.uint8)

    pil = Image.fromarray(base[:, :, ::-1], mode="RGB")
    draw = ImageDraw.Draw(pil)
    font = _load_font(font_size)

    raw_boxes: list[tuple[int, np.ndarray]] = []
    prob_full = np.zeros((height, width), dtype=np.uint8)
    for band_idx, (txt, y_top, fill_rgb, occlusion_box_rgb) in enumerate(lines):
        if occlusion_box_rgb is not None:
            # Smooth bright occlusion covering the secondary band
            draw.rectangle((220, y_top - 4, width - 220, y_top + 48), fill=occlusion_box_rgb)
            continue
        if not txt:
            continue
        bb = draw.textbbox((0, 0), txt, font=font, stroke_width=2)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        x = (width - tw) // 2
        draw.text(
            (x, y_top),
            txt,
            font=font,
            fill=fill_rgb,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
        px1 = max(0.0, float(x - 4))
        py1 = max(0.0, float(y_top - 2))
        px2 = min(float(width), float(x + tw + 4))
        py2 = min(float(height), float(y_top + th + 6))
        quad = np.array(
            [[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float32
        )
        raw_boxes.append((band_idx, quad))
        cv2.rectangle(
            prob_full,
            (int(px1), int(py1)),
            (int(px2), int(py2)),
            235,
            thickness=-1,
        )

    img_bgr = np.asarray(pil)[:, :, ::-1].copy()
    band_boxes: dict[int, list[DetBox]] = {}
    for band_idx, quad in raw_boxes:
        vis = extract_box_visual_stats(
            img_bgr,
            float(quad[0, 0]),
            float(quad[0, 1]),
            float(quad[2, 0]),
            float(quad[2, 1]),
        )
        db = build_det_box(quad, roi_width=width, roi_height=height, visual=vis)
        assert db is not None
        band_boxes.setdefault(band_idx, []).append(db)

    prob_u8 = cv2.resize(prob_full, (192, 32), interpolation=cv2.INTER_AREA)
    return img_bgr, band_boxes, prob_u8


def test_extract_compact_gradients_shapes_dtypes_and_empty() -> None:
    empty_gx, empty_gy = extract_compact_gradients(np.zeros((0, 0, 3), dtype=np.uint8))
    assert empty_gx.shape == (48, 384)
    assert empty_gy.shape == (48, 384)
    assert empty_gx.dtype == np.int8 and empty_gy.dtype == np.int8
    assert int(empty_gx.max()) == 0 and int(empty_gy.max()) == 0

    flat = np.full((160, 1024, 3), 90, dtype=np.uint8)
    fgx, fgy = extract_compact_gradients(flat)
    assert int(np.max(np.abs(fgx))) == 0 and int(np.max(np.abs(fgy))) == 0

    img_u8, _, _ = _render_roi_with_text([("你好世界", 50, (255, 255, 255), None)])
    gx_u8, gy_u8 = extract_compact_gradients(img_u8)
    assert gx_u8.shape == (48, 384) and gx_u8.dtype == np.int8
    assert gy_u8.shape == (48, 384) and gy_u8.dtype == np.int8
    assert int(np.max(np.abs(gx_u8))) > 20

    img_f32 = img_u8.astype(np.float32) / 255.0
    gx_f32, gy_f32 = extract_compact_gradients(img_f32)
    assert np.allclose(gx_u8.astype(np.float32), gx_f32.astype(np.float32), atol=1.0)
    assert np.allclose(gy_u8.astype(np.float32), gy_f32.astype(np.float32), atol=1.0)


def test_visual_continuity_survives_moving_bg_and_hard_scene_cut() -> None:
    width, height = 1024, 160
    yy, xx = np.mgrid[0:height, 0:width]
    records: list[VisualFrameRecord] = []

    for i in range(6):
        if i < 3:
            # Dark panning stripes
            stripe = (((xx + i * 28) // 24) % 2) == 0
            bg = np.where(stripe[..., None], np.uint8(95), np.uint8(25))
            bg = np.repeat(bg, 3, axis=2)
        else:
            # Hard cut to bright sunlit panning scene
            stripe = (((xx + i * 35) // 32) % 2) == 0
            bg = np.where(
                stripe[..., None],
                np.array([175, 190, 200], dtype=np.uint8),
                np.array([110, 125, 140], dtype=np.uint8),
            )
        img_bgr, band_boxes, prob_u8 = _render_roi_with_text(
            [("哪个是减盐的酱油啊", 54, (255, 255, 255), None)],
            bg_fn=bg,
            width=width,
            height=height,
        )
        gx, gy = extract_compact_gradients(img_bgr)
        records.append(
            VisualFrameRecord(
                frame_idx=i,
                timestamp_sec=0.2 * i,
                det_prob_map=prob_u8,
                grad_x=gx,
                grad_y=gy,
                band_boxes=band_boxes,
            )
        )

    # Specifically verify across the hard cut (frame 2 -> frame 3)
    cut_cont = compute_visual_continuity(records[2], records[3])
    assert cut_cont.same_cue is True
    assert cut_cont.stroke_grad_cos >= 0.60

    events = segment_visual_events(RoiRole.MAIN, records, sample_fps=5.0, video_duration_sec=2.0)
    assert len(events) == 1
    assert len(events[0].timestamps) == 6


def test_bilingual_transient_occlusion_bridges_while_new_line_splits() -> None:
    # 1) Bilingual CN + EN where frame 2 has EN washed out by bright smooth occlusion -> 1 event
    occ_records: list[VisualFrameRecord] = []
    for i in range(5):
        if i == 2:
            lines = [
                ("不是这个词", 22, (255, 255, 255), None),
                ("", 90, (255, 210, 60), (235, 235, 235)),
            ]
        else:
            lines = [
                ("不是这个词", 22, (255, 255, 255), None),
                ("That's not the line.", 90, (255, 210, 60), None),
            ]
        img_bgr, band_boxes, prob_u8 = _render_roi_with_text(lines, font_size=32)
        gx, gy = extract_compact_gradients(img_bgr)
        occ_records.append(
            VisualFrameRecord(
                frame_idx=i,
                timestamp_sec=0.2 * i,
                det_prob_map=prob_u8,
                grad_x=gx,
                grad_y=gy,
                band_boxes=band_boxes,
            )
        )

    cont_drop = compute_visual_continuity(occ_records[1], occ_records[2])
    assert cont_drop.same_cue is True
    cont_recover = compute_visual_continuity(occ_records[2], occ_records[3])
    assert cont_recover.same_cue is True

    occ_events = segment_visual_events(RoiRole.MAIN, occ_records, sample_fps=5.0)
    assert len(occ_events) == 1
    assert len(occ_events[0].timestamps) == 5

    # 2) Same primary band, but secondary band receives DIFFERENT unboxed high-gradient strokes -> splits!
    img_prev, bb_prev, pm_prev = _render_roi_with_text(
        [
            ("第一行保持不变", 22, (255, 255, 255), None),
            ("Original second line here", 90, (255, 210, 60), None),
        ],
        font_size=32,
    )
    gx_prev, gy_prev = extract_compact_gradients(img_prev)
    rec_prev = VisualFrameRecord(0, 0.0, pm_prev, gx_prev, gy_prev, bb_prev)

    img_diff_en, _, pm_diff_en = _render_roi_with_text(
        [
            ("第一行保持不变", 22, (255, 255, 255), None),
            ("Completely different second text", 90, (255, 210, 60), None),
        ],
        font_size=32,
    )
    gx_diff, gy_diff = extract_compact_gradients(img_diff_en)
    # Simulate secondary band missing from band_boxes while its new strokes appear in image
    rec_diff_unboxed = VisualFrameRecord(
        1, 0.2, pm_diff_en, gx_diff, gy_diff, {0: bb_prev[0]}
    )
    cont_diff = compute_visual_continuity(rec_prev, rec_diff_unboxed)
    assert cont_diff.same_cue is False
    assert cont_diff.stroke_grad_cos < 0.45

    # 3) Missing-gradient fallback (slices is None): low miss_prob -> True, high miss_prob >= 0.25 -> False
    pm_low = pm_prev.copy()
    pm_low[16:, :] = 0  # secondary band area has zero prob activation
    rec_nograd_low = VisualFrameRecord(2, 0.4, pm_low, None, None, {0: bb_prev[0]})
    assert compute_visual_continuity(rec_prev, rec_nograd_low).same_cue is True

    pm_high = pm_prev.copy()
    pm_high[16:, :] = 220  # secondary band area strongly activated (>= 0.25)
    rec_nograd_high = VisualFrameRecord(3, 0.6, pm_high, None, None, {0: bb_prev[0]})
    assert compute_visual_continuity(rec_prev, rec_nograd_high).same_cue is False


def test_seamless_zero_gap_switch_and_one_frame_dropout_bridging() -> None:
    # Seamless 0-gap dialogue switch at frame 4
    switch_records: list[VisualFrameRecord] = []
    for i in range(8):
        txt = "今天天气不错" if i < 4 else "前面有家咖啡店"
        img_bgr, bb, pm = _render_roi_with_text([(txt, 54, (255, 255, 255), None)])
        gx, gy = extract_compact_gradients(img_bgr)
        switch_records.append(VisualFrameRecord(i, 0.2 * i, pm, gx, gy, bb))

    sw_events = segment_visual_events(RoiRole.MAIN, switch_records, sample_fps=5.0, video_duration_sec=2.0)
    assert len(sw_events) == 2
    assert sw_events[0].abut_next is True
    assert sw_events[1].abut_prev is True
    assert sw_events[0].next_diff_t == sw_events[1].first_seen_t
    assert sw_events[1].prev_diff_t == sw_events[0].last_seen_t

    # 1-frame empty Det dropout at frame 2 (t=0.4) at 5fps (max_gap=0.42s) -> bridged!
    empty_pm = np.zeros((32, 192), dtype=np.uint8)
    dropout_1 = [
        switch_records[0],
        switch_records[1],
        VisualFrameRecord(2, 0.4, empty_pm, None, None, {}),
        VisualFrameRecord(3, 0.6, switch_records[2].det_prob_map, switch_records[2].grad_x, switch_records[2].grad_y, switch_records[2].band_boxes),
        VisualFrameRecord(4, 0.8, switch_records[3].det_prob_map, switch_records[3].grad_x, switch_records[3].grad_y, switch_records[3].band_boxes),
    ]
    bridged_events = segment_visual_events(RoiRole.MAIN, dropout_1, sample_fps=5.0)
    assert len(bridged_events) == 1
    assert bridged_events[0].frame_indices == [0, 1, 3, 4]
    assert bridged_events[0].interior_timestamps == [0.2, 0.6]

    # 2-frame gap (0.60s > max_gap=0.42s) -> NOT bridged
    dropout_2 = [
        switch_records[0],
        switch_records[1],
        VisualFrameRecord(2, 0.4, empty_pm, None, None, {}),
        VisualFrameRecord(3, 0.6, empty_pm, None, None, {}),
        VisualFrameRecord(4, 0.8, switch_records[2].det_prob_map, switch_records[2].grad_x, switch_records[2].grad_y, switch_records[2].band_boxes),
        VisualFrameRecord(5, 1.0, switch_records[3].det_prob_map, switch_records[3].grad_x, switch_records[3].grad_y, switch_records[3].band_boxes),
    ]
    unbridged = segment_visual_events(RoiRole.MAIN, dropout_2, sample_fps=5.0)
    assert len(unbridged) == 2


def test_1d_changepoint_refinement_non_monotonic_noise_and_ambiguous_flag() -> None:
    # Render Cue A ("哪个是减盐的酱油啊") and Cue B ("前面有家咖啡店")
    img_a, bb_a, _ = _render_roi_with_text([("哪个是减盐的酱油啊", 54, (255, 255, 255), None)])
    img_b, bb_b, _ = _render_roi_with_text([("前面有家咖啡店", 54, (255, 255, 255), None)])
    img_blank = np.full((160, 1024, 3), 24, dtype=np.uint8)
    # Non-monotonic partial occlusion on Cue A (dims middle half)
    img_a_noisy = img_a.copy()
    img_a_noisy[:, 380:520] = 90

    tmpl_a = build_stroke_template([img_a, img_a, img_a], bb_a[0])
    tmpl_b = build_stroke_template([img_b, img_b, img_b], bb_b[0])
    assert tmpl_a is not None and tmpl_b is not None

    # 1) Disappear window with non-monotonic dip at 227.81 -> must converge to 227.89!
    disappear_win = [
        (227.73, img_a),
        (227.77, img_a),
        (227.81, img_a_noisy),  # non-monotonic tail dip!
        (227.85, img_a),
        (227.89, img_blank),
        (227.93, img_blank),
    ]
    s_dis = score_window_against_template(disappear_win, tmpl_a)
    assert float(s_dis[0]) > 0.90 and float(s_dis[3]) > 0.90
    assert float(s_dis[4]) < 0.15 and float(s_dis[5]) < 0.15
    b_ts_dis, margin_dis = refine_boundary_changepoint(
        [t for t, _ in disappear_win], s_dis, None, mode="disappear", thresh=0.52
    )
    assert abs(b_ts_dis - 227.89) < 1e-6
    assert margin_dis >= 0.45

    # 2) Appear window (Blank -> Cue B)
    appear_win = [
        (1.92, img_blank),
        (1.96, img_blank),
        (2.00, img_b),
        (2.04, img_b),
        (2.08, img_b),
    ]
    s_app = score_window_against_template(appear_win, tmpl_b)
    b_ts_app, margin_app = refine_boundary_changepoint(
        [t for t, _ in appear_win], None, s_app, mode="appear", thresh=0.52
    )
    assert abs(b_ts_app - 2.00) < 1e-6
    assert margin_app >= 0.50

    # 3) Switch window (Cue A -> Cue B at 3.00)
    switch_win = [
        (2.92, img_a),
        (2.96, img_a),
        (3.00, img_b),
        (3.04, img_b),
    ]
    s_sw_a = score_window_against_template(switch_win, tmpl_a)
    s_sw_b = score_window_against_template(switch_win, tmpl_b)
    b_ts_sw, margin_sw = refine_boundary_changepoint(
        [t for t, _ in switch_win], s_sw_a, s_sw_b, mode="switch", thresh=0.52
    )
    assert abs(b_ts_sw - 3.00) < 1e-6
    assert margin_sw >= 0.50

    # 4) Low-contrast single-digit switch ("第1集" vs "第2集") -> margin < 0.15 flagged!
    ts_low = [10.00, 10.04, 10.08, 10.12]
    s_low_a = np.array([0.94, 0.94, 0.85, 0.85], dtype=np.float32)
    s_low_b = np.array([0.85, 0.85, 0.94, 0.94], dtype=np.float32)
    b_ts_low, margin_low = refine_boundary_changepoint(
        ts_low, s_low_a, s_low_b, mode="switch", thresh=0.52
    )
    assert abs(b_ts_low - 10.08) < 1e-6
    assert margin_low < 0.15

    # 5) Edge guards: k* = 0 for all-active appear, k* = N for all-active disappear
    ts_edge = [0.00, 0.04, 0.08]
    s_high = np.array([0.96, 0.97, 0.95], dtype=np.float32)
    b_edge_app, m_edge_app = refine_boundary_changepoint(ts_edge, None, s_high, mode="appear")
    assert b_edge_app == 0.00 and m_edge_app > 0.30
    b_edge_dis, m_edge_dis = refine_boundary_changepoint(ts_edge, s_high, None, mode="disappear")
    assert b_edge_dis == 0.08 and m_edge_dis > 0.30


def test_bilingual_companion_band_moving_background_preserves_continuity() -> None:
    # Band 0 (CN) intact; thin Band 1 (EN) has bright moving texture lowering stroke_grad_cos
    bg_moving = np.full((160, 1024, 3), 24, dtype=np.uint8)
    bg_moving[92:136, 180:840:16] = (175, 185, 195)

    lines = [
        ("还是能打破动量守恒", 24, (255, 255, 255), None),
        ("or violate momentum conservation.", 96, (30, 165, 230), None),
    ]
    img0, bb0, pm0 = _render_roi_with_text(lines, font_size=30)
    gx0, gy0 = extract_compact_gradients(img0)
    rec0 = VisualFrameRecord(0, 0.0, pm0, gx0, gy0, bb0)

    # Render frame 1 with bright moving stripes over Band 1 while reusing same text & prob map
    img1, _, _ = _render_roi_with_text(lines, bg_fn=bg_moving, font_size=30)
    gx1, gy1 = extract_compact_gradients(img1)
    rec1 = VisualFrameRecord(1, 0.2, pm0.copy(), gx1, gy1, bb0)

    cont_same = compute_visual_continuity(rec0, rec1)
    assert cont_same.per_band[0]["stroke_grad_cos"] >= 0.75
    assert cont_same.per_band[1]["det_iou"] >= 0.85
    assert cont_same.same_cue is True

    # True dialogue switch changes Band 0 + Band 1 text -> must split!
    img2, bb2, pm2 = _render_roi_with_text(
        [
            ("但后来想到尼古拉", 24, (255, 255, 255), None),
            ("Short reply.", 96, (30, 165, 230), None),
        ],
        font_size=30,
    )
    gx2, gy2 = extract_compact_gradients(img2)
    rec2 = VisualFrameRecord(2, 0.4, pm2, gx2, gy2, bb2)
    assert compute_visual_continuity(rec1, rec2).same_cue is False


def test_precomputed_window_gradients_exact_parity_with_score_window() -> None:
    img_a, bb_a, _ = _render_roi_with_text([("哪个是减盐的酱油啊", 54, (255, 255, 255), None)])
    img_b, bb_b, _ = _render_roi_with_text([("前面有家咖啡店", 54, (255, 255, 255), None)])
    img_blank = np.full((160, 1024, 3), 24, dtype=np.uint8)
    img_empty = np.zeros((0, 0, 3), dtype=np.uint8)

    tmpl_a = build_stroke_template([img_a, img_a, img_a], bb_a[0])
    tmpl_b = build_stroke_template([img_b, img_b, img_b], bb_b[0])
    assert tmpl_a is not None and tmpl_b is not None

    win = [
        (0.00, img_blank),
        (0.04, img_a),
        (0.08, img_empty),
        (0.12, img_b),
        (0.16, img_blank),
    ]
    grads = compute_window_gradients(win, grad_size=tmpl_a[0].shape[:2])
    assert grads[2] is None

    pre_a = score_gradients_against_template(grads, tmpl_a)
    pre_b = score_gradients_against_template(grads, tmpl_b)
    ref_a = score_window_against_template(win, tmpl_a)
    ref_b = score_window_against_template(win, tmpl_b)
    assert np.array_equal(pre_a, ref_a)
    assert np.array_equal(pre_b, ref_b)
    assert np.array_equal(
        score_gradients_against_template(grads, None),
        score_window_against_template(win, None),
    )


def test_visual_continuity_asymmetric_and_clutter_jitter_guards() -> None:
    width, height = 1024, 160
    # 1) Asymmetric band dropout + textured background gently dipping shared cos into [0.68, 0.80)
    lines_both = [
        ("第一行保持稳定显示", 22, (255, 255, 255), None),
        ("Second line.", 92, (255, 210, 60), None),
    ]
    img0, bb0, pm0 = _render_roi_with_text(lines_both, font_size=30)
    gx0, gy0 = extract_compact_gradients(img0)
    rec0 = VisualFrameRecord(0, 0.0, pm0, gx0, gy0, bb0)

    # Render frame 1 with Band 1 smoothly washed out and light vertical texture behind Band 0
    bg_tex = np.full((height, width, 3), 24, dtype=np.uint8)
    for x in range(280, 740, 12):
        bg_tex[16:74, x : x + 4] = (155, 160, 165)
    lines_drop_b1 = [
        ("第一行保持稳定显示", 22, (255, 255, 255), None),
        ("", 92, (255, 210, 60), (235, 235, 235)),
    ]
    img1, _, _ = _render_roi_with_text(lines_drop_b1, bg_fn=bg_tex, font_size=30)
    gx1, gy1 = extract_compact_gradients(img1)
    pm1 = pm0.copy()
    pm1[18:, :] = 0
    rec1 = VisualFrameRecord(1, 0.2, pm1, gx1, gy1, {0: bb0[0]})

    cont_asym = compute_visual_continuity(rec0, rec1)
    assert float(cont_asym.per_band[0]["det_iou"]) >= 0.85
    assert float(cont_asym.per_band[0]["span_iou"]) >= 0.85
    assert 0.68 <= float(cont_asym.per_band[0]["stroke_grad_cos"]) < 0.80
    assert cont_asym.same_cue is True

    # Real text change while Band 1 is missing must STILL split
    img_sw, bb_sw, pm_sw = _render_roi_with_text(
        [("换一句完全不同短语", 22, (255, 255, 255), None)], font_size=30
    )
    gx_sw, gy_sw = extract_compact_gradients(img_sw)
    rec_sw = VisualFrameRecord(2, 0.4, pm_sw, gx_sw, gy_sw, bb_sw)
    assert compute_visual_continuity(rec0, rec_sw).same_cue is False

    # 2) Bilingual anchored band (Band 1) rescues companion band (Band 0) with box jitter + >=0.48 cos
    lines_short = [
        ("走", 22, (255, 255, 255), None),
        ("Let's go.", 92, (255, 255, 255), None),
    ]
    img_a, bb_a, pm_a = _render_roi_with_text(lines_short, font_size=34)
    gx_a, gy_a = extract_compact_gradients(img_a)
    rec_a = VisualFrameRecord(3, 0.6, pm_a, gx_a, gy_a, bb_a)

    # Expand Band 0 left slightly (~22% -> span_iou ~0.78-0.82, det_iou ~0.74-0.80) + mild clutter
    orig_b0 = bb_a[0][0]
    w0 = orig_b0.x2 * width - orig_b0.x1 * width
    jit_x1 = max(0.0, orig_b0.x1 * width - 0.22 * w0)
    jit_quad = np.array(
        [
            [jit_x1, orig_b0.y1 * height],
            [orig_b0.x2 * width, orig_b0.y1 * height],
            [orig_b0.x2 * width, orig_b0.y2 * height],
            [jit_x1, orig_b0.y2 * height],
        ],
        dtype=np.float32,
    )
    jit_vis = extract_box_visual_stats(
        img_a, jit_quad[0, 0], jit_quad[0, 1], jit_quad[2, 0], jit_quad[2, 1]
    )
    jit_db = build_det_box(jit_quad, roi_width=width, roi_height=height, visual=jit_vis)
    assert jit_db is not None
    pm_b = pm_a.copy()
    cv2.rectangle(
        pm_b,
        (int(jit_db.x1 * 192), int(jit_db.y1 * 32)),
        (int(jit_db.x2 * 192), int(jit_db.y2 * 32)),
        235,
        thickness=-1,
    )
    bg_jitter = np.full((height, width, 3), 24, dtype=np.uint8)
    for x in range(int(jit_x1), int(orig_b0.x1 * width) - 2, 6):
        cv2.line(bg_jitter, (x, 18), (x, 66), (130, 135, 140), 2)
    img_b, _, _ = _render_roi_with_text(lines_short, bg_fn=bg_jitter, font_size=34)
    gx_b, gy_b = extract_compact_gradients(img_b)
    rec_b = VisualFrameRecord(4, 0.8, pm_b, gx_b, gy_b, {0: [jit_db], 1: bb_a[1]})

    cont_jit = compute_visual_continuity(rec_a, rec_b)
    assert cont_jit.per_band[1]["stroke_grad_cos"] >= 0.75
    assert 0.68 <= float(cont_jit.per_band[0]["det_iou"]) < 0.82
    assert 0.75 <= float(cont_jit.per_band[0]["span_iou"]) < 0.88
    assert float(cont_jit.per_band[0]["stroke_grad_cos"]) >= 0.48
    assert cont_jit.same_cue is True

    # Different short companion text ("停") with same jittered box must NOT be rescued when cos < 0.48
    img_c, _, _ = _render_roi_with_text(
        [("停", 22, (255, 255, 255), None), ("Let's go.", 92, (255, 255, 255), None)],
        font_size=34,
    )
    gx_c, gy_c = extract_compact_gradients(img_c)
    rec_c = VisualFrameRecord(5, 1.0, pm_b, gx_c, gy_c, {0: [jit_db], 1: bb_a[1]})
    cont_diff_jit = compute_visual_continuity(rec_a, rec_c)
    assert float(cont_diff_jit.per_band[0]["stroke_grad_cos"]) < 0.48
    assert cont_diff_jit.same_cue is False


def test_is_vertically_scrolling_event_catches_credits_preserves_stationary_and_overlaid() -> None:
    def _draw(img: np.ndarray, text: str, x: int, y: int, fg: tuple[int, int, int] = (240, 240, 240)) -> None:
        cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 5)
        cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1.35, fg, 2)

    rw, rh = 1000, 120
    ts_seq = [round(10.00 + 0.04 * i, 4) for i in range(9)]
    anchor_t = 10.16
    box_norm = (0.30, 0.25, 0.68, 0.78)

    # 1) Fast upward scrolling credit (-14 px/frame)
    fast_frames = []
    for i, t in enumerate(ts_seq):
        im = np.full((rh, rw, 3), 18, dtype=np.uint8)
        _draw(im, "DIRECTOR NAME", 320, 128 - 14 * i)
        fast_frames.append((t, im))
    assert is_vertically_scrolling_event(fast_frames, anchor_t, box_norm) is True

    # 2) Moderate upward scrolling credit (-5 px/frame)
    mod_frames = []
    for i, t in enumerate(ts_seq):
        im = np.full((rh, rw, 3), 18, dtype=np.uint8)
        _draw(im, "PRODUCER CREDIT", 310, 96 - 5 * i)
        mod_frames.append((t, im))
    assert is_vertically_scrolling_event(mod_frames, anchor_t, box_norm) is True

    # 3) Stationary dialogue over fast-scrolling busy textured background (-14 px/frame)
    rng = np.random.default_rng(7)
    bg_tall = cv2.GaussianBlur(rng.integers(25, 110, size=(360, rw, 3), dtype=np.uint8), (9, 9), 0)
    stat_bg_frames = []
    for i, t in enumerate(ts_seq):
        y0 = 14 * i
        im = bg_tall[y0 : y0 + rh].copy()
        _draw(im, "HELLO WORLD", 320, 82)
        stat_bg_frames.append((t, im))
    assert is_vertically_scrolling_event(stat_bg_frames, anchor_t, box_norm) is False

    # 4) Stationary fade-out dialogue
    fade_frames = []
    for i, t in enumerate(ts_seq):
        im = bg_tall[80 : 80 + rh].copy()
        alpha = max(0.25, 1.0 - 0.08 * i)
        fg_val = int(round(240 * alpha))
        _draw(im, "FADE SUBTITLE", 315, 82, (fg_val, fg_val, fg_val))
        fade_frames.append((t, im))
    assert is_vertically_scrolling_event(fade_frames, anchor_t, box_norm) is False

    # 5) Stationary bright dialogue overlaid directly on top of scrolling dimmer credit
    overlaid_frames = []
    for i, t in enumerate(ts_seq):
        im = np.full((rh, rw, 3), 18, dtype=np.uint8)
        _draw(im, "CREDIT LINE", 330, 128 - 14 * i, (130, 130, 130))
        _draw(im, "REAL DIALOGUE", 310, 80, (250, 250, 250))
        overlaid_frames.append((t, im))
    assert is_vertically_scrolling_event(overlaid_frames, anchor_t, box_norm) is False


def test_10fps_dropout_bridging_and_interior_trim() -> None:
    img_a, bb_a, pm_a = _render_roi_with_text([("同一句测试字幕", 54, (255, 255, 255), None)])
    gx_a, gy_a = extract_compact_gradients(img_a)
    empty_pm = np.zeros((32, 192), dtype=np.uint8)

    def _rec(idx: int, empty: bool = False) -> VisualFrameRecord:
        ts = 0.05 + 0.10 * idx
        if empty:
            return VisualFrameRecord(idx, ts, empty_pm, None, None, {})
        return VisualFrameRecord(idx, ts, pm_a, gx_a, gy_a, bb_a)

    # 2-frame and 3-frame empty dropouts (<= 0.40s gap) both bridge cleanly at 10 fps
    recs_drop2 = [_rec(0), _rec(1), _rec(2, True), _rec(3, True), _rec(4), _rec(5)]
    evs_bridged = segment_visual_events(RoiRole.MAIN, recs_drop2, sample_fps=10.0)
    assert len(evs_bridged) == 1
    assert evs_bridged[0].frame_indices == [0, 1, 4, 5]

    recs_drop3 = [
        _rec(0),
        _rec(1),
        _rec(2, True),
        _rec(3, True),
        _rec(4, True),
        _rec(5),
        _rec(6),
    ]
    evs_bridged3 = segment_visual_events(RoiRole.MAIN, recs_drop3, sample_fps=10.0)
    assert len(evs_bridged3) == 1
    assert evs_bridged3[0].frame_indices == [0, 1, 5, 6]

    # 4-frame empty dropout (0.50s > max_gap=0.40s) stays unbridged at 10 fps
    recs_drop4 = [_rec(0), _rec(1), _rec(2, True), _rec(3, True), _rec(4, True), _rec(5, True), _rec(6), _rec(7)]
    evs_split = segment_visual_events(RoiRole.MAIN, recs_drop4, sample_fps=10.0)
    assert len(evs_split) == 2

    # _sample_interior_timestamps trims 1 frame on 10fps cues with n < 9 (keeping 4 interior frames on 0.5s cues)
    # and trims 2 frames on n >= 9
    ts6 = [round(0.1 * i, 1) for i in range(6)]
    assert _sample_interior_timestamps(ts6, sample_fps=10.0) == [0.1, 0.2, 0.3, 0.4]
    ts10 = [round(0.1 * i, 1) for i in range(10)]
    assert _sample_interior_timestamps(ts10, sample_fps=10.0) == [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    ts4 = [round(0.1 * i, 1) for i in range(4)]
    assert _sample_interior_timestamps(ts4, sample_fps=10.0) == [0.1, 0.2]
    ts3 = [round(0.1 * i, 1) for i in range(3)]
    assert _sample_interior_timestamps(ts3, sample_fps=10.0) == [0.1]


def test_quality_guided_stratified_interior_sampling() -> None:
    ts = [round(0.1 * i, 1) for i in range(20)]
    # trim=2 leaves indices 2..17 (0.2..1.7), partitioned into 4 buckets of 4 each:
    # [2..5], [6..9], [10..13], [14..17]
    scores: list[tuple[int, float]] = [(1, 100.0) for _ in range(20)]
    scores[3] = (2, 180.0)  # bucket 0 best (t=0.3)
    scores[9] = (2, 220.0)  # bucket 1 best (t=0.9)
    scores[10] = (1, 900.0)  # missing secondary band must lose to full-band frame in bucket 2
    scores[11] = (2, 160.0)  # bucket 2 best (t=1.1)
    scores[15] = (2, 250.0)  # bucket 3 best (t=1.5)
    picked = _sample_interior_timestamps(ts, max_samples=4, sample_fps=10.0, frame_scores=scores)
    assert picked == [0.3, 0.9, 1.1, 1.5]

    # End-to-end segment_visual_events prefers crisp frames over blurred frames in each bucket
    img_clean, bb_clean, pm_clean = _render_roi_with_text([("清晰内部字幕", 54, (255, 255, 255), None)])
    gx_c, gy_c = extract_compact_gradients(img_clean)
    img_blur = cv2.GaussianBlur(img_clean, (9, 9), 3.0)
    b0 = next(iter(bb_clean[0]))
    x1_px, y1_px = float(np.min(b0.box[:, 0])), float(np.min(b0.box[:, 1]))
    x2_px, y2_px = float(np.max(b0.box[:, 0])), float(np.max(b0.box[:, 1]))
    vis_blur = extract_box_visual_stats(img_blur, x1_px, y1_px, x2_px, y2_px)
    blur_box = build_det_box(b0.box, img_clean.shape[1], img_clean.shape[0], vis_blur)
    assert blur_box is not None
    assert (blur_box.visual.contrast + 0.5 * blur_box.visual.grad95) < (
        b0.visual.contrast + 0.5 * b0.visual.grad95
    )

    # 26 records at 10fps -> trim=2 leaves 22 inner records (idx 2..23) in 11 2-frame buckets
    blur_indices = {3, 6, 9, 12, 14, 19}
    recs = [
        VisualFrameRecord(
            idx,
            0.05 + 0.10 * idx,
            pm_clean,
            gx_c,
            gy_c,
            {0: [blur_box]} if idx in blur_indices else bb_clean,
        )
        for idx in range(26)
    ]
    evs = segment_visual_events(RoiRole.MAIN, recs, sample_fps=10.0)
    assert len(evs) == 1
    chosen_ts = [round(t, 4) for t in evs[0].interior_timestamps]
    assert len(chosen_ts) == 11
    for bi in blur_indices:
        assert round(0.05 + 0.10 * bi, 4) not in chosen_ts
