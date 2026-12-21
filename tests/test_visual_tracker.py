"""Unit tests for stroke matching, scrolling and changepoint refinement."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core.measurements import DetBox, build_det_box, extract_box_visual_stats
from subtitle_ocr.core.visual_tracker import (
    build_stroke_template,
    compute_window_gradients,
    is_vertically_scrolling_event,
    refine_boundary_changepoint,
    score_gradients_against_template,
    score_window_against_template,
)

_FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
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
