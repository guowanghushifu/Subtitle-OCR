"""Tests for detection geometry, image measurements and line spacing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core.fingerprints import edge_hash_distance
from subtitle_ocr.core.line_layout import join_same_line_segments
from subtitle_ocr.core.measurements import build_det_box, extract_box_visual_stats


def test_2d_sampling_avoids_row_stride_aliasing() -> None:
    # ch=96 divides _MAX_PIXEL_SAMPLES=192: old 1D sampling only sampled columns 0 and 768
    img = np.zeros((96, 1536, 3), dtype=np.uint8)
    img[18:78, 100:650] = (130, 130, 130)
    img[18:78, 850:1450] = (130, 130, 130)

    vis = extract_box_visual_stats(img, 0.0, 0.0, 1536.0, 96.0)
    med_fg = np.array([128.5, 130.0, 129.5], dtype=np.float32)
    diff = vis.pixel_samples.astype(np.float32) - med_fg[None, :]
    m45 = float(np.mean(np.linalg.norm(diff, axis=-1) <= 45.0))
    assert m45 >= 0.15


def _render_tight_text(text: str, bg: int = 20, fg: int = 240, outline: bool = True) -> np.ndarray:
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.load_default()
    for p in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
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


def _render_padded_line(
    text: str, *, bg: int = 24, fg: tuple[int, int, int] = (235, 175, 25), width: int = 800, height: int = 68
) -> np.ndarray:
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.load_default()
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if Path(p).exists():
            font = ImageFont.truetype(p, 28)
            break
    canvas = Image.new("RGB", (width, height), (bg, bg, bg))
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 18), text, font=font, fill=fg, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def test_edge_hash_dhash_discriminates_padded_english_sentences() -> None:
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

    assert len({v1.edge_hash, v2.edge_hash, v3.edge_hash, v4.edge_hash}) == 4


def test_uint8_histogram_quantiles_match_linear_interpolation():
    from subtitle_ocr.core.measurements import _gray_percentiles

    rng = np.random.default_rng(42)
    for n in (1, 2, 8, 35, 255, 256, 4097):
        image = rng.integers(0, 256, (n, 7), np.uint8)[:, ::2]
        for gray in (image, image & 0x80, image * 0):
            expected = np.percentile(gray, [5, 15, 50, 85, 95])
            np.testing.assert_allclose(_gray_percentiles(gray), expected, atol=1e-12)
