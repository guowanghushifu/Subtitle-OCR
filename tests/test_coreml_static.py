"""Tests for static-shape CoreML preprocessing buckets and StaticCoreMLRunner parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.config import get_bundled_model_dir
from subtitle_ocr.core.coreml_static import (
    DET_BUCKETS,
    REC_IMG_HEIGHT,
    REC_WIDTH_BUCKETS,
    StaticCoreMLRunner,
    preprocess_det_chw,
    preprocess_det_static,
    preprocess_rec_chw,
    preprocess_rec_static,
    select_det_bucket,
    select_rec_width_bucket,
)
from subtitle_ocr.core.ocr_engine import group_boxes_reading_order

FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def test_bucket_selection_and_static_preprocessing() -> None:
    assert select_det_bucket(140, 1024) == DET_BUCKETS[0]  # (160, 960)
    assert select_det_bucket(220, 1024) == DET_BUCKETS[1]  # (256, 960)
    assert select_det_bucket(400, 900) == DET_BUCKETS[2]   # (512, 960)

    assert select_rec_width_bucket(120) == REC_WIDTH_BUCKETS[0]  # 192
    assert select_rec_width_bucket(192) == REC_WIDTH_BUCKETS[0]
    assert select_rec_width_bucket(240) == REC_WIDTH_BUCKETS[1]  # 320
    assert select_rec_width_bucket(320) == REC_WIDTH_BUCKETS[1]
    assert select_rec_width_bucket(420) == REC_WIDTH_BUCKETS[2]  # 480
    assert select_rec_width_bucket(580) == REC_WIDTH_BUCKETS[3]  # 640
    assert select_rec_width_bucket(900) == REC_WIDTH_BUCKETS[4]  # 1024
    assert select_rec_width_bucket(1500) == REC_WIDTH_BUCKETS[4]

    det_img = np.full((120, 960, 3), 255, dtype=np.uint8)
    det_chw, chw_h, chw_w = preprocess_det_chw(det_img, 256, 960)
    assert det_chw.shape == (3, 256, 960)
    assert (chw_h, chw_w) == (120, 960)

    det_tensor, new_h, new_w = preprocess_det_static(det_img, 256, 960)
    assert det_tensor.shape == (1, 3, 256, 960)
    assert det_tensor.dtype == np.float32
    assert (new_h, new_w) == (120, 960)
    assert np.allclose(det_tensor[0, :, :new_h, :new_w], 1.0, atol=1e-5)
    assert np.allclose(det_tensor[0, :, new_h:, :], 0.0)

    rec_crop = np.full((24, 100, 3), 0, dtype=np.uint8)
    rec_chw, rec_rw = preprocess_rec_chw(rec_crop, 320, REC_IMG_HEIGHT)
    assert rec_chw.shape == (3, 48, 320)
    assert rec_rw == 200
    rec_tensor = preprocess_rec_static(rec_crop, 320, REC_IMG_HEIGHT)
    assert rec_tensor.shape == (1, 3, 48, 320)
    assert np.allclose(rec_tensor[0, :, :, :200], -1.0, atol=1e-5)
    assert np.allclose(rec_tensor[0, :, :, 200:], 0.0)


@pytest.mark.parametrize("variant", ["small", "medium"])
def test_static_runner_cn_en_and_thin_strip(variant: str) -> None:
    model_dir = get_bundled_model_dir(variant)
    det_path = model_dir / f"PP-OCRv6_det_{variant}.onnx"
    rec_path = model_dir / f"PP-OCRv6_rec_{variant}.onnx"
    runner = StaticCoreMLRunner(
        det_path=det_path,
        rec_path=rec_path,
        model_variant=variant,
        force_cpu_providers=True,
    )

    # Stacked bilingual frame
    pil = Image.new("RGB", (760, 170), color=(24, 30, 40))
    draw = ImageDraw.Draw(pil)
    font = _load_font(36)
    draw.text((40, 22), "你好世界 Hello World", font=font, fill=(255, 255, 255))
    draw.text((40, 92), "静态分桶测试 2026", font=font, fill=(255, 255, 255))
    bgr = np.asarray(pil)[:, :, ::-1].copy()

    boxes, txts, scores = runner.run(bgr)
    text, conf = group_boxes_reading_order(boxes, txts, scores, min_confidence=0.6)
    assert "你好世界" in text
    assert "Hello World" in text
    assert "静态分桶测试" in text
    assert conf >= 0.75

    # Thin single-line strip (h=28 -> exercises vertical border padding path)
    thin = Image.new("RGB", (480, 28), color=(15, 18, 25))
    thin_draw = ImageDraw.Draw(thin)
    thin_font = _load_font(20)
    thin_draw.text((16, 3), "顶部注释 Top Note", font=thin_font, fill=(255, 240, 140))
    thin_bgr = np.asarray(thin)[:, :, ::-1].copy()

    t_boxes, t_txts, t_scores = runner.run(thin_bgr)
    t_text, t_conf = group_boxes_reading_order(t_boxes, t_txts, t_scores, min_confidence=0.55)
    assert "顶部注释" in t_text
    assert "Top Note" in t_text
    assert t_conf >= 0.70


def _render_subtitle_line(text: str, width: int = 1024, height: int = 120) -> np.ndarray:
    pil = Image.new("RGB", (width, height), color=(20, 24, 30))
    draw = ImageDraw.Draw(pil)
    font = _load_font(40)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = max(12, (width - tw) // 2)
    y = max(12, (height - th) // 2)
    draw.text(
        (x, y),
        text,
        font=font,
        fill=(255, 255, 255),
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
    return np.asarray(pil)[:, :, ::-1].copy()


@pytest.mark.parametrize("variant", ["small", "medium"])
def test_static_runner_batch_mode_and_space_preservation(variant: str) -> None:
    model_dir = get_bundled_model_dir(variant)
    det_path = model_dir / f"PP-OCRv6_det_{variant}.onnx"
    rec_path = model_dir / f"PP-OCRv6_rec_{variant}.onnx"
    runner = StaticCoreMLRunner(
        det_path=det_path,
        rec_path=rec_path,
        model_variant=variant,
        force_cpu_providers=True,
        batch_size=4,
    )

    samples = [
        "你好 世界",
        "今天天气真好 我们去公园吧",
        "你好 世界 这是 空格 测试",
        "Hello World how are you",
        "今天天气真好我们去公园吧",
        "2026年12月11日第3集（完）",
        "我也不知道 怎么回事",
        "iPhone16ProMax",
    ]
    imgs = [_render_subtitle_line(s) for s in samples]
    batch_results = runner.run_batch(imgs)
    assert len(batch_results) == len(samples)

    recognized = [
        group_boxes_reading_order(b, t, sc, min_confidence=0.5)[0] if b is not None else ""
        for b, t, sc in batch_results
    ]
    assert recognized[0] == "你好 世界"
    assert recognized[1] == "今天天气真好 我们去公园吧"
    assert recognized[2] == "你好 世界 这是 空格 测试"
    assert recognized[3] == "Hello World how are you"
    assert recognized[4] == "今天天气真好我们去公园吧"
    assert recognized[5] == "2026年12月11日第3集（完）"
    assert recognized[6] == "我也不知道 怎么回事"
    assert recognized[7] == "iPhone16ProMax"
