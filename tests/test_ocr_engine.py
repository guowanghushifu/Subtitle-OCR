"""Tests for offline PP-OCRv6 small & medium OcrEngine loading, CN+EN OCR, and confidence drop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core.ocr_engine import OcrEngine, group_boxes_reading_order

FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def test_reading_order_grouping_multiline_and_confidence_drop() -> None:
    boxes = [
        np.array([[200, 60], [320, 60], [320, 90], [200, 90]]),
        np.array([[20, 10], [160, 10], [160, 40], [20, 40]]),
        np.array([[20, 60], [180, 60], [180, 90], [20, 90]]),
        np.array([[162, 12], [290, 12], [290, 42], [162, 42]]),
        np.array([[20, 100], [150, 100], [150, 130], [20, 130]]),
    ]
    texts = ["World", "你好", "Hello", "世界", "噪声水印"]
    scores = [0.95, 0.96, 0.94, 0.93, 0.42]
    text, conf = group_boxes_reading_order(boxes, texts, scores, min_confidence=0.6)
    assert text == "你好世界\nHello World"
    assert conf > 0.9

    # Distinct separated CJK boxes on one line must preserve space separator
    sep_boxes = [
        np.array([[20, 10], [150, 10], [150, 45], [20, 45]]),
        np.array([[168, 10], [298, 10], [298, 45], [168, 45]]),
    ]
    sep_text, sep_conf = group_boxes_reading_order(
        sep_boxes, ["你好", "世界"], [0.95, 0.95], min_confidence=0.6
    )
    assert sep_text == "你好 世界"
    assert sep_conf >= 0.95

    # Strict threshold drops everything below 0.98
    dropped_txt, dropped_conf = group_boxes_reading_order(boxes, texts, scores, min_confidence=0.98)
    assert dropped_txt == ""
    assert dropped_conf == 0.0


@pytest.mark.parametrize("variant", ["small", "medium"])
def test_offline_ppocrv6_variants_cn_en_recognition(variant: str) -> None:
    engine = OcrEngine(use_gpu=True, model_variant=variant)
    assert engine.model_variant == variant
    assert engine.active_backend.startswith(("CoreML MLProgram", "DirectML", "CPU ("))

    pil = Image.new("RGB", (720, 160), color=(24, 30, 40))
    draw = ImageDraw.Draw(pil)
    font = _load_font(36)
    draw.text((40, 24), "你好世界 Hello World", font=font, fill=(255, 255, 255))
    draw.text((40, 90), "字幕识别测试 2026", font=font, fill=(255, 255, 255))

    bgr = np.asarray(pil)[:, :, ::-1].copy()
    text, conf = engine.recognize(bgr, min_confidence=0.55)
    assert "你好世界" in text
    assert "Hello World" in text
    assert "字幕识别测试" in text
    assert "2026" in text
    assert conf >= 0.75

    # Threshold above actual confidence discards the recognition result completely
    dropped_txt, dropped_conf = engine.recognize(bgr, min_confidence=min(1.0, conf + 0.05))
    assert dropped_txt == ""
    assert dropped_conf == 0.0


def test_explicit_cpu_threads_limit() -> None:
    engine = OcrEngine(use_gpu=False, model_variant="small", cpu_threads=2)
    assert engine.resolved_cpu_threads == 2
    assert engine.active_backend == "CPU (2线程)"


def test_cpu_path_preserves_spaces_and_batch() -> None:
    engine = OcrEngine(use_gpu=False, model_variant="medium", cpu_threads=2)
    font = _load_font(40)

    def _mk(txt: str) -> np.ndarray:
        pil = Image.new("RGB", (1024, 120), color=(20, 24, 30))
        draw = ImageDraw.Draw(pil)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            ((1024 - tw) // 2, (120 - th) // 2),
            txt,
            font=font,
            fill=(255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
        return np.asarray(pil)[:, :, ::-1].copy()

    imgs = [
        _mk("今天天气真好 我们去公园吧"),
        _mk("今天天气真好我们去公园吧"),
        _mk("Hello World how are you"),
    ]
    res = engine.recognize_batch(imgs, min_confidence=0.5)
    assert len(res) == 3
    assert res[0][0] == "今天天气真好 我们去公园吧"
    assert res[1][0] == "今天天气真好我们去公园吧"
    assert res[2][0] == "Hello World how are you"
