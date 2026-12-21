"""Tests for offline PP-OCRv6 small & medium OcrEngine loading, CN+EN OCR, and confidence drop."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core.coreml_static import (
    DetPostResult,
    RecProbOutput,
    decode_ctc_with_spaces,
)
from subtitle_ocr.core.ocr_engine import OcrEngine, group_boxes_reading_order
from subtitle_ocr.core.temporal_fusion import fuse_aligned_ctc_probs

FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]

JP_FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _load_jp_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in JP_FONT_CANDIDATES:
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


def _render_jp_line(txt: str, width: int = 1024, height: int = 120) -> np.ndarray:
    font = _load_jp_font(40)
    pil = Image.new("RGB", (width, height), color=(20, 24, 30))
    draw = ImageDraw.Draw(pil)
    bbox = draw.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(
        ((width - tw) // 2, (height - th) // 2),
        txt,
        font=font,
        fill=(255, 255, 255),
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
    return np.asarray(pil)[:, :, ::-1].copy()


def test_cpu_engine_detect_raw_prob_fusion_and_japanese() -> None:
    engine = OcrEngine(use_gpu=False, model_variant="medium", cpu_threads=2)
    assert not engine.supports_async_gpu_pipeline
    assert engine.det_gpu_workers == 1
    assert engine.det_batch_size_for_bucket(160, 960) == 1
    assert len(engine.character_list) > 10000

    # Empty image edge case
    empty_det = engine.detect_frame_raw(np.zeros((0, 0, 3), dtype=np.uint8))
    assert empty_det.boxes == []
    assert empty_det.visuals == []
    assert empty_det.prob_map_u8.shape == (32, 192)
    assert int(empty_det.prob_map_u8.max()) == 0

    jp_cases = [
        ("コーヒーを飲みます", 1024),
        ("減塩しょうゆ", 1024),
        ("こんにちは 世界", 1024),
        ("こんにちは 世界", 1100),
    ]
    for expected, width in jp_cases:
        img = _render_jp_line(expected, width=width)
        rec_txt, rec_conf = engine.recognize(img, min_confidence=0.5)
        assert rec_txt == expected
        assert rec_conf >= 0.85

        det = engine.detect_frame_raw(img, prob_map_size=(32, 192))
        assert isinstance(det, DetPostResult)
        assert (det.ori_h, det.ori_w) == img.shape[:2]
        assert len(det.boxes) >= 1
        assert len(det.boxes) == len(det.visuals)
        assert det.prob_map_u8.shape == (32, 192)
        assert det.prob_map_u8.dtype == np.uint8
        assert int(det.prob_map_u8.max()) > 128

        # Crop detected line and verify run_rec_probs_batch parity + aligned CTC fusion
        all_pts = np.concatenate(det.boxes, axis=0)
        x1 = max(0, int(np.floor(all_pts[:, 0].min())) - 2)
        y1 = max(0, int(np.floor(all_pts[:, 1].min())) - 2)
        x2 = min(img.shape[1], int(np.ceil(all_pts[:, 0].max())) + 2)
        y2 = min(img.shape[0], int(np.ceil(all_pts[:, 1].max())) + 2)
        crop = img[y1:y2, x1:x2]

        prob_outs = engine.run_rec_probs_batch([crop, crop])
        assert len(prob_outs) == 2
        for po in prob_outs:
            assert isinstance(po, RecProbOutput)
            assert po.probs.dtype == np.float32
            assert po.probs.shape == (po.valid_steps, len(engine.character_list))

        dec_txt, dec_conf = decode_ctc_with_spaces(
            prob_outs[0].probs[np.newaxis, ...],
            [prob_outs[0].valid_steps],
            engine.character_list,
        )[0]
        assert dec_txt == expected
        assert abs(dec_conf - rec_conf) < 0.03

        fused_txt, fused_conf = fuse_aligned_ctc_probs(
            prob_outs, [0.5, 0.5], engine.character_list
        )
        assert fused_txt == expected
        assert fused_conf >= 0.85

        # Also verify 2D grayscale & 4-channel BGRA crops on CPU RapidOCR path
        if width == 1024 and expected == "減塩しょうゆ":
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            bgra_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
            ch_outs = engine.run_rec_probs_batch([gray_crop, bgra_crop])
            assert len(ch_outs) == 2
            for po in ch_outs:
                ch_txt, _ = decode_ctc_with_spaces(
                    po.probs[np.newaxis, ...], [po.valid_steps], engine.character_list
                )[0]
                assert ch_txt == expected


def test_cpu_decoupled_det_methods_thread_safe_and_fallback_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = OcrEngine(use_gpu=False, model_variant="small", cpu_threads=2)
    img = _render_jp_line("你好 世界")
    item = engine.prepare_det_item(img)
    assert item is not None
    pred = engine.run_det_tensor(
        item.bucket_h, item.bucket_w, item.tensor_chw[np.newaxis, ...], worker_idx=0
    )
    assert pred.shape == (1, 1, item.bucket_h, item.bucket_w)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(
            pool.map(
                lambda _: engine.postprocess_det_map(pred[0:1], item, (32, 192)),
                range(8),
            )
        )
    assert all(len(o.boxes) == len(outs[0].boxes) >= 1 for o in outs)
    assert all(np.array_equal(o.prob_map_u8, outs[0].prob_map_u8) for o in outs)

    # Also exercise filled-mask fallback path when run_det_tensor raises on CPU RapidOCR
    monkeypatch.setattr(
        engine,
        "run_det_tensor",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("forced fallback")),
    )
    fallback_det = engine.detect_frame_raw(img, prob_map_size=(32, 192))
    assert len(fallback_det.boxes) >= 1
    assert len(fallback_det.boxes) == len(fallback_det.visuals)
    assert fallback_det.prob_map_u8.shape == (32, 192)
    assert int(fallback_det.prob_map_u8.max()) == 255


def test_gpu_configured_engine_interface() -> None:
    engine = OcrEngine(use_gpu=True, model_variant="small")
    assert engine.supports_async_gpu_pipeline == (engine._gpu_runner is not None)
    expected_workers = engine._gpu_runner.num_gpu_workers if engine._gpu_runner else 1
    assert engine.det_gpu_workers == expected_workers
    assert len(engine.character_list) > 10000

    img = _render_jp_line("コーヒーを飲みます")
    det = engine.detect_frame_raw(img)
    assert len(det.boxes) >= 1
    assert det.prob_map_u8.shape == (32, 192)
    assert engine.run_rec_probs_batch([]) == []


def test_cpu_engine_owned_probs_streaming_and_direct_text_parity() -> None:
    engine = OcrEngine(use_gpu=False, model_variant="small", cpu_threads=2)
    assert engine.rec_batch_size_for_bucket(192) >= 1
    assert engine.release_cached_sessions(keep_rec=0, keep_det=0) == 0

    crops = [
        _render_jp_line("コーヒー", width=360, height=110),
        np.zeros((0, 0, 3), dtype=np.uint8),
        _render_jp_line("こんにちは", width=360, height=110),
    ]
    probs = engine.run_rec_probs_batch(crops)
    assert len(probs) == 3
    for po in probs:
        assert po.probs.base is None
        assert po.probs.flags["C_CONTIGUOUS"] is True

    bw = probs[0].bucket_w
    streamed: list[RecProbOutput] = []
    for batch_outs in engine.iter_rec_probs_bucket(bw, crops):
        for po in batch_outs:
            assert po.probs.base is None
        streamed.extend(batch_outs)
    assert len(streamed) == 3
    assert np.array_equal(streamed[0].probs, probs[0].probs)
    assert streamed[1].probs.shape == (1, len(engine.character_list))
    assert np.array_equal(streamed[2].probs, probs[2].probs)

    chars = engine.character_list
    expected_texts = [
        decode_ctc_with_spaces(po.probs[np.newaxis, ...], [po.valid_steps], chars)[0]
        for po in probs
    ]
    direct_texts = engine.run_rec_texts_batch(crops)
    assert direct_texts[0] == expected_texts[0]
    assert direct_texts[1] == ("", 0.0)
    assert direct_texts[2] == expected_texts[2]
    assert engine.run_rec_texts_batch([]) == []
