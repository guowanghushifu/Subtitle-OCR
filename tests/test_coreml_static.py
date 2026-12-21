"""Tests for static-shape CoreML preprocessing buckets and StaticCoreMLRunner parity."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from rapidocr.utils.process_img import get_rotate_crop_image

import subtitle_ocr.core.coreml_static as coreml_static_mod
from subtitle_ocr.config import get_bundled_model_dir
from subtitle_ocr.core.coreml_static import (
    COREML_GPU_WORKERS,
    DET_BATCH_BY_BUCKET,
    DET_BUCKETS,
    MAX_CACHED_REC_SESSIONS,
    REC_BATCH_BY_BUCKET,
    REC_IMG_HEIGHT,
    REC_WIDTH_BUCKETS,
    DetPostResult,
    RecProbOutput,
    StaticCoreMLRunner,
    _calc_rec_resized_w,
    decode_ctc_with_spaces,
    downscale_crop_for_rec,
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
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]

JP_FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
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


def _render_jp_subtitle_line(text: str, width: int = 1024, height: int = 120) -> np.ndarray:
    pil = Image.new("RGB", (width, height), color=(20, 24, 30))
    draw = ImageDraw.Draw(pil)
    font = _load_jp_font(40)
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


def test_adaptive_buckets_dual_workers_and_cache_tags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert DET_BATCH_BY_BUCKET == {(160, 960): 16, (256, 960): 16, (512, 960): 8}
    assert REC_BATCH_BY_BUCKET == {192: 16, 320: 16, 480: 16, 640: 8, 1024: 4}
    assert COREML_GPU_WORKERS == 2

    created_sessions: list[dict[str, object]] = []
    real_inf_sess = coreml_static_mod.ort.InferenceSession

    class _FakeCoreMLSession:
        def __init__(self, model_path: str, sess_options: object, providers: list[object]) -> None:
            self.model_path = model_path
            self.providers = providers
            self.is_det = "_det_" in Path(model_path).name
            self.calls: list[tuple[int, ...]] = []
            created_sessions.append(
                {
                    "is_det": self.is_det,
                    "providers": providers,
                    "session": self,
                }
            )

        def get_providers(self) -> list[str]:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = next(iter(feed.values()))
            self.calls.append(tuple(arr.shape))
            b, _, h, w = arr.shape
            if self.is_det:
                return [np.zeros((b, 1, h, w), dtype=np.float32)]
            probs = np.zeros((b, max(1, w // 8), 18710), dtype=np.float32)
            probs[:, :, 0] = 1.0
            return [probs]

    def _fake_session_factory(
        model_path: str, sess_options: object = None, providers: object = None
    ) -> object:
        if providers == ["CPUExecutionProvider"]:
            return real_inf_sess(model_path, sess_options=sess_options, providers=providers)
        return _FakeCoreMLSession(model_path, sess_options, list(providers))  # type: ignore[arg-type]

    monkeypatch.setattr(coreml_static_mod, "get_coreml_cache_root", lambda: tmp_path)
    monkeypatch.setattr(coreml_static_mod.ort, "InferenceSession", _fake_session_factory)

    model_dir = get_bundled_model_dir("medium")
    runner = StaticCoreMLRunner(
        det_path=model_dir / "PP-OCRv6_det_medium.onnx",
        rec_path=model_dir / "PP-OCRv6_rec_medium.onnx",
        model_variant="medium",
        force_cpu_providers=False,
    )

    assert runner.num_gpu_workers == 2
    assert runner.det_batch_size_for_bucket(160, 960) == 16
    assert runner.det_batch_size_for_bucket(256, 960) == 16
    assert runner.det_batch_size_for_bucket(512, 960) == 8
    assert runner.rec_batch_size_for_bucket(192) == 16
    assert runner.rec_batch_size_for_bucket(320) == 16
    assert runner.rec_batch_size_for_bucket(480) == 16
    assert runner.rec_batch_size_for_bucket(640) == 8
    assert runner.rec_batch_size_for_bucket(1024) == 4

    # Warmup should build 2 independent sessions for det (160x960) and 1 for rec (48x192)
    assert len(created_sessions) == 3
    det_cache_dirs = {
        rec["providers"][0][1]["ModelCacheDirectory"]  # type: ignore[index]
        for rec in created_sessions
        if rec["is_det"]
    }
    rec_cache_dirs = {
        rec["providers"][0][1]["ModelCacheDirectory"]  # type: ignore[index]
        for rec in created_sessions
        if not rec["is_det"]
    }
    assert det_cache_dirs == {str(tmp_path / "v2_medium_det_b16_160x960")}
    assert rec_cache_dirs == {str(tmp_path / "v2_medium_rec_b16_48x192")}
    for rec in created_sessions:
        ep_cfg = rec["providers"][0][1]  # type: ignore[index]
        assert ep_cfg["MLComputeUnits"] == "ALL"
        assert ep_cfg["ModelFormat"] == "MLProgram"

    # Dispatch pure GPU det tensor across both workers on 512x960 (batch size 8)
    bt0 = np.zeros((8, 3, 512, 960), dtype=np.float32)
    out0 = runner.run_det_tensor(512, 960, bt0, worker_idx=0)
    out1 = runner.run_det_tensor(512, 960, bt0, worker_idx=1)
    assert out0.shape == (8, 1, 512, 960)
    assert out1.shape == (8, 1, 512, 960)
    assert (tmp_path / "v2_medium_det_b8_512x960").is_dir()

    # Dispatch 40 rec crops -> splits into 3 batches (16 + 16 + 8) for bucket 320 on worker 0
    crops_320 = [np.zeros((48, 240, 3), dtype=np.uint8) for _ in range(40)]
    rec_outs = runner.run_rec_probs_batch(crops_320)
    assert len(rec_outs) == 40
    assert all(isinstance(o, RecProbOutput) and o.bucket_w == 320 for o in rec_outs)
    assert (tmp_path / "v2_medium_rec_b16_48x320").is_dir()

    # Explicit batch_size override must apply to every bucket
    override_runner = StaticCoreMLRunner(
        det_path=model_dir / "PP-OCRv6_det_medium.onnx",
        rec_path=model_dir / "PP-OCRv6_rec_medium.onnx",
        model_variant="medium",
        force_cpu_providers=False,
        batch_size=4,
    )
    assert override_runner.det_batch_size_for_bucket(160, 960) == 4
    assert override_runner.det_batch_size_for_bucket(512, 960) == 4
    assert override_runner.rec_batch_size_for_bucket(192) == 4
    assert override_runner.rec_batch_size_for_bucket(1024) == 4
    assert (tmp_path / "v2_medium_det_b4_160x960").is_dir()
    assert (tmp_path / "v2_medium_rec_b4_48x192").is_dir()


@pytest.mark.parametrize("variant", ["small", "medium"])
def test_japanese_horizontal_rendering_and_ctc_space_rules(variant: str) -> None:
    model_dir = get_bundled_model_dir(variant)
    runner = StaticCoreMLRunner(
        det_path=model_dir / f"PP-OCRv6_det_{variant}.onnx",
        rec_path=model_dir / f"PP-OCRv6_rec_{variant}.onnx",
        model_variant=variant,
        force_cpu_providers=True,
    )

    samples = [
        ("コーヒーを飲みます", "コーヒーを飲みます", 1024),
        ("減塩しょうゆ", "減塩しょうゆ", 1024),
        ("こんにちは 世界", "こんにちは 世界", 1024),
        ("こんにちは 世界", "こんにちは 世界", 1100),
        ("今天天气真好我们去公园吧", "今天天气真好我们去公园吧", 1024),
    ]
    imgs = [
        _render_subtitle_line(src, width=w)
        if src == "今天天气真好我们去公园吧"
        else _render_jp_subtitle_line(src, width=w)
        for src, _, w in samples
    ]
    batch_results = runner.run_batch(imgs)
    for (src, expected, width), (boxes, txts, scores) in zip(samples, batch_results):
        assert boxes is not None
        got, conf = group_boxes_reading_order(boxes, txts, scores, min_confidence=0.5)
        if variant == "small" and src == "今天天气真好我们去公园吧":
            assert " " not in got
        else:
            assert got == expected, f"[{variant} w={width}] {src!r} -> {got!r}"
        assert conf >= 0.85

    # Synthetic CTC test: narrow CJK/Kana gap must NOT insert space; wide gap with space prob DOES
    chars = ["blank", "コ", "ー", "ヒ", "減", "塩", "は", "世", " "]
    vocab = len(chars)
    sp_idx = vocab - 1
    probs = np.zeros((1, 20, vocab), dtype=np.float32)
    probs[:, :, 0] = 0.90  # blank default
    # Place コ at t=1, ー at t=3, ヒ at t=6 (gap=3 between ー and ヒ, with space prob 0.05)
    probs[0, 1, :] = 0.0
    probs[0, 1, 1] = 0.99  # コ
    probs[0, 3, :] = 0.0
    probs[0, 3, 2] = 0.99  # ー
    probs[0, 4, sp_idx] = 0.05  # noise next to ー
    probs[0, 6, :] = 0.0
    probs[0, 6, 3] = 0.99  # ヒ
    # Place 減 at t=8, 塩 at t=11 (gap=3 Hanzi-Hanzi, noise space prob 0.05 -> suppressed)
    probs[0, 8, :] = 0.0
    probs[0, 8, 4] = 0.99  # 減
    probs[0, 9, sp_idx] = 0.05
    probs[0, 11, :] = 0.0
    probs[0, 11, 5] = 0.99  # 塩
    # Place は at t=13, 世 at t=19 (gap=6 Kana-Hanzi, space prob 0.015 >= 0.012 -> space inserted)
    probs[0, 13, :] = 0.0
    probs[0, 13, 6] = 0.99  # は
    probs[0, 16, sp_idx] = 0.015
    probs[0, 19, :] = 0.0
    probs[0, 19, 7] = 0.99  # 世

    dec_txt, _ = decode_ctc_with_spaces(probs, [20], chars)[0]
    assert dec_txt == "コーヒ減塩は 世"


def test_det_post_result_pad_top_and_concurrent_postprocess() -> None:
    model_dir = get_bundled_model_dir("medium")
    runner = StaticCoreMLRunner(
        det_path=model_dir / "PP-OCRv6_det_medium.onnx",
        rec_path=model_dir / "PP-OCRv6_rec_medium.onnx",
        model_variant="medium",
        force_cpu_providers=True,
        batch_size=2,
    )

    img = _render_subtitle_line("你好 世界")
    item = runner.prepare_det_item(img)
    assert item is not None
    bt = np.zeros((2, 3, item.bucket_h, item.bucket_w), dtype=np.float32)
    bt[0] = item.tensor_chw
    bt[1] = item.tensor_chw
    pred = runner.run_det_tensor(item.bucket_h, item.bucket_w, bt, worker_idx=0)
    assert pred.shape == (2, 1, item.bucket_h, item.bucket_w)

    post = runner.postprocess_det_map(pred[0:1], item, prob_map_size=(32, 192))
    assert isinstance(post, DetPostResult)
    assert (post.ori_h, post.ori_w) == img.shape[:2]
    assert len(post.boxes) >= 1
    assert len(post.boxes) == len(post.visuals)
    assert post.prob_map_u8.shape == (32, 192)
    assert post.prob_map_u8.dtype == np.uint8
    assert int(post.prob_map_u8.max()) > 128

    # Verify pad_top border cropping in prob_map_u8 on thin strips (ori_h <= 30)
    thin = np.zeros((28, 480, 3), dtype=np.uint8)
    thin_item = runner.prepare_det_item(thin)
    assert thin_item is not None and thin_item.pad_top > 0
    scale_y = thin_item.new_h / float(thin_item.work_h)
    y0 = int(round(thin_item.pad_top * scale_y))
    y1 = int(round((thin_item.pad_top + thin_item.ori_h) * scale_y))
    synth_pred = np.zeros((1, 1, thin_item.bucket_h, thin_item.bucket_w), dtype=np.float32)
    synth_pred[0, 0, :y0, : thin_item.new_w] = 1.0  # pad_top region only
    synth_pred[0, 0, y0:y1, : thin_item.new_w] = 0.2  # actual ROI strip
    synth_pred[0, 0, y1 : thin_item.new_h, : thin_item.new_w] = 1.0  # pad_bottom region
    thin_post = runner.postprocess_det_map(synth_pred, thin_item, prob_map_size=(32, 192))
    assert thin_post.prob_map_u8.shape == (32, 192)
    assert int(thin_post.prob_map_u8.max()) <= 60  # ~0.2 * 255 == 51, pad borders cropped out

    # Concurrent thread-safe DBPostProcess execution across 4 threads
    items_and_preds = [(pred[0:1], item) for _ in range(12)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent_res = list(
            pool.map(
                lambda pair: runner.postprocess_det_map(pair[0], pair[1]),
                items_and_preds,
            )
        )
    assert len(concurrent_res) == 12
    for r in concurrent_res:
        assert len(r.boxes) == len(post.boxes)
        assert np.array_equal(r.prob_map_u8, post.prob_map_u8)


def test_run_rec_probs_batch_parity_and_multibatch_workers() -> None:
    model_dir = get_bundled_model_dir("medium")
    runner = StaticCoreMLRunner(
        det_path=model_dir / "PP-OCRv6_det_medium.onnx",
        rec_path=model_dir / "PP-OCRv6_rec_medium.onnx",
        model_variant="medium",
        force_cpu_providers=True,
        batch_size=2,
        num_gpu_workers=2,
    )
    chars = runner.character_list
    assert len(chars) > 10000

    # Render frames and extract tight detected line crops via DetPostResult
    # across multiple width buckets & batches to verify exact parity with runner.run
    frames = [
        _render_jp_subtitle_line("減塩しょうゆ", width=640),
        _render_jp_subtitle_line("コーヒーを飲みます", width=800),
        _render_jp_subtitle_line("こんにちは 世界", width=800),
        _render_subtitle_line("Hello World", width=640),
        _render_subtitle_line("你好 世界", width=1024),
    ]
    det_crops: list[np.ndarray] = []
    expected_runs: list[tuple[str, float]] = []
    for frame in frames:
        item = runner.prepare_det_item(frame)
        assert item is not None
        pred = runner.run_det_tensor(
            item.bucket_h, item.bucket_w, item.tensor_chw[np.newaxis, ...], worker_idx=0
        )
        det_post = runner.postprocess_det_map(pred[0:1], item)
        assert len(det_post.boxes) == 1
        det_crops.append(get_rotate_crop_image(frame, det_post.boxes[0]))
        _, run_txts, run_scores = runner.run(frame)
        expected_runs.append((" ".join(run_txts), float(np.mean(run_scores))))

    # Insert an empty crop in the middle to verify graceful fallback & index order
    batch_inputs = [det_crops[0], det_crops[1], det_crops[2], det_crops[3], np.zeros((0, 0, 3), dtype=np.uint8), det_crops[4]]
    prob_outs = runner.run_rec_probs_batch(batch_inputs)
    assert len(prob_outs) == len(batch_inputs)

    valid_pairs = [
        (prob_outs[0], expected_runs[0]),
        (prob_outs[1], expected_runs[1]),
        (prob_outs[2], expected_runs[2]),
        (prob_outs[3], expected_runs[3]),
        (prob_outs[5], expected_runs[4]),
    ]
    for out, (exp_txt, exp_conf) in valid_pairs:
        assert isinstance(out, RecProbOutput)
        assert out.probs.dtype == np.float32
        assert out.probs.shape == (out.valid_steps, len(chars))
        assert np.allclose(out.probs.sum(axis=-1), 1.0, atol=1e-4)

        dec_txt, dec_conf = decode_ctc_with_spaces(
            out.probs[np.newaxis, ...], [out.valid_steps], chars
        )[0]
        assert dec_txt == exp_txt
        assert abs(dec_conf - exp_conf) < 1e-5

    # Empty crop fallback must still be valid (1, vocab_size) blank prob
    assert prob_outs[4].probs.shape == (1, len(chars))
    assert prob_outs[4].valid_steps == 1

    # 2D grayscale and 4-channel BGRA crops must normalize cleanly without axis mismatch
    gray_crop = cv2.cvtColor(det_crops[0], cv2.COLOR_BGR2GRAY)
    bgra_crop = cv2.cvtColor(det_crops[0], cv2.COLOR_BGR2BGRA)
    ch_outs = runner.run_rec_probs_batch([gray_crop, bgra_crop])
    assert len(ch_outs) == 2
    for ch_out in ch_outs:
        txt, _ = decode_ctc_with_spaces(
            ch_out.probs[np.newaxis, ...], [ch_out.valid_steps], chars
        )[0]
        assert txt == expected_runs[0][0]


def test_rec_session_lru_eviction_under_cpu_providers() -> None:
    assert MAX_CACHED_REC_SESSIONS == 2
    model_dir = get_bundled_model_dir("small")
    runner = StaticCoreMLRunner(
        det_path=model_dir / "PP-OCRv6_det_small.onnx",
        rec_path=model_dir / "PP-OCRv6_rec_small.onnx",
        model_variant="small",
        force_cpu_providers=True,
    )

    assert list(runner._rec_sessions.keys()) == [(192, 0)]
    assert runner._rec_session_order == [192]

    # Passing worker_idx=1 still normalizes to wid=0
    runner._get_rec_session_with_lock(320, worker_idx=1)
    assert set(runner._rec_sessions.keys()) == {(192, 0), (320, 0)}
    assert runner._rec_session_order == [192, 320]
    assert len(runner._rec_sessions) <= MAX_CACHED_REC_SESSIONS

    # Accessing 192 promotes it to MRU so 320 becomes the LRU eviction victim
    runner._get_rec_session_with_lock(192, worker_idx=0)
    assert runner._rec_session_order == [320, 192]

    runner._get_rec_session_with_lock(480, worker_idx=0)
    assert len(runner._rec_sessions) == MAX_CACHED_REC_SESSIONS
    assert set(runner._rec_sessions.keys()) == {(192, 0), (480, 0)}
    assert set(runner._rec_session_locks.keys()) == {(192, 0), (480, 0)}
    assert runner._rec_session_order == [192, 480]

    # Sequential run_rec_probs_batch across 4 distinct width buckets stays within LRU bound
    crops = [
        np.zeros((48, 120, 3), dtype=np.uint8),
        np.zeros((48, 240, 3), dtype=np.uint8),
        np.zeros((48, 400, 3), dtype=np.uint8),
        np.zeros((48, 560, 3), dtype=np.uint8),
    ]
    outs = runner.run_rec_probs_batch(crops)
    assert [o.bucket_w for o in outs] == [192, 320, 480, 640]
    assert len(runner._rec_sessions) <= MAX_CACHED_REC_SESSIONS
    assert runner._rec_session_order == [480, 640]
    assert runner.cached_rec_buckets == [480, 640]


def test_adaptive_rec_session_cache_capacity_by_ram(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_inf_sess = coreml_static_mod.ort.InferenceSession

    class _FakeCoreMLSession:
        def __init__(self, model_path: str, sess_options: object, providers: list[object]) -> None:
            self.is_det = "_det_" in Path(model_path).name

        def get_providers(self) -> list[str]:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = next(iter(feed.values()))
            b, _, h, w = arr.shape
            if self.is_det:
                return [np.zeros((b, 1, h, w), dtype=np.float32)]
            probs = np.zeros((b, max(1, w // 8), 18710), dtype=np.float32)
            probs[:, :, 0] = 1.0
            return [probs]

    def _fake_factory(model_path: str, sess_options: object = None, providers: object = None) -> object:
        if providers == ["CPUExecutionProvider"]:
            return real_inf_sess(model_path, sess_options=sess_options, providers=providers)
        return _FakeCoreMLSession(model_path, sess_options, list(providers))  # type: ignore[arg-type]

    monkeypatch.setattr(coreml_static_mod, "get_coreml_cache_root", lambda: tmp_path)
    monkeypatch.setattr(coreml_static_mod.ort, "InferenceSession", _fake_factory)

    model_dir = get_bundled_model_dir("small")
    det_path = model_dir / "PP-OCRv6_det_small.onnx"
    rec_path = model_dir / "PP-OCRv6_rec_small.onnx"

    # 32 GiB RAM -> caches all 5 Rec buckets for CoreML; CPU provider stays capped at 2
    monkeypatch.setattr(coreml_static_mod, "_get_total_ram_bytes", lambda: 32 * 1024**3)
    gpu_runner_hi = StaticCoreMLRunner(
        det_path=det_path, rec_path=rec_path, model_variant="small", force_cpu_providers=False
    )
    assert gpu_runner_hi.max_cached_rec_sessions == len(REC_WIDTH_BUCKETS) == 5
    for bw in REC_WIDTH_BUCKETS:
        gpu_runner_hi._get_rec_session_with_lock(bw, worker_idx=0)
    assert gpu_runner_hi.cached_rec_buckets == list(REC_WIDTH_BUCKETS)

    cpu_runner = StaticCoreMLRunner(
        det_path=det_path, rec_path=rec_path, model_variant="small", force_cpu_providers=True
    )
    assert cpu_runner.max_cached_rec_sessions == MAX_CACHED_REC_SESSIONS == 2

    # 8 GiB RAM -> keeps conservative cap of 2 even for CoreML
    monkeypatch.setattr(coreml_static_mod, "_get_total_ram_bytes", lambda: 8 * 1024**3)
    gpu_runner_lo = StaticCoreMLRunner(
        det_path=det_path, rec_path=rec_path, model_variant="small", force_cpu_providers=False
    )
    assert gpu_runner_lo.max_cached_rec_sessions == MAX_CACHED_REC_SESSIONS == 2


def test_downscale_crop_for_rec_and_preprocess_bit_exact_parity() -> None:
    import math

    rng = np.random.default_rng(42)
    heights = (20, 32, 48, 49, 96, 116, 151, 200)
    widths = (60, 192, 320, 480, 640, 1024, 1055, 1224, 1500, 2400)

    def _baseline_preprocess_rec_chw(crop_bgr: np.ndarray, bucket_w: int) -> tuple[np.ndarray, int]:
        h, w = crop_bgr.shape[:2]
        ratio = float(w) / float(max(1, h))
        resized_w = max(1, min(bucket_w, int(math.ceil(REC_IMG_HEIGHT * ratio))))
        resized = cv2.resize(crop_bgr, (resized_w, REC_IMG_HEIGHT))
        norm = (resized.astype(np.float32) * (1.0 / 255.0) - 0.5) / 0.5
        tensor = np.zeros((3, REC_IMG_HEIGHT, bucket_w), dtype=np.float32)
        tensor[:, :, :resized_w] = norm.transpose((2, 0, 1))
        return tensor, resized_w

    for h in heights:
        for w in widths:
            crop = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            orig_rw = _calc_rec_resized_w(h, w)
            orig_bw = select_rec_width_bucket(orig_rw)

            down = downscale_crop_for_rec(crop)
            dh, dw = down.shape[:2]
            assert dh <= REC_IMG_HEIGHT
            assert dw <= REC_WIDTH_BUCKETS[-1]
            assert down.base is None

            down_rw = _calc_rec_resized_w(dh, dw)
            down_bw = select_rec_width_bucket(down_rw)
            assert down_bw == orig_bw

            t_orig, rw_orig = preprocess_rec_chw(crop, orig_bw)
            t_down, rw_down = preprocess_rec_chw(down, down_bw)
            assert rw_down == rw_orig
            assert np.array_equal(t_orig, t_down)

            if h != REC_IMG_HEIGHT:
                t_base, rw_base = _baseline_preprocess_rec_chw(crop, orig_bw)
                assert rw_down == rw_base
                assert np.array_equal(t_down, t_base)


def test_static_runner_owned_probs_streaming_text_parity_and_session_release() -> None:
    model_dir = get_bundled_model_dir("small")
    runner = StaticCoreMLRunner(
        det_path=model_dir / "PP-OCRv6_det_small.onnx",
        rec_path=model_dir / "PP-OCRv6_rec_small.onnx",
        model_variant="small",
        force_cpu_providers=True,
    )
    chars = runner.character_list
    font = _load_font(40)

    def _mk_line(txt: str, width: int = 440, height: int = 120) -> np.ndarray:
        pil = Image.new("RGB", (width, height), color=(20, 24, 30))
        draw = ImageDraw.Draw(pil)
        draw.text((20, 30), txt, font=font, fill=(255, 255, 255))
        return np.asarray(pil)[:, :, ::-1].copy()

    crops = [
        _mk_line("你好世界", width=360, height=110),
        _mk_line("Hello World", width=460, height=110),
        np.zeros((0, 0, 3), dtype=np.uint8),
        _mk_line("字幕测试 2026", width=420, height=110),
    ]
    prob_outs = runner.run_rec_probs_batch(crops)
    assert len(prob_outs) == len(crops)
    for po in prob_outs:
        assert po.probs.base is None
        assert po.probs.flags["C_CONTIGUOUS"] is True

    # Streaming bucket iterator matches run_rec_probs_batch bit-for-bit on same bucket
    bw_stream = 192
    stream_crops = [crops[0], crops[2], crops[3]]
    streamed: list[RecProbOutput] = []
    for batch_outs in runner.iter_rec_probs_bucket(bw_stream, stream_crops):
        for po in batch_outs:
            assert po.probs.base is None
            assert po.probs.flags["C_CONTIGUOUS"] is True
        streamed.extend(batch_outs)
    assert len(streamed) == len(stream_crops)
    assert np.array_equal(streamed[0].probs, prob_outs[0].probs)
    assert streamed[1].probs.shape == (1, len(chars))
    assert np.array_equal(streamed[2].probs, prob_outs[3].probs)

    # Direct text decode matches run_rec_probs_batch + decode_ctc_with_spaces
    expected_texts = [
        decode_ctc_with_spaces(po.probs[np.newaxis, ...], [po.valid_steps], chars)[0]
        for po in prob_outs
    ]
    direct_texts = runner.run_rec_texts_batch(crops)
    assert len(direct_texts) == len(crops)
    assert direct_texts[0][0] == expected_texts[0][0] == "你好世界"
    assert abs(direct_texts[0][1] - expected_texts[0][1]) < 1e-6
    assert direct_texts[1][0] == expected_texts[1][0] == "Hello World"
    assert direct_texts[2] == ("", 0.0)
    assert direct_texts[3][0] == expected_texts[3][0] == "字幕测试 2026"

    # Populate multiple cached Det/Rec sessions, trim partially, then release completely
    runner._get_det_session_with_lock(256, 960, worker_idx=0)
    runner._get_rec_session_with_lock(320, worker_idx=0)
    assert len(runner._det_sessions) == 2
    assert len(runner._rec_sessions) == 2

    released_partial = runner.release_cached_sessions(keep_rec=1, keep_det=1)
    assert released_partial == 2
    assert len(runner._det_sessions) == 1
    assert len(runner._rec_sessions) == 1
    assert len(runner.cached_rec_buckets) == 1

    released_rest = runner.release_cached_sessions(keep_rec=0, keep_det=0)
    assert released_rest == 2
    assert runner._det_sessions == {}
    assert runner._rec_sessions == {}
    assert runner.cached_rec_buckets == []
    assert runner.release_cached_sessions(keep_rec=0, keep_det=0) == 0

    # Lazy reload after release continues to produce identical results
    reloaded_texts = runner.run_rec_texts_batch([crops[0]])
    assert reloaded_texts == [direct_texts[0]]
    assert len(runner._rec_sessions) == 1
