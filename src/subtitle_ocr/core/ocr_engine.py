"""Offline RapidOCR (PP-OCRv6 small/medium) wrapper with Apple GPU CoreML, Windows DirectML & CPU fallback."""

from __future__ import annotations

import json
import logging
import math
import sys
import threading
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.ch_ppocr_det.main import TextDetector
from rapidocr.utils.process_img import map_boxes_to_original

from ..config import get_bundled_model_dir
from ..constants import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_OCR_MODEL_VARIANT,
    MODEL_VARIANT_SHORT_LABELS,
    OCR_MODEL_VARIANTS,
)
from ..models import resolve_cpu_threads
from .coreml_static import (
    REC_IMG_HEIGHT,
    REC_WIDTH_BUCKETS,
    DetPostResult,
    PreparedDetItem,
    RecProbOutput,
    StaticCoreMLRunner,
    _calc_rec_resized_w,
    create_db_postprocess,
    decode_ctc_with_spaces,
    is_metal_gpu_available,
    normalize_rec_crop_bgr,
    preprocess_rec_chw,
    select_rec_width_bucket,
)
from .coreml_static import postprocess_det_map as _postprocess_det_map
from .coreml_static import prepare_det_item as _prepare_det_item
from .directml_static import DirectMLRunner
from .line_layout import render_lines
from .measurements import BoxVisualStats, extract_box_visual_stats
from .win_gpu import GPU_DEVICE_AUTO, GpuAdapterInfo, resolve_windows_gpu_order

_logger = logging.getLogger(__name__)


def group_boxes_reading_order(
    boxes: np.ndarray | list[Any],
    texts: tuple[str, ...] | list[str],
    scores: tuple[float, ...] | list[float],
    min_confidence: float,
) -> tuple[str, float]:
    """Filter boxes by confidence and group them into visual lines in reading order."""
    items: list[tuple[float, float, float, float, tuple[str, float]]] = []
    for box, txt, score in zip(boxes, texts, scores):
        cleaned = str(txt).strip()
        conf = float(score)
        if not cleaned or conf < min_confidence:
            continue

        pts = np.asarray(box, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 4:
            continue
        x1 = float(np.min(pts[:, 0]))
        x2 = float(np.max(pts[:, 0]))
        y1 = float(np.min(pts[:, 1]))
        y2 = float(np.max(pts[:, 1]))
        items.append((x1, y1, x2, y2, (cleaned, conf)))

    return render_lines(items)


class OcrEngine:
    """Thread-safe offline OCR wrapper supporting Apple GPU static CoreML, DirectML, and bounded CPU."""

    def __init__(
        self,
        use_gpu: bool = True,
        model_variant: str = DEFAULT_OCR_MODEL_VARIANT,
        cpu_threads: int = 0,
        model_dir: Path | None = None,
        gpu_device_id: int = GPU_DEVICE_AUTO,
    ) -> None:
        variant = model_variant if model_variant in OCR_MODEL_VARIANTS else DEFAULT_OCR_MODEL_VARIANT
        self.model_variant = variant
        self.model_display_name = MODEL_VARIANT_SHORT_LABELS[variant]
        self.model_dir = model_dir or get_bundled_model_dir(variant)
        self.requested_gpu = bool(use_gpu)
        self.requested_gpu_device_id = int(gpu_device_id)
        self.requested_cpu_threads = int(cpu_threads)
        self.resolved_cpu_threads = resolve_cpu_threads(cpu_threads)
        self.active_backend = f"CPU ({self.resolved_cpu_threads}线程)"
        self.active_gpu_adapter: GpuAdapterInfo | None = None
        self.fallback_reason: str | None = None

        self._det_path, self._rec_path, self._dict_path = self._resolve_model_files()
        self._static_coreml: StaticCoreMLRunner | None = None
        self._directml_runner: DirectMLRunner | None = None
        self._engine: RapidOCR | None = None
        self._cpu_lock = threading.Lock()
        self._db_local = threading.local()
        self._init_backend()

    @property
    def _gpu_runner(self) -> StaticCoreMLRunner | DirectMLRunner | None:
        return self._static_coreml or self._directml_runner

    @property
    def supports_async_gpu_pipeline(self) -> bool:
        """Return True when batched GPU runner (CoreML or DirectML) can run async pipeline."""
        return self._gpu_runner is not None

    @property
    def det_gpu_workers(self) -> int:
        """Return number of concurrent detection workers for active backend."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.num_gpu_workers
        return 1

    @property
    def character_list(self) -> list[str]:
        """Return CTC character vocabulary for active OCR backend."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.character_list
        assert self._engine is not None
        return list(self._engine._load_rec_model().postprocess_op.character)

    @property
    def preferred_batch_size(self) -> int:
        """Return preferred OCR frame batch size for current backend."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.batch_size
        return 1

    @property
    def cached_rec_buckets(self) -> list[int]:
        """Return currently cached recognition width buckets ordered LRU to MRU."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.cached_rec_buckets
        return []

    def _get_cpu_db_post(self) -> Any:
        db_post = getattr(self._db_local, "db_post", None)
        if db_post is None:
            db_post = create_db_postprocess()
            self._db_local.db_post = db_post
        return db_post

    def prepare_det_item(self, image_bgr: np.ndarray) -> PreparedDetItem | None:
        """Prepare a BGR ROI image for batched static detection inference."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.prepare_det_item(image_bgr)
        return _prepare_det_item(image_bgr)

    def det_batch_size_for_bucket(self, bucket_h: int, bucket_w: int) -> int:
        """Return detection batch size for a given ``(bucket_h, bucket_w)``."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.det_batch_size_for_bucket(bucket_h, bucket_w)
        return 1

    def rec_batch_size_for_bucket(self, bucket_w: int) -> int:
        """Return recognition batch size for ``bucket_w`` on active backend."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.rec_batch_size_for_bucket(bucket_w)
        assert self._engine is not None
        return max(1, int(self._engine._load_rec_model().rec_batch_num))

    def release_cached_sessions(self, *, keep_rec: int = 0, keep_det: int = 0) -> int:
        """Release idle cached GPU Det/Rec sessions to reclaim RAM/VRAM."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.release_cached_sessions(
                keep_rec=keep_rec, keep_det=keep_det
            )
        return 0

    def run_det_tensor(
        self,
        bucket_h: int,
        bucket_w: int,
        batch_tensor: np.ndarray,
        worker_idx: int = 0,
    ) -> np.ndarray:
        """Run detection model forward pass on a BCHW float32 tensor without CPU postprocessing."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.run_det_tensor(
                bucket_h, bucket_w, batch_tensor, worker_idx=worker_idx
            )
        if batch_tensor is None or len(batch_tensor) == 0:
            return np.zeros((0, 1, bucket_h, bucket_w), dtype=np.float32)
        assert self._engine is not None
        det_model = self._engine._load_det_model()
        inp = np.ascontiguousarray(batch_tensor, dtype=np.float32)
        with self._cpu_lock:
            pred = det_model.session(inp)
        return np.asarray(pred, dtype=np.float32)

    def postprocess_det_map(
        self,
        pred_single: np.ndarray,
        item: PreparedDetItem,
        prob_map_size: tuple[int, int] = (32, 192),
        *,
        lightweight: bool = False,
    ) -> DetPostResult:
        """Run thread-safe DBNet postprocessing and downsampled prob-map generation."""
        runner = self._gpu_runner
        if runner is not None:
            return runner.postprocess_det_map(
                pred_single, item, prob_map_size=prob_map_size, lightweight=lightweight
            )
        return _postprocess_det_map(
            self._get_cpu_db_post(),
            pred_single,
            item,
            prob_map_size=prob_map_size,
            lightweight=lightweight,
        )

    def detect_frame_raw(
        self,
        image_bgr: np.ndarray,
        prob_map_size: tuple[int, int] = (32, 192),
        *,
        lightweight: bool = False,
    ) -> DetPostResult:
        """Detect text boxes, visual stats, and downsampled prob map for one BGR ROI."""
        pm_h = max(1, int(prob_map_size[0]))
        pm_w = max(1, int(prob_map_size[1]))
        if image_bgr is None or image_bgr.size == 0:
            return DetPostResult(
                ori_h=0,
                ori_w=0,
                boxes=[],
                visuals=[],
                prob_map_u8=np.zeros((pm_h, pm_w), dtype=np.uint8),
            )

        ori_h, ori_w = image_bgr.shape[:2]
        item = self.prepare_det_item(image_bgr)
        if item is None:
            return DetPostResult(
                ori_h=ori_h,
                ori_w=ori_w,
                boxes=[],
                visuals=[],
                prob_map_u8=np.zeros((pm_h, pm_w), dtype=np.uint8),
            )

        if self._static_coreml is not None:
            bs = self.det_batch_size_for_bucket(item.bucket_h, item.bucket_w)
            bt = np.zeros((bs, 3, item.bucket_h, item.bucket_w), dtype=np.float32)
            bt[0] = item.tensor_chw
            pred = self.run_det_tensor(item.bucket_h, item.bucket_w, bt, worker_idx=0)
            return self.postprocess_det_map(
                pred[0:1], item, prob_map_size=(pm_h, pm_w), lightweight=lightweight
            )

        if self._directml_runner is not None:
            pred = self.run_det_tensor(
                item.bucket_h,
                item.bucket_w,
                item.tensor_chw[np.newaxis, ...],
                worker_idx=0,
            )
            return self.postprocess_det_map(
                pred[0:1], item, prob_map_size=(pm_h, pm_w), lightweight=lightweight
            )

        try:
            pred = self.run_det_tensor(
                item.bucket_h,
                item.bucket_w,
                item.tensor_chw[np.newaxis, ...],
                worker_idx=0,
            )
            return self.postprocess_det_map(
                pred[0:1], item, prob_map_size=(pm_h, pm_w), lightweight=lightweight
            )
        except Exception:
            _logger.exception("CPU run_det_tensor fallback triggered in detect_frame_raw")
            assert self._engine is not None
            with self._cpu_lock:
                ori_img = self._engine.load_img(image_bgr)
                img, op_record = self._engine.preprocess_img(ori_img)
                _, det_res = self._engine.detect_and_crop(img, op_record)
            if det_res.boxes is None or len(det_res.boxes) == 0:
                return DetPostResult(
                    ori_h=ori_h,
                    ori_w=ori_w,
                    boxes=[],
                    visuals=[],
                    prob_map_u8=np.zeros((pm_h, pm_w), dtype=np.uint8),
                )
            mapped = map_boxes_to_original(det_res.boxes, op_record, ori_h, ori_w)
            sorted_boxes = TextDetector.sorted_boxes(mapped)
            boxes: list[np.ndarray] = []
            visuals: list[BoxVisualStats] = []
            mask = np.zeros((ori_h, ori_w), dtype=np.uint8)
            for box in sorted_boxes:
                pts = np.asarray(box, dtype=np.float32).copy()
                pts[:, 0] = np.clip(pts[:, 0], 0.0, float(ori_w))
                pts[:, 1] = np.clip(pts[:, 1], 0.0, float(ori_h))
                bx1 = float(np.min(pts[:, 0]))
                bx2 = float(np.max(pts[:, 0]))
                by1 = float(np.min(pts[:, 1]))
                by2 = float(np.max(pts[:, 1]))
                if (bx2 - bx1) < 1.0 or (by2 - by1) < 1.0:
                    continue
                boxes.append(pts)
                visuals.append(
                    extract_box_visual_stats(image_bgr, bx1, by1, bx2, by2, lightweight=lightweight)
                )
                cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255)
            interp = cv2.INTER_AREA if (ori_h >= pm_h and ori_w >= pm_w) else cv2.INTER_LINEAR
            prob_map_u8 = cv2.resize(mask, (pm_w, pm_h), interpolation=interp).astype(np.uint8)
            return DetPostResult(
                ori_h=ori_h,
                ori_w=ori_w,
                boxes=boxes,
                visuals=visuals,
                prob_map_u8=prob_map_u8,
            )

    def _group_cpu_rec_crops(
        self, crops_bgr: Sequence[np.ndarray]
    ) -> tuple[dict[int, list[tuple[int, np.ndarray]]], list[int]]:
        by_bucket: dict[int, list[tuple[int, np.ndarray]]] = {}
        invalid_indices: list[int] = []
        for idx, crop in enumerate(crops_bgr):
            norm_crop = normalize_rec_crop_bgr(crop)
            if norm_crop is None:
                invalid_indices.append(idx)
                continue
            ch, cw = norm_crop.shape[:2]
            bucket_w = select_rec_width_bucket(_calc_rec_resized_w(ch, cw))
            by_bucket.setdefault(bucket_w, []).append((idx, norm_crop))
        return by_bucket, invalid_indices

    def _run_cpu_rec_minibatch(
        self, rec_model: Any, bucket_w: int, norm_crops: Sequence[np.ndarray]
    ) -> tuple[np.ndarray, list[int], list[int]]:
        chws: list[np.ndarray] = []
        actual_rws: list[int] = []
        for norm_crop in norm_crops:
            rec_chw, actual_rw = preprocess_rec_chw(norm_crop, bucket_w, REC_IMG_HEIGHT)
            chws.append(rec_chw)
            actual_rws.append(actual_rw)
        batch_tensor = np.stack(chws, axis=0).astype(np.float32)
        with self._cpu_lock:
            full_probs = rec_model.session(batch_tensor)
        probs_arr = np.asarray(full_probs, dtype=np.float32)
        del full_probs
        max_t = int(probs_arr.shape[1])
        valid_steps = [
            max(1, min(max_t, int(math.ceil(max_t * (arw / float(bucket_w))))))
            for arw in actual_rws
        ]
        return probs_arr, valid_steps, actual_rws

    @staticmethod
    def _empty_rec_prob(vocab_size: int) -> RecProbOutput:
        probs = np.zeros((1, max(1, vocab_size)), dtype=np.float32)
        probs[0, 0] = 1.0
        return RecProbOutput(
            probs=probs,
            valid_steps=1,
            resized_w=1,
            bucket_w=REC_WIDTH_BUCKETS[0],
        )

    def iter_rec_probs_bucket(
        self, bucket_w: int, crops_bgr: Iterable[np.ndarray]
    ) -> Iterator[list[RecProbOutput]]:
        """Stream crops sharing ``bucket_w`` through bounded mini-batches."""
        runner = self._gpu_runner
        if runner is not None:
            yield from runner.iter_rec_probs_bucket(bucket_w, crops_bgr)
            return

        assert self._engine is not None
        rec_model = self._engine._load_rec_model()
        vocab_size = len(rec_model.postprocess_op.character)
        bw = int(bucket_w)
        batch_num = max(1, int(rec_model.rec_batch_num))
        crop_iter = iter(crops_bgr)

        while True:
            slot_indices: list[int] = []
            valid_crops: list[np.ndarray] = []
            batch_outs: list[RecProbOutput | None] = []
            for _ in range(batch_num):
                try:
                    crop = next(crop_iter)
                except StopIteration:
                    break
                slot_idx = len(batch_outs)
                norm_crop = normalize_rec_crop_bgr(crop)
                if norm_crop is None:
                    batch_outs.append(self._empty_rec_prob(vocab_size))
                    continue
                slot_indices.append(slot_idx)
                valid_crops.append(norm_crop)
                batch_outs.append(None)

            if not batch_outs:
                break

            if valid_crops:
                probs_arr, valid_steps, actual_rws = self._run_cpu_rec_minibatch(
                    rec_model, bw, valid_crops
                )
                for row_i, (slot_idx, vt, actual_rw) in enumerate(
                    zip(slot_indices, valid_steps, actual_rws)
                ):
                    item_probs = np.array(probs_arr[row_i, :vt], dtype=np.float32, copy=True)
                    batch_outs[slot_idx] = RecProbOutput(
                        probs=item_probs,
                        valid_steps=vt,
                        resized_w=actual_rw,
                        bucket_w=bw,
                    )
                del probs_arr

            yield [
                out if out is not None else self._empty_rec_prob(vocab_size)
                for out in batch_outs
            ]

    def run_rec_texts_batch(
        self, crops_bgr: Sequence[np.ndarray]
    ) -> list[tuple[str, float]]:
        """Run bucketed batched recognition returning decoded ``(text, conf)`` without retaining logits."""
        if not crops_bgr:
            return []
        runner = self._gpu_runner
        if runner is not None:
            return runner.run_rec_texts_batch(crops_bgr)

        assert self._engine is not None
        rec_model = self._engine._load_rec_model()
        chars = list(rec_model.postprocess_op.character)
        batch_num = max(1, int(rec_model.rec_batch_num))
        results: list[tuple[str, float]] = [("", 0.0)] * len(crops_bgr)
        by_bucket, _ = self._group_cpu_rec_crops(crops_bgr)

        for bucket_w, items in by_bucket.items():
            for start in range(0, len(items), batch_num):
                chunk = items[start : start + batch_num]
                probs_arr, valid_steps, _ = self._run_cpu_rec_minibatch(
                    rec_model, bucket_w, [norm_crop for _, norm_crop in chunk]
                )
                decoded = decode_ctc_with_spaces(probs_arr, valid_steps, chars)
                for (orig_idx, _), (txt, conf) in zip(chunk, decoded):
                    results[orig_idx] = (txt, float(conf))
                del probs_arr

        return results

    def run_rec_probs_batch(self, crops_bgr: list[np.ndarray]) -> list[RecProbOutput]:
        """Run bucketed batched recognition and return owned per-crop CTC probability matrices."""
        if not crops_bgr:
            return []

        runner = self._gpu_runner
        if runner is not None:
            return runner.run_rec_probs_batch(crops_bgr)

        assert self._engine is not None
        rec_model = self._engine._load_rec_model()
        vocab_size = len(rec_model.postprocess_op.character)
        outputs: list[RecProbOutput | None] = [None] * len(crops_bgr)
        by_bucket, invalid_indices = self._group_cpu_rec_crops(crops_bgr)
        for idx in invalid_indices:
            outputs[idx] = self._empty_rec_prob(vocab_size)

        batch_num = max(1, int(rec_model.rec_batch_num))
        for bucket_w, items in by_bucket.items():
            for start in range(0, len(items), batch_num):
                chunk = items[start : start + batch_num]
                probs_arr, valid_steps, actual_rws = self._run_cpu_rec_minibatch(
                    rec_model, bucket_w, [norm_crop for _, norm_crop in chunk]
                )
                for local_i, ((orig_idx, _), vt, actual_rw) in enumerate(
                    zip(chunk, valid_steps, actual_rws)
                ):
                    item_probs = np.array(
                        probs_arr[local_i, :vt], dtype=np.float32, copy=True
                    )
                    outputs[orig_idx] = RecProbOutput(
                        probs=item_probs,
                        valid_steps=vt,
                        resized_w=actual_rw,
                        bucket_w=bucket_w,
                    )
                del probs_arr

        return [
            out if out is not None else self._empty_rec_prob(vocab_size)
            for out in outputs
        ]

    def _resolve_model_files(self) -> tuple[Path, Path, Path | None]:
        manifest_path = self.model_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"未找到离线 OCR 模型清单文件：{manifest_path}。"
                "请先运行 scripts/download_models.py 下载 PP-OCRv6 模型。"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        det_path = self.model_dir / manifest["det"]
        rec_path = self.model_dir / manifest["rec"]
        dict_name = manifest.get("dict")
        dict_path = (self.model_dir / dict_name) if dict_name else None

        for required in (det_path, rec_path):
            if not required.exists() or required.stat().st_size == 0:
                raise FileNotFoundError(f"离线 OCR 模型文件缺失或为空：{required}")
        if dict_path is not None and not dict_path.exists():
            raise FileNotFoundError(f"离线 OCR 字典文件缺失：{dict_path}")

        return det_path, rec_path, dict_path

    def _build_rapidocr_params(self, enable_dml: bool) -> dict[str, Any]:
        model_type_enum = ModelType.SMALL if self.model_variant == "small" else ModelType.MEDIUM

        params: dict[str, Any] = {
            "Global.use_det": True,
            "Global.use_cls": False,
            "Global.use_rec": True,
            "Global.log_level": "error",
            "Global.text_score": 0.0,  # Strictly enforce min_confidence in OcrEngine.recognize
            "Global.model_root_dir": str(self.model_dir),
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": model_type_enum,
            "Det.lang_type": LangDet.MULTI,
            "Det.model_path": str(self._det_path),
            "Det.limit_type": "max",
            "Det.limit_side_len": 960,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": model_type_enum,
            "Rec.lang_type": LangRec.CH,
            "Rec.model_path": str(self._rec_path),
            "EngineConfig.onnxruntime.intra_op_num_threads": self.resolved_cpu_threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.use_coreml": False,
            "EngineConfig.onnxruntime.use_dml": bool(enable_dml),
            "EngineConfig.onnxruntime.use_cuda": False,
        }
        if self._dict_path is not None:
            params["Rec.rec_keys_path"] = str(self._dict_path)

        return params

    def _create_cpu_or_dml_rapidocr(self, enable_dml: bool) -> tuple[RapidOCR, str]:
        engine = RapidOCR(params=self._build_rapidocr_params(enable_dml=enable_dml))
        warmup = np.full((64, 256, 3), 240, dtype=np.uint8)
        warmup[20:44, 40:216] = 20
        _ = engine(warmup)

        det_providers = list(engine._load_det_model().session.session.get_providers())
        rec_providers = list(engine._load_rec_model().session.session.get_providers())
        providers = set(det_providers) | set(rec_providers)

        if enable_dml and "DmlExecutionProvider" in providers:
            return engine, "DirectML (GPU)"
        if enable_dml:
            return engine, f"CPU ({self.resolved_cpu_threads}线程，GPU不可用已回退)"
        return engine, f"CPU ({self.resolved_cpu_threads}线程)"

    def _init_backend(self) -> None:
        if self.requested_gpu and sys.platform == "darwin":
            if is_metal_gpu_available():
                try:
                    self._static_coreml = StaticCoreMLRunner(
                        det_path=self._det_path,
                        rec_path=self._rec_path,
                        model_variant=self.model_variant,
                        dict_path=self._dict_path,
                    )
                    self.active_backend = "CoreML MLProgram (Apple GPU)"
                    return
                except Exception as exc:
                    self.fallback_reason = str(exc)
                    self._static_coreml = None
                    self._engine, _ = self._create_cpu_or_dml_rapidocr(enable_dml=False)
                    self.active_backend = f"CPU ({self.resolved_cpu_threads}线程，GPU回退)"
                    return

            self.fallback_reason = "Metal GPU 不可用"
            self._engine, _ = self._create_cpu_or_dml_rapidocr(enable_dml=False)
            self.active_backend = f"CPU ({self.resolved_cpu_threads}线程，GPU不可用已回退)"
            return

        if self.requested_gpu and sys.platform == "win32":
            adapters = resolve_windows_gpu_order(preferred_device_id=self.requested_gpu_device_id)
            candidates: list[tuple[int, GpuAdapterInfo | None]] = [
                (adapter.device_id, adapter) for adapter in adapters
            ]
            if not candidates and self.requested_gpu_device_id >= 0:
                candidates.append((self.requested_gpu_device_id, None))

            if not candidates:
                self.fallback_reason = "未检测到可用的硬件 GPU"
                self._engine, _ = self._create_cpu_or_dml_rapidocr(enable_dml=False)
                self.active_backend = f"CPU ({self.resolved_cpu_threads}线程，GPU不可用已回退)"
                return

            last_exc: Exception | None = None
            for dev_id, adapter in candidates:
                try:
                    self._directml_runner = DirectMLRunner(
                        det_path=self._det_path,
                        rec_path=self._rec_path,
                        model_variant=self.model_variant,
                        dict_path=self._dict_path,
                        device_id=dev_id,
                        adapter=adapter,
                    )
                    self.active_gpu_adapter = adapter
                    if adapter is not None:
                        self.active_backend = f"DirectML ({adapter.name})"
                    else:
                        self.active_backend = f"DirectML (GPU {dev_id})"
                    return
                except Exception as exc:
                    last_exc = exc
                    self._directml_runner = None
                    self.active_gpu_adapter = None

            self.fallback_reason = str(last_exc) if last_exc is not None else "DirectML 初始化失败"
            self._engine, _ = self._create_cpu_or_dml_rapidocr(enable_dml=False)
            self.active_backend = f"CPU ({self.resolved_cpu_threads}线程，GPU回退)"
            return

        self._engine, self.active_backend = self._create_cpu_or_dml_rapidocr(enable_dml=False)

    def _recognize_via_rapidocr_raw(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]:
        assert self._engine is not None
        with self._cpu_lock:
            try:
                ori_img = self._engine.load_img(image_bgr)
                img, op_record = self._engine.preprocess_img(ori_img)
                cropped_img_list, det_res = self._engine.detect_and_crop(img, op_record)
                if det_res.boxes is None or len(det_res.boxes) == 0 or not cropped_img_list:
                    return None, (), ()

                ori_h, ori_w = ori_img.shape[:2]
                boxes = map_boxes_to_original(det_res.boxes, op_record, ori_h, ori_w)

                rec_model = self._engine._load_rec_model()
                img_list = cropped_img_list
                width_list = [crop.shape[1] / float(max(1, crop.shape[0])) for crop in img_list]
                indices = np.argsort(np.array(width_list))
                img_num = len(img_list)
                rec_results: list[tuple[str, float]] = [("", 0.0)] * img_num

                batch_num = max(1, int(rec_model.rec_batch_num))
                chars = rec_model.postprocess_op.character

                for beg in range(0, img_num, batch_num):
                    end = min(img_num, beg + batch_num)
                    max_wh_ratio = 1.0
                    wh_ratios: list[float] = []
                    for ino in range(beg, end):
                        ch, cw = img_list[int(indices[ino])].shape[:2]
                        wh_ratio = cw / float(max(1, ch))
                        max_wh_ratio = max(max_wh_ratio, wh_ratio)
                        wh_ratios.append(wh_ratio)

                    norm_batch = np.concatenate(
                        [
                            rec_model.resize_norm_img(
                                img_list[int(indices[ino])], max_wh_ratio
                            )[np.newaxis, :]
                            for ino in range(beg, end)
                        ]
                    ).astype(np.float32)

                    logits = rec_model.session(norm_batch)
                    max_t = logits.shape[1]
                    valid_steps = [
                        max(1, int(math.ceil(max_t * (wr / max(1e-6, max_wh_ratio)))))
                        for wr in wh_ratios
                    ]
                    decoded = decode_ctc_with_spaces(logits, valid_steps, chars)
                    for rno, (txt, conf) in enumerate(decoded):
                        rec_results[int(indices[beg + rno])] = (txt, conf)

                txts, scores = zip(*rec_results)
                return boxes, tuple(str(t) for t in txts), tuple(float(s) for s in scores)
            except Exception:
                res = self._engine(image_bgr)
                if res is None or res.boxes is None or res.txts is None or res.scores is None:
                    return None, (), ()
                return res.boxes, tuple(str(t) for t in res.txts), tuple(float(s) for s in res.scores)

    def _recognize_via_rapidocr(self, image_bgr: np.ndarray, min_confidence: float) -> tuple[str, float]:
        boxes, txts, scores = self._recognize_via_rapidocr_raw(image_bgr)
        if boxes is None or not txts or not scores:
            return "", 0.0
        return group_boxes_reading_order(
            boxes=boxes,
            texts=txts,
            scores=scores,
            min_confidence=min_confidence,
        )

    def recognize(
        self, image_bgr: np.ndarray, min_confidence: float = DEFAULT_MIN_CONFIDENCE
    ) -> tuple[str, float]:
        """Run OCR on a cropped BGR image and return ``(text, mean_confidence)``."""
        if image_bgr is None or image_bgr.size == 0:
            return "", 0.0

        runner = self._gpu_runner
        if runner is not None:
            boxes, txts, scores = runner.run(image_bgr)
            if boxes is None or not txts or not scores:
                return "", 0.0
            return group_boxes_reading_order(
                boxes=boxes,
                texts=txts,
                scores=scores,
                min_confidence=min_confidence,
            )

        return self._recognize_via_rapidocr(image_bgr, min_confidence)

    def recognize_batch(
        self, images_bgr: list[np.ndarray], min_confidence: float = DEFAULT_MIN_CONFIDENCE
    ) -> list[tuple[str, float]]:
        """Run OCR across a batch of BGR crops and return ``[(text, confidence), ...]``."""
        if not images_bgr:
            return []

        runner = self._gpu_runner
        if runner is not None:
            batch_out = runner.run_batch(images_bgr)
            results: list[tuple[str, float]] = []
            for boxes, txts, scores in batch_out:
                if boxes is None or not txts or not scores:
                    results.append(("", 0.0))
                else:
                    results.append(
                        group_boxes_reading_order(
                            boxes=boxes,
                            texts=txts,
                            scores=scores,
                            min_confidence=min_confidence,
                        )
                    )
            return results

        return [self.recognize(img, min_confidence=min_confidence) for img in images_bgr]
