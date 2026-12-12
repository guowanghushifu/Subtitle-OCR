"""Offline RapidOCR (PP-OCRv6 small/medium) wrapper with static Apple GPU CoreML & CPU fallback."""

from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.utils.process_img import map_boxes_to_original

from ..config import get_bundled_model_dir
from ..constants import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_OCR_MODEL_VARIANT,
    MODEL_VARIANT_SHORT_LABELS,
    OCR_MODEL_VARIANTS,
)
from ..models import resolve_cpu_threads
from .box_filter import (
    BoxFeature,
    extract_box_features,
    group_items_into_lines,
    is_cjk_char,
    join_same_line_segments,
)
from .coreml_static import StaticCoreMLRunner, decode_ctc_with_spaces, is_metal_gpu_available

_is_cjk_char = is_cjk_char
_join_same_line_segments = join_same_line_segments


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

    if not items:
        return "", 0.0

    lines = group_items_into_lines(items)
    rendered_lines: list[str] = []
    confs: list[float] = []
    for line in lines:
        line_text = join_same_line_segments(
            [(x[0], x[2], max(1.0, x[3] - x[1]), x[4][0]) for x in line]
        )
        if line_text:
            rendered_lines.append(line_text)
            confs.extend(x[4][1] for x in line)

    if not rendered_lines:
        return "", 0.0

    mean_conf = float(sum(confs) / len(confs))
    if mean_conf < min_confidence:
        return "", 0.0

    return "\n".join(rendered_lines), mean_conf


class OcrEngine:
    """Thread-safe offline OCR wrapper supporting Apple GPU static CoreML, DirectML, and bounded CPU."""

    def __init__(
        self,
        use_gpu: bool = True,
        model_variant: str = DEFAULT_OCR_MODEL_VARIANT,
        cpu_threads: int = 0,
        model_dir: Path | None = None,
    ) -> None:
        variant = model_variant if model_variant in OCR_MODEL_VARIANTS else DEFAULT_OCR_MODEL_VARIANT
        self.model_variant = variant
        self.model_display_name = MODEL_VARIANT_SHORT_LABELS[variant]
        self.model_dir = model_dir or get_bundled_model_dir(variant)
        self.requested_gpu = bool(use_gpu)
        self.requested_cpu_threads = int(cpu_threads)
        self.resolved_cpu_threads = resolve_cpu_threads(cpu_threads)
        self.active_backend = f"CPU ({self.resolved_cpu_threads}线程)"
        self.fallback_reason: str | None = None

        self._det_path, self._rec_path, self._dict_path = self._resolve_model_files()
        self._static_coreml: StaticCoreMLRunner | None = None
        self._engine: RapidOCR | None = None
        self._cpu_lock = threading.Lock()
        self._init_backend()

    @property
    def supports_async_gpu_pipeline(self) -> bool:
        """Return True when batched static CoreML runner can run 3-stage async GPU pipeline."""
        return self._static_coreml is not None

    @property
    def preferred_batch_size(self) -> int:
        """Return preferred OCR frame batch size for current backend."""
        if self._static_coreml is not None:
            return self._static_coreml.batch_size
        return 1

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
            try:
                self._engine, self.active_backend = self._create_cpu_or_dml_rapidocr(enable_dml=True)
                return
            except Exception as exc:
                self.fallback_reason = str(exc)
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

        if self._static_coreml is not None:
            boxes, txts, scores = self._static_coreml.run(image_bgr)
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

        if self._static_coreml is not None:
            batch_out = self._static_coreml.run_batch(images_bgr)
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

    def recognize_boxes(
        self, image_bgr: np.ndarray, min_confidence: float = DEFAULT_MIN_CONFIDENCE
    ) -> list[BoxFeature]:
        """Run OCR on one BGR ROI crop and return normalized ``BoxFeature`` objects."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        if self._static_coreml is not None:
            return self._static_coreml.run_batch_features(
                [image_bgr], min_confidence=min_confidence
            )[0]

        boxes, txts, scores = self._recognize_via_rapidocr_raw(image_bgr)
        if boxes is None or not txts or not scores:
            return []
        return extract_box_features(
            image_bgr=image_bgr,
            boxes=boxes,
            texts=txts,
            scores=scores,
            min_confidence=min_confidence,
        )

    def recognize_boxes_batch(
        self, images_bgr: list[np.ndarray], min_confidence: float = DEFAULT_MIN_CONFIDENCE
    ) -> list[list[BoxFeature]]:
        """Run OCR across a batch of BGR ROI crops and return ``BoxFeature`` lists."""
        if not images_bgr:
            return []

        if self._static_coreml is not None:
            return self._static_coreml.run_batch_features(
                images_bgr, min_confidence=min_confidence
            )

        return [
            self.recognize_boxes(img, min_confidence=min_confidence) for img in images_bgr
        ]
