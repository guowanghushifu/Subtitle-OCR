"""Static-shape CoreML MLProgram runner for Apple Silicon GPU acceleration."""

from __future__ import annotations

import ctypes
import math
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from rapidocr.ch_ppocr_det.main import TextDetector
from rapidocr.ch_ppocr_det.utils import DBPostProcess
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode
from rapidocr.utils.process_img import get_rotate_crop_image

from .box_filter import (
    BoxFeature,
    BoxVisualStats,
    build_box_feature,
    extract_box_visual_stats,
)

DET_BUCKETS: tuple[tuple[int, int], ...] = ((160, 960), (256, 960), (512, 960))
REC_IMG_HEIGHT = 48
REC_WIDTH_BUCKETS: tuple[int, ...] = (192, 320, 480, 640, 1024)
COREML_BATCH_SIZE = 8
SPACE_RECOVER_PROB_THRESH = 0.02
SPACE_RECOVER_WIDE_GAP_COLS = 6
SPACE_RECOVER_WIDE_GAP_PROB_THRESH = 0.005
_CJK_PUNCT_NO_SPACE = frozenset("，。！？；：、（）【】《》「」『』“”‘’—…·～")


@dataclass(slots=True)
class PreparedDetItem:
    """Preprocessed ROI crop ready for batched static detection inference."""

    work_img: np.ndarray
    tensor_chw: np.ndarray
    ori_h: int
    ori_w: int
    work_h: int
    work_w: int
    new_h: int
    new_w: int
    pad_top: int
    bucket_h: int
    bucket_w: int


@dataclass(slots=True)
class _RecCropItem:
    frame_idx: int
    box_idx: int
    mapped_box: np.ndarray
    tensor_chw: np.ndarray
    resized_w: int
    visual: BoxVisualStats


@dataclass(slots=True)
class DetStageOutput:
    """Detection boxes and cropped recognition tensors grouped by static width bucket."""

    num_frames: int
    frame_shapes: list[tuple[int, int]] = field(default_factory=list)
    rec_batches_by_bucket: dict[int, list[_RecCropItem]] = field(default_factory=dict)


def is_metal_gpu_available() -> bool:
    """Return True when macOS Metal default GPU device is accessible."""
    if sys.platform != "darwin":
        return False
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        dev = metal.MTLCreateSystemDefaultDevice()
        return bool(dev)
    except Exception:
        return False


def get_coreml_cache_root() -> Path:
    """Return a writable cache directory for compiled CoreML MLProgram artifacts."""
    preferred = Path.home() / "Library" / "Caches" / "SubtitleOCR" / "coreml_cache"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_check"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "SubtitleOCR_coreml_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def select_det_bucket(height: int, width: int) -> tuple[int, int]:
    """Select smallest static (H, W) bucket fitting aspect ratio of cropped ROI."""
    aspect = float(max(1, height)) / float(max(1, width))
    for bh, bw in DET_BUCKETS[:-1]:
        if aspect <= (float(bh) / float(bw)):
            return (bh, bw)
    return DET_BUCKETS[-1]


def select_rec_width_bucket(resized_w: int) -> int:
    """Select smallest static recognition width bucket >= resized_w (clamped to max bucket)."""
    for bucket_w in REC_WIDTH_BUCKETS:
        if resized_w <= bucket_w:
            return bucket_w
    return REC_WIDTH_BUCKETS[-1]


def preprocess_det_chw(
    img_bgr: np.ndarray, bucket_h: int, bucket_w: int
) -> tuple[np.ndarray, int, int]:
    """Aspect-preserving resize + top-left zero-pad into (3, bucket_h, bucket_w)."""
    ori_h, ori_w = img_bgr.shape[:2]
    scale = min(2.0, min(bucket_w / max(1, ori_w), bucket_h / max(1, ori_h)))
    new_w = max(1, min(bucket_w, int(round(ori_w * scale))))
    new_h = max(1, min(bucket_h, int(round(ori_h * scale))))

    resized = cv2.resize(img_bgr, (new_w, new_h))
    norm = (resized.astype(np.float32) * (1.0 / 255.0) - 0.5) / 0.5
    tensor = np.zeros((3, bucket_h, bucket_w), dtype=np.float32)
    tensor[:, :new_h, :new_w] = norm.transpose((2, 0, 1))
    return tensor, new_h, new_w


def preprocess_det_static(
    img_bgr: np.ndarray, bucket_h: int, bucket_w: int
) -> tuple[np.ndarray, int, int]:
    """Aspect-preserving resize + top-left zero-pad into (1, 3, bucket_h, bucket_w)."""
    tensor_chw, new_h, new_w = preprocess_det_chw(img_bgr, bucket_h, bucket_w)
    return tensor_chw[np.newaxis, ...], new_h, new_w


def preprocess_rec_chw(
    crop_bgr: np.ndarray, bucket_w: int, img_h: int = REC_IMG_HEIGHT
) -> tuple[np.ndarray, int]:
    """Resize cropped text line to height ``img_h`` and zero-pad right into (3, img_h, bucket_w)."""
    h, w = crop_bgr.shape[:2]
    ratio = float(w) / float(max(1, h))
    resized_w = max(1, min(bucket_w, int(math.ceil(img_h * ratio))))

    resized = cv2.resize(crop_bgr, (resized_w, img_h))
    norm = (resized.astype(np.float32) * (1.0 / 255.0) - 0.5) / 0.5
    tensor = np.zeros((3, img_h, bucket_w), dtype=np.float32)
    tensor[:, :, :resized_w] = norm.transpose((2, 0, 1))
    return tensor, resized_w


def preprocess_rec_static(
    crop_bgr: np.ndarray, bucket_w: int, img_h: int = REC_IMG_HEIGHT
) -> np.ndarray:
    """Resize cropped text line to height ``img_h`` and zero-pad right to (1, 3, img_h, bucket_w)."""
    tensor_chw, _ = preprocess_rec_chw(crop_bgr, bucket_w, img_h)
    return tensor_chw[np.newaxis, ...]


def decode_ctc_with_spaces(
    logits: np.ndarray,
    valid_steps: list[int],
    character: list[str],
    space_prob_thresh: float = SPACE_RECOVER_PROB_THRESH,
) -> list[tuple[str, float]]:
    """Decode CTC logits while recovering spaces suppressed by the blank token.

    For PP-OCRv6 multilingual recognition, inter-word spaces (especially in CJK
    subtitles) often sit inside multi-column blank spans where the space token
    ranks second behind ``blank``. Checking peak space probability in blank
    gaps recovers real spaces without distorting non-space character confidence.
    """
    if logits is None or len(logits) == 0:
        return []

    preds_idx = logits.argmax(axis=-1)
    preds_prob = np.take_along_axis(logits, preds_idx[..., None], axis=-1)[..., 0]

    space_idx = len(character) - 1 if character and character[-1] == " " else -1
    space_probs = logits[:, :, space_idx] if space_idx >= 0 else None
    max_t = logits.shape[1]

    results: list[tuple[str, float]] = []
    for i in range(len(preds_idx)):
        vt = max(1, min(max_t, int(valid_steps[i])))
        token_indices = preds_idx[i, :vt]
        token_probs = preds_prob[i, :vt]

        selection = np.ones(len(token_indices), dtype=bool)
        if len(token_indices) > 1:
            selection[1:] = token_indices[1:] != token_indices[:-1]
        selection &= token_indices != 0

        cols = np.where(selection)[0]
        if len(cols) == 0:
            results.append(("", 0.0))
            continue

        chars = [character[int(token_indices[c])] for c in cols]
        confs = [float(token_probs[c]) for c in cols]

        out_parts: list[str] = []
        last_idx = len(cols) - 1
        for k, ch in enumerate(chars):
            out_parts.append(ch)
            if (
                space_probs is not None
                and k < last_idx
                and ch != " "
                and chars[k + 1] != " "
                and ch not in _CJK_PUNCT_NO_SPACE
                and chars[k + 1] not in _CJK_PUNCT_NO_SPACE
            ):
                c1 = int(cols[k])
                c2 = int(cols[k + 1])
                gap_cols = c2 - c1
                if gap_cols > 1:
                    eff_thresh = (
                        min(space_prob_thresh, SPACE_RECOVER_WIDE_GAP_PROB_THRESH)
                        if gap_cols >= SPACE_RECOVER_WIDE_GAP_COLS
                        else space_prob_thresh
                    )
                    max_sp = float(space_probs[i, c1 + 1 : c2].max())
                    if max_sp >= eff_thresh:
                        out_parts.append(" ")

        clean_txt = "".join(out_parts).strip()
        if not clean_txt:
            results.append(("", 0.0))
            continue

        mean_conf = float(sum(confs) / len(confs))
        results.append((clean_txt, mean_conf))

    return results


def _inspect_model_input_and_chars(model_path: Path) -> tuple[str, list[Any], list[str] | None]:
    so = ort.SessionOptions()
    so.log_severity_level = 4
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    meta_map = sess.get_modelmeta().custom_metadata_map
    char_list = meta_map["character"].splitlines() if "character" in meta_map else None
    return inp.name, list(inp.shape), char_list


class StaticCoreMLRunner:
    """Runs PP-OCRv6 det & rec using batched static-shape CoreML MLProgram buckets."""

    def __init__(
        self,
        det_path: Path,
        rec_path: Path,
        model_variant: str,
        dict_path: Path | None = None,
        force_cpu_providers: bool = False,
        batch_size: int | None = None,
    ) -> None:
        self.det_path = det_path
        self.rec_path = rec_path
        self.model_variant = model_variant
        self.dict_path = dict_path
        self.force_cpu_providers = force_cpu_providers
        if batch_size is None:
            self.batch_size = 1 if force_cpu_providers else COREML_BATCH_SIZE
        else:
            self.batch_size = max(1, int(batch_size))

        self.cache_root = get_coreml_cache_root()
        self._det_lock = threading.Lock()
        self._rec_lock = threading.Lock()
        self._db_lock = threading.Lock()

        self._det_input_name, self._det_shape_template, _ = _inspect_model_input_and_chars(det_path)
        self._rec_input_name, self._rec_shape_template, char_list = _inspect_model_input_and_chars(
            rec_path
        )

        self._db_post = DBPostProcess(
            thresh=0.3,
            box_thresh=0.5,
            max_candidates=1000,
            unclip_ratio=1.6,
            use_dilation=True,
            score_mode="fast",
        )
        self._ctc_decode = CTCLabelDecode(
            character=char_list,
            character_path=dict_path if char_list is None else None,
        )

        self._det_sessions: dict[tuple[int, int], ort.InferenceSession] = {}
        self._rec_sessions: dict[int, ort.InferenceSession] = {}

        self._warmup()

    def _build_session(
        self,
        model_path: Path,
        shape_template: list[Any],
        fixed_shape: tuple[int, ...],
        cache_tag: str,
    ) -> ort.InferenceSession:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")

        for dim_spec, fixed_val in zip(shape_template, fixed_shape):
            if isinstance(dim_spec, str):
                so.add_free_dimension_override_by_name(dim_spec, int(fixed_val))

        if self.force_cpu_providers:
            providers: list[Any] = ["CPUExecutionProvider"]
        else:
            cache_dir = self.cache_root / cache_tag
            cache_dir.mkdir(parents=True, exist_ok=True)
            ep_cfg = {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": "ALL",
                "RequireStaticInputShapes": "1",
                "AllowLowPrecisionAccumulationOnGPU": "1",
                "SpecializationStrategy": "FastPrediction",
                "ModelCacheDirectory": str(cache_dir),
            }
            providers = [("CoreMLExecutionProvider", ep_cfg), "CPUExecutionProvider"]

        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        if not self.force_cpu_providers:
            active = set(sess.get_providers())
            if "CoreMLExecutionProvider" not in active:
                raise RuntimeError(
                    f"CoreMLExecutionProvider unavailable for {model_path.name}: {active}"
                )
        return sess

    def _get_det_session(self, bucket_h: int, bucket_w: int) -> ort.InferenceSession:
        key = (bucket_h, bucket_w)
        sess = self._det_sessions.get(key)
        if sess is not None:
            return sess
        with self._det_lock:
            sess = self._det_sessions.get(key)
            if sess is None:
                sess = self._build_session(
                    self.det_path,
                    self._det_shape_template,
                    (self.batch_size, 3, bucket_h, bucket_w),
                    f"{self.model_variant}_det_b{self.batch_size}_{bucket_h}x{bucket_w}",
                )
                self._det_sessions[key] = sess
            return sess

    def _get_rec_session(self, bucket_w: int) -> ort.InferenceSession:
        sess = self._rec_sessions.get(bucket_w)
        if sess is not None:
            return sess
        with self._rec_lock:
            sess = self._rec_sessions.get(bucket_w)
            if sess is None:
                sess = self._build_session(
                    self.rec_path,
                    self._rec_shape_template,
                    (self.batch_size, 3, REC_IMG_HEIGHT, bucket_w),
                    f"{self.model_variant}_rec_b{self.batch_size}_{REC_IMG_HEIGHT}x{bucket_w}",
                )
                self._rec_sessions[bucket_w] = sess
            return sess

    def _warmup(self) -> None:
        det_h, det_w = DET_BUCKETS[0]
        det_sess = self._get_det_session(det_h, det_w)
        det_dummy = np.zeros((self.batch_size, 3, det_h, det_w), dtype=np.float32)
        det_sess.run(None, {self._det_input_name: det_dummy})

        rec_w = REC_WIDTH_BUCKETS[0]
        rec_sess = self._get_rec_session(rec_w)
        rec_dummy = np.zeros((self.batch_size, 3, REC_IMG_HEIGHT, rec_w), dtype=np.float32)
        rec_sess.run(None, {self._rec_input_name: rec_dummy})

    def prepare_det_item(self, image_bgr: np.ndarray) -> PreparedDetItem | None:
        """Prepare a single BGR ROI frame for batched detection inference."""
        if image_bgr is None or image_bgr.size == 0:
            return None

        ori_h, ori_w = image_bgr.shape[:2]
        pad_top = 0
        work_img = image_bgr

        # Give very thin single-line strips comfortable vertical padding so DBNet preserves text
        if ori_h <= 30 or (ori_w / max(1, ori_h)) > 10.0:
            pad_each = max(16, (48 - ori_h) // 2)
            work_img = cv2.copyMakeBorder(
                image_bgr, pad_each, pad_each, 0, 0, cv2.BORDER_REPLICATE
            )
            pad_top = pad_each

        work_h, work_w = work_img.shape[:2]
        bucket_h, bucket_w = select_det_bucket(work_h, work_w)
        tensor_chw, new_h, new_w = preprocess_det_chw(work_img, bucket_h, bucket_w)
        return PreparedDetItem(
            work_img=work_img,
            tensor_chw=tensor_chw,
            ori_h=ori_h,
            ori_w=ori_w,
            work_h=work_h,
            work_w=work_w,
            new_h=new_h,
            new_w=new_w,
            pad_top=pad_top,
            bucket_h=bucket_h,
            bucket_w=bucket_w,
        )

    def run_det_stage(
        self, bucket_h: int, bucket_w: int, items: list[PreparedDetItem]
    ) -> DetStageOutput:
        """Run batched detection + DBPostProcess + crop preprocessing for items sharing a bucket."""
        det_out = DetStageOutput(
            num_frames=len(items),
            frame_shapes=[(item.ori_h, item.ori_w) for item in items],
        )
        if not items:
            return det_out

        det_sess = self._get_det_session(bucket_h, bucket_w)
        bs = self.batch_size

        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            batch_tensor = np.zeros((bs, 3, bucket_h, bucket_w), dtype=np.float32)
            for i, item in enumerate(chunk):
                batch_tensor[i] = item.tensor_chw

            det_pred = det_sess.run(None, {self._det_input_name: batch_tensor})[0]

            for local_i, item in enumerate(chunk):
                frame_idx = start + local_i
                pred_single = det_pred[local_i : local_i + 1, :, : item.new_h, : item.new_w]
                with self._db_lock:
                    raw_boxes, _ = self._db_post(pred_single, (item.work_h, item.work_w))
                if raw_boxes is None or len(raw_boxes) == 0:
                    continue

                ori_view = item.work_img[
                    item.pad_top : item.pad_top + item.ori_h, : item.ori_w
                ]
                sorted_boxes = TextDetector.sorted_boxes(raw_boxes)
                for box_idx, box in enumerate(sorted_boxes):
                    crop = get_rotate_crop_image(item.work_img, box.astype(np.float32))
                    if crop is None or crop.size == 0:
                        continue
                    ch, cw = crop.shape[:2]
                    if ch <= 0 or cw <= 0:
                        continue

                    resized_w = max(1, int(math.ceil(REC_IMG_HEIGHT * (cw / float(ch)))))
                    rec_bucket_w = select_rec_width_bucket(resized_w)
                    rec_chw, actual_rw = preprocess_rec_chw(crop, rec_bucket_w, REC_IMG_HEIGHT)

                    mapped_box = box.astype(np.float32).copy()
                    if item.pad_top:
                        mapped_box[:, 1] -= float(item.pad_top)
                    mapped_box[:, 0] = np.clip(mapped_box[:, 0], 0.0, float(item.ori_w))
                    mapped_box[:, 1] = np.clip(mapped_box[:, 1], 0.0, float(item.ori_h))

                    bx1 = float(np.min(mapped_box[:, 0]))
                    bx2 = float(np.max(mapped_box[:, 0]))
                    by1 = float(np.min(mapped_box[:, 1]))
                    by2 = float(np.max(mapped_box[:, 1]))
                    visual = extract_box_visual_stats(ori_view, bx1, by1, bx2, by2)

                    det_out.rec_batches_by_bucket.setdefault(rec_bucket_w, []).append(
                        _RecCropItem(
                            frame_idx=frame_idx,
                            box_idx=box_idx,
                            mapped_box=mapped_box,
                            tensor_chw=rec_chw,
                            resized_w=actual_rw,
                            visual=visual,
                        )
                    )

        return det_out

    def _run_rec_stage_hits(
        self, det_out: DetStageOutput
    ) -> list[list[tuple[int, np.ndarray, str, float, BoxVisualStats]]]:
        n = det_out.num_frames
        if n <= 0:
            return []

        per_frame_hits: list[list[tuple[int, np.ndarray, str, float, BoxVisualStats]]] = [
            [] for _ in range(n)
        ]
        bs = self.batch_size
        chars = self._ctc_decode.character

        for rec_bucket_w, crop_items in det_out.rec_batches_by_bucket.items():
            if not crop_items:
                continue
            rec_sess = self._get_rec_session(rec_bucket_w)

            for start in range(0, len(crop_items), bs):
                chunk = crop_items[start : start + bs]
                valid_n = len(chunk)
                batch_tensor = np.zeros(
                    (bs, 3, REC_IMG_HEIGHT, rec_bucket_w), dtype=np.float32
                )
                for i, citem in enumerate(chunk):
                    batch_tensor[i] = citem.tensor_chw

                full_logits = rec_sess.run(None, {self._rec_input_name: batch_tensor})[0]
                logits = full_logits[:valid_n]
                max_t = logits.shape[1]
                valid_steps = [
                    max(1, int(math.ceil(max_t * (citem.resized_w / float(rec_bucket_w)))))
                    for citem in chunk
                ]
                decoded = decode_ctc_with_spaces(logits, valid_steps, chars)

                for citem, (clean_txt, score) in zip(chunk, decoded):
                    if not clean_txt:
                        continue
                    per_frame_hits[citem.frame_idx].append(
                        (citem.box_idx, citem.mapped_box, clean_txt, float(score), citem.visual)
                    )

        for hits in per_frame_hits:
            hits.sort(key=lambda h: h[0])
        return per_frame_hits

    def run_rec_stage(
        self, det_out: DetStageOutput
    ) -> list[tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]]:
        """Run batched recognition across width buckets and reconstruct per-frame OCR outputs."""
        per_frame_hits = self._run_rec_stage_hits(det_out)
        results: list[tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]] = []
        for hits in per_frame_hits:
            if not hits:
                results.append((None, (), ()))
                continue
            boxes_stack = np.stack([h[1] for h in hits], axis=0)
            txts = tuple(h[2] for h in hits)
            scores = tuple(h[3] for h in hits)
            results.append((boxes_stack, txts, scores))
        return results

    def run_rec_stage_with_features(
        self, det_out: DetStageOutput, min_confidence: float = 0.0
    ) -> list[list[BoxFeature]]:
        """Run batched recognition and build lightweight ``BoxFeature`` lists per frame."""
        per_frame_hits = self._run_rec_stage_hits(det_out)
        out: list[list[BoxFeature]] = []
        for idx, hits in enumerate(per_frame_hits):
            if not hits:
                out.append([])
                continue
            ori_h, ori_w = (
                det_out.frame_shapes[idx]
                if idx < len(det_out.frame_shapes)
                else (100, 100)
            )
            feats: list[BoxFeature] = []
            for _, mapped_box, txt, conf, visual in hits:
                if conf < min_confidence:
                    continue
                feat = build_box_feature(
                    box=mapped_box,
                    text=txt,
                    confidence=conf,
                    roi_width=ori_w,
                    roi_height=ori_h,
                    visual=visual,
                )
                if feat is not None:
                    feats.append(feat)
            out.append(feats)
        return out

    def run_batch(
        self, images_bgr: list[np.ndarray]
    ) -> list[tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]]:
        """Detect and recognize text lines for a batch of BGR frames using static CoreML buckets."""
        if not images_bgr:
            return []

        results: list[tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]] = [
            (None, (), ()) for _ in images_bgr
        ]
        by_bucket: dict[tuple[int, int], list[tuple[int, PreparedDetItem]]] = {}
        for idx, img in enumerate(images_bgr):
            item = self.prepare_det_item(img)
            if item is not None:
                by_bucket.setdefault((item.bucket_h, item.bucket_w), []).append((idx, item))

        for (bh, bw), entries in by_bucket.items():
            orig_indices = [idx for idx, _ in entries]
            det_items = [item for _, item in entries]
            det_out = self.run_det_stage(bh, bw, det_items)
            rec_res = self.run_rec_stage(det_out)
            for orig_idx, res in zip(orig_indices, rec_res):
                results[orig_idx] = res

        return results

    def run_batch_features(
        self, images_bgr: list[np.ndarray], min_confidence: float = 0.0
    ) -> list[list[BoxFeature]]:
        """Detect, recognize, and return ``BoxFeature`` lists per BGR frame in batch."""
        if not images_bgr:
            return []

        results: list[list[BoxFeature]] = [[] for _ in images_bgr]
        by_bucket: dict[tuple[int, int], list[tuple[int, PreparedDetItem]]] = {}
        for idx, img in enumerate(images_bgr):
            item = self.prepare_det_item(img)
            if item is not None:
                by_bucket.setdefault((item.bucket_h, item.bucket_w), []).append((idx, item))

        for (bh, bw), entries in by_bucket.items():
            orig_indices = [idx for idx, _ in entries]
            det_items = [item for _, item in entries]
            det_out = self.run_det_stage(bh, bw, det_items)
            feat_res = self.run_rec_stage_with_features(det_out, min_confidence=min_confidence)
            for orig_idx, feats in zip(orig_indices, feat_res):
                results[orig_idx] = feats

        return results

    def run(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]:
        """Detect and recognize text lines from ``image_bgr`` using static CoreML buckets."""
        if image_bgr is None or image_bgr.size == 0:
            return None, (), ()
        return self.run_batch([image_bgr])[0]
