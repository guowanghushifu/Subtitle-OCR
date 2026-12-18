"""Static-shape CoreML MLProgram runner for Apple Silicon GPU acceleration."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import sys
import tempfile
import threading
from collections.abc import Iterable, Iterator, Sequence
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

from .experiment import v4_enabled
from .measurements import (
    BoxFeature,
    BoxVisualStats,
    build_box_feature,
    extract_box_visual_stats,
)

DET_BUCKETS: tuple[tuple[int, int], ...] = ((160, 960), (256, 960), (512, 960))
DET_BATCH_BY_BUCKET: dict[tuple[int, int], int] = {
    (160, 960): 16,
    (256, 960): 16,
    (512, 960): 8,
}
REC_IMG_HEIGHT = 48
REC_WIDTH_BUCKETS: tuple[int, ...] = (192, 320, 480, 640, 1024)
REC_BATCH_BY_BUCKET: dict[int, int] = {
    192: 16,
    320: 16,
    480: 16,
    640: 8,
    1024: 4,
}
MAX_CACHED_REC_SESSIONS = 2
COREML_BATCH_SIZE = 8
COREML_GPU_WORKERS = 2
SPACE_RECOVER_PROB_THRESH = 0.02
SPACE_RECOVER_WIDE_GAP_COLS = 6
SPACE_RECOVER_WIDE_GAP_PROB_THRESH = 0.005
_CJK_PUNCT_NO_SPACE = frozenset(
    "，。！？；：、（）【】《》「」『』“”‘’—…·～"
    "ー・〜♪ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ"
)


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


@dataclass(slots=True)
class DetPostResult:
    """Thread-safe CPU detection postprocessing result for a single ROI frame."""

    ori_h: int
    ori_w: int
    boxes: list[np.ndarray]
    visuals: list[BoxVisualStats]
    prob_map_u8: np.ndarray


@dataclass(slots=True)
class RecProbOutput:
    """Post-softmax CTC probability output sliced to valid timesteps for one crop."""

    probs: np.ndarray
    valid_steps: int
    resized_w: int
    bucket_w: int


def _get_total_ram_bytes() -> int:
    """Return total physical RAM in bytes, or 0 when unavailable."""
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        pass
    return 0


def _resolve_max_cached_rec_sessions(force_cpu_providers: bool) -> int:
    """Allow caching all Rec width buckets on machines with >= 16 GiB RAM."""
    if force_cpu_providers:
        return MAX_CACHED_REC_SESSIONS
    if _get_total_ram_bytes() >= 16 * 1024 * 1024 * 1024:
        return len(REC_WIDTH_BUCKETS)
    return MAX_CACHED_REC_SESSIONS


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


def _calc_rec_resized_w(
    h: int, w: int, bucket_w: int | None = None, img_h: int = REC_IMG_HEIGHT
) -> int:
    """Compute target width at height ``img_h`` without float jitter when ``h == img_h``."""
    if h == img_h:
        rw = max(1, int(w))
    else:
        rw = max(1, int(math.ceil(img_h * (float(w) / float(max(1, h))))))
    if bucket_w is not None:
        return min(int(bucket_w), rw)
    return rw


def downscale_crop_for_rec(
    crop_bgr: np.ndarray,
    img_h: int = REC_IMG_HEIGHT,
    max_w: int = REC_WIDTH_BUCKETS[-1],
) -> np.ndarray:
    """Pre-downscale oversized Rec crops to exact ``img_h`` / ``max_w`` target size."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim < 2:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return crop_bgr
    if h <= img_h and w <= max_w:
        if crop_bgr.base is not None or not crop_bgr.flags["C_CONTIGUOUS"]:
            return np.array(crop_bgr, dtype=crop_bgr.dtype, copy=True)
        return crop_bgr
    resized_w = _calc_rec_resized_w(h, w, bucket_w=max_w, img_h=img_h)
    return cv2.resize(crop_bgr, (resized_w, img_h))


def preprocess_rec_chw(
    crop_bgr: np.ndarray, bucket_w: int, img_h: int = REC_IMG_HEIGHT
) -> tuple[np.ndarray, int]:
    """Resize cropped text line to height ``img_h`` and zero-pad right into (3, img_h, bucket_w)."""
    h, w = crop_bgr.shape[:2]
    if h == img_h and w <= bucket_w:
        resized = crop_bgr
        resized_w = max(1, w)
    else:
        resized_w = _calc_rec_resized_w(h, w, bucket_w=bucket_w, img_h=img_h)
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


def _is_cjk_or_kana(ch: str) -> bool:
    if not ch:
        return False
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xFF66 <= code <= 0xFF9F
    )


def _is_kana(ch: str) -> bool:
    if not ch:
        return False
    code = ord(ch)
    return 0x3040 <= code <= 0x30FF or 0xFF66 <= code <= 0xFF9F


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
    gaps recovers real spaces without distorting non-space character confidence,
    while requiring wider gaps for adjacent CJK/Kana glyphs so Japanese words do
    not split on slight character spacing.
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
                    next_ch = chars[k + 1]
                    eff_thresh: float | None
                    if _is_cjk_or_kana(ch) and _is_cjk_or_kana(next_ch):
                        if _is_kana(ch) or _is_kana(next_ch):
                            if gap_cols >= SPACE_RECOVER_WIDE_GAP_COLS:
                                eff_thresh = min(space_prob_thresh, 0.012)
                            elif gap_cols == 5:
                                eff_thresh = max(space_prob_thresh, 0.08)
                            else:
                                eff_thresh = None
                        else:
                            if gap_cols >= SPACE_RECOVER_WIDE_GAP_COLS:
                                eff_thresh = min(
                                    space_prob_thresh, SPACE_RECOVER_WIDE_GAP_PROB_THRESH
                                )
                            elif gap_cols == 5:
                                eff_thresh = max(space_prob_thresh, 0.08)
                            else:
                                eff_thresh = None
                    else:
                        eff_thresh = (
                            min(space_prob_thresh, SPACE_RECOVER_WIDE_GAP_PROB_THRESH)
                            if gap_cols >= SPACE_RECOVER_WIDE_GAP_COLS
                            else space_prob_thresh
                        )
                    if eff_thresh is not None:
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


def create_db_postprocess() -> DBPostProcess:
    """Create an isolated DBNet postprocessor instance (one per worker thread)."""
    return DBPostProcess(
        thresh=0.3,
        box_thresh=0.5,
        max_candidates=1000,
        unclip_ratio=1.6,
        use_dilation=True,
        score_mode="fast",
    )


def prepare_det_item(image_bgr: np.ndarray) -> PreparedDetItem | None:
    """Prepare a single BGR ROI frame for batched static detection inference."""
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
    # Keep the exact resize and padding origin. Very wide strips otherwise
    # spend most of DB inference on unused zero padding. Preserve a guard
    # band for convolutions at the lower edge of the image.
    if v4_enabled() and work_h * bucket_w <= 56 * work_w:
        bucket_h = 128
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


def postprocess_det_map(
    db_post: DBPostProcess,
    pred_single: np.ndarray,
    item: PreparedDetItem,
    prob_map_size: tuple[int, int] = (32, 192),
    *, lightweight: bool = False,
) -> DetPostResult:
    """Run thread-safe DBNet postprocessing, box stats extraction, and prob-map downsampling."""
    pred_arr = np.asarray(pred_single, dtype=np.float32)
    if pred_arr.ndim == 2:
        pred_4d = pred_arr[np.newaxis, np.newaxis, ...]
    elif pred_arr.ndim == 3:
        pred_4d = pred_arr[np.newaxis, ...]
    else:
        pred_4d = pred_arr

    valid_h = max(1, min(int(pred_4d.shape[2]), int(item.new_h)))
    valid_w = max(1, min(int(pred_4d.shape[3]), int(item.new_w)))
    pred_valid = pred_4d[:1, :1, :valid_h, :valid_w]

    pm_h = max(1, int(prob_map_size[0]))
    pm_w = max(1, int(prob_map_size[1]))
    if item.pad_top > 0 and item.work_h > item.ori_h:
        scale_y = valid_h / float(max(1, item.work_h))
        y0 = max(0, min(valid_h - 1, int(round(item.pad_top * scale_y))))
        y1 = max(y0 + 1, min(valid_h, int(round((item.pad_top + item.ori_h) * scale_y))))
        prob_2d = pred_valid[0, 0, y0:y1, :valid_w]
    else:
        prob_2d = pred_valid[0, 0, :valid_h, :valid_w]

    interp = (
        cv2.INTER_AREA
        if (prob_2d.shape[0] >= pm_h and prob_2d.shape[1] >= pm_w)
        else cv2.INTER_LINEAR
    )
    resized_prob = cv2.resize(prob_2d, (pm_w, pm_h), interpolation=interp)
    prob_map_u8 = np.clip(np.rint(resized_prob * 255.0), 0, 255).astype(np.uint8)

    raw_boxes, _ = db_post(pred_valid, (item.work_h, item.work_w))
    boxes: list[np.ndarray] = []
    visuals: list[BoxVisualStats] = []
    if raw_boxes is not None and len(raw_boxes) > 0:
        ori_view = item.work_img[item.pad_top : item.pad_top + item.ori_h, : item.ori_w]
        sorted_boxes = TextDetector.sorted_boxes(raw_boxes)
        for box in sorted_boxes:
            mapped_box = box.astype(np.float32).copy()
            if item.pad_top:
                mapped_box[:, 1] -= float(item.pad_top)
            mapped_box[:, 0] = np.clip(mapped_box[:, 0], 0.0, float(item.ori_w))
            mapped_box[:, 1] = np.clip(mapped_box[:, 1], 0.0, float(item.ori_h))
            bx1 = float(np.min(mapped_box[:, 0]))
            bx2 = float(np.max(mapped_box[:, 0]))
            by1 = float(np.min(mapped_box[:, 1]))
            by2 = float(np.max(mapped_box[:, 1]))
            if (bx2 - bx1) < 1.0 or (by2 - by1) < 1.0:
                continue
            visual = extract_box_visual_stats(ori_view, bx1, by1, bx2, by2, lightweight=lightweight)
            boxes.append(mapped_box)
            visuals.append(visual)

    return DetPostResult(
        ori_h=item.ori_h,
        ori_w=item.ori_w,
        boxes=boxes,
        visuals=visuals,
        prob_map_u8=prob_map_u8,
    )


def normalize_rec_crop_bgr(crop: np.ndarray | None) -> np.ndarray | None:
    """Normalize a line crop (2D gray, 1-ch, BGRA, or BGR) into a valid 3-channel BGR image."""
    if crop is None or crop.size == 0 or crop.ndim < 2:
        return None
    ch, cw = crop.shape[:2]
    if ch <= 0 or cw <= 0:
        return None
    if crop.ndim == 2:
        return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    if crop.ndim != 3:
        return None
    channels = crop.shape[2]
    if channels == 3:
        return crop
    if channels == 1:
        return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    if channels == 4:
        return cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
    return None


def _empty_rec_prob_output(vocab_size: int) -> RecProbOutput:
    probs = np.zeros((1, max(1, vocab_size)), dtype=np.float32)
    probs[0, 0] = 1.0
    return RecProbOutput(
        probs=probs,
        valid_steps=1,
        resized_w=1,
        bucket_w=REC_WIDTH_BUCKETS[0],
    )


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
        num_gpu_workers: int | None = None,
        max_cached_rec_sessions: int | None = None,
    ) -> None:
        self.det_path = det_path
        self.rec_path = rec_path
        self.model_variant = model_variant
        self.dict_path = dict_path
        self.force_cpu_providers = force_cpu_providers
        self._max_cached_rec_sessions = (
            max(1, int(max_cached_rec_sessions))
            if max_cached_rec_sessions is not None
            else _resolve_max_cached_rec_sessions(force_cpu_providers)
        )
        if batch_size is None:
            self._explicit_batch_size: int | None = None
            self.batch_size = (
                1 if force_cpu_providers else DET_BATCH_BY_BUCKET[DET_BUCKETS[0]]
            )
        else:
            self._explicit_batch_size = max(1, int(batch_size))
            self.batch_size = self._explicit_batch_size

        if num_gpu_workers is not None:
            self.num_gpu_workers = max(1, int(num_gpu_workers))
        else:
            self.num_gpu_workers = 1 if force_cpu_providers else COREML_GPU_WORKERS

        self.cache_root = get_coreml_cache_root()
        self._det_lock = threading.Lock()
        self._rec_lock = threading.Lock()
        self._db_local = threading.local()

        self._det_input_name, self._det_shape_template, _ = _inspect_model_input_and_chars(det_path)
        self._rec_input_name, self._rec_shape_template, char_list = _inspect_model_input_and_chars(
            rec_path
        )

        self._db_post = create_db_postprocess()
        self._ctc_decode = CTCLabelDecode(
            character=char_list,
            character_path=dict_path if char_list is None else None,
        )

        self._det_sessions: dict[tuple[int, int, int], ort.InferenceSession] = {}
        self._det_session_locks: dict[tuple[int, int, int], threading.Lock] = {}
        self._rec_sessions: dict[tuple[int, int], ort.InferenceSession] = {}
        self._rec_session_locks: dict[tuple[int, int], threading.Lock] = {}
        self._rec_session_order: list[int] = []

        self._warmup()

    @property
    def character_list(self) -> list[str]:
        """Return CTC character vocabulary matching recognition probability columns."""
        return list(self._ctc_decode.character)

    @property
    def max_cached_rec_sessions(self) -> int:
        """Return effective LRU cache capacity for recognition sessions."""
        return self._max_cached_rec_sessions

    @property
    def cached_rec_buckets(self) -> list[int]:
        """Return currently cached recognition width buckets ordered LRU to MRU."""
        with self._rec_lock:
            return list(self._rec_session_order)

    def det_batch_size_for_bucket(self, bucket_h: int, bucket_w: int) -> int:
        """Return static detection batch size for ``(bucket_h, bucket_w)``."""
        if self._explicit_batch_size is not None:
            return self._explicit_batch_size
        if self.force_cpu_providers:
            return 1
        return DET_BATCH_BY_BUCKET.get((bucket_h, bucket_w), self.batch_size)

    def rec_batch_size_for_bucket(self, bucket_w: int) -> int:
        """Return static recognition batch size for ``bucket_w``."""
        if self._explicit_batch_size is not None:
            return self._explicit_batch_size
        if self.force_cpu_providers:
            return 1
        return REC_BATCH_BY_BUCKET.get(bucket_w, self.batch_size)

    def _get_db_post(self) -> DBPostProcess:
        db_post = getattr(self._db_local, "db_post", None)
        if db_post is None:
            db_post = create_db_postprocess()
            self._db_local.db_post = db_post
        return db_post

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

    def _get_det_session_with_lock(
        self, bucket_h: int, bucket_w: int, worker_idx: int = 0
    ) -> tuple[ort.InferenceSession, threading.Lock]:
        wid = int(worker_idx) % self.num_gpu_workers
        key = (bucket_h, bucket_w, wid)
        sess = self._det_sessions.get(key)
        lock = self._det_session_locks.get(key)
        if sess is not None and lock is not None:
            return sess, lock
        with self._det_lock:
            sess = self._det_sessions.get(key)
            lock = self._det_session_locks.get(key)
            if sess is None or lock is None:
                bs = self.det_batch_size_for_bucket(bucket_h, bucket_w)
                sess = self._build_session(
                    self.det_path,
                    self._det_shape_template,
                    (bs, 3, bucket_h, bucket_w),
                    f"v2_{self.model_variant}_det_b{bs}_{bucket_h}x{bucket_w}",
                )
                lock = threading.Lock()
                self._det_sessions[key] = sess
                self._det_session_locks[key] = lock
            return sess, lock

    def _get_det_session(
        self, bucket_h: int, bucket_w: int, worker_idx: int = 0
    ) -> ort.InferenceSession:
        sess, _ = self._get_det_session_with_lock(bucket_h, bucket_w, worker_idx=worker_idx)
        return sess

    def _get_rec_session_with_lock(
        self, bucket_w: int, worker_idx: int = 0
    ) -> tuple[ort.InferenceSession, threading.Lock]:
        _ = worker_idx
        wid = 0
        key = (bucket_w, wid)
        with self._rec_lock:
            sess = self._rec_sessions.get(key)
            lock = self._rec_session_locks.get(key)
            if sess is not None and lock is not None:
                if bucket_w in self._rec_session_order:
                    self._rec_session_order.remove(bucket_w)
                self._rec_session_order.append(bucket_w)
                return sess, lock

            while len(self._rec_sessions) >= self._max_cached_rec_sessions and self._rec_session_order:
                evict_bw = self._rec_session_order.pop(0)
                evict_key = (evict_bw, wid)
                self._rec_sessions.pop(evict_key, None)
                self._rec_session_locks.pop(evict_key, None)
                gc.collect()

            bs = self.rec_batch_size_for_bucket(bucket_w)
            sess = self._build_session(
                self.rec_path,
                self._rec_shape_template,
                (bs, 3, REC_IMG_HEIGHT, bucket_w),
                f"v2_{self.model_variant}_rec_b{bs}_{REC_IMG_HEIGHT}x{bucket_w}",
            )
            lock = threading.Lock()
            self._rec_sessions[key] = sess
            self._rec_session_locks[key] = lock
            self._rec_session_order.append(bucket_w)
            return sess, lock

    def _get_rec_session(self, bucket_w: int, worker_idx: int = 0) -> ort.InferenceSession:
        sess, _ = self._get_rec_session_with_lock(bucket_w, worker_idx=worker_idx)
        return sess

    def release_cached_sessions(self, *, keep_rec: int = 0, keep_det: int = 0) -> int:
        """Release cached Det/Rec ORT sessions (down to ``keep_*`` MRU items) to reclaim RAM."""
        keep_r = max(0, int(keep_rec))
        keep_d = max(0, int(keep_det))
        released = 0

        with self._det_lock:
            if keep_d <= 0:
                released += len(self._det_sessions)
                self._det_sessions.clear()
                self._det_session_locks.clear()
            else:
                det_keys = list(self._det_sessions.keys())
                while len(det_keys) > keep_d:
                    evict_key = det_keys.pop(0)
                    if self._det_sessions.pop(evict_key, None) is not None:
                        released += 1
                    self._det_session_locks.pop(evict_key, None)

        with self._rec_lock:
            if keep_r <= 0:
                released += len(self._rec_sessions)
                self._rec_sessions.clear()
                self._rec_session_locks.clear()
                self._rec_session_order.clear()
            else:
                while len(self._rec_session_order) > keep_r:
                    evict_bw = self._rec_session_order.pop(0)
                    evict_key = (evict_bw, 0)
                    if self._rec_sessions.pop(evict_key, None) is not None:
                        released += 1
                    self._rec_session_locks.pop(evict_key, None)

        if released > 0:
            gc.collect()
        return released

    def _warmup(self) -> None:
        det_h, det_w = DET_BUCKETS[0]
        det_bs = self.det_batch_size_for_bucket(det_h, det_w)
        det_dummy = np.zeros((det_bs, 3, det_h, det_w), dtype=np.float32)
        for wid in range(self.num_gpu_workers):
            det_sess = self._get_det_session(det_h, det_w, worker_idx=wid)
            det_sess.run(None, {self._det_input_name: det_dummy})

        rec_w = REC_WIDTH_BUCKETS[0]
        rec_bs = self.rec_batch_size_for_bucket(rec_w)
        rec_dummy = np.zeros((rec_bs, 3, REC_IMG_HEIGHT, rec_w), dtype=np.float32)
        rec_sess = self._get_rec_session(rec_w, worker_idx=0)
        rec_sess.run(None, {self._rec_input_name: rec_dummy})

    def prepare_det_item(self, image_bgr: np.ndarray) -> PreparedDetItem | None:
        """Prepare a single BGR ROI frame for batched detection inference."""
        return prepare_det_item(image_bgr)

    def run_det_tensor(
        self,
        bucket_h: int,
        bucket_w: int,
        batch_tensor: np.ndarray,
        worker_idx: int = 0,
    ) -> np.ndarray:
        """Execute pure CoreML/ORT detection inference without CPU postprocessing."""
        if batch_tensor is None or len(batch_tensor) == 0:
            return np.zeros((0, 1, bucket_h, bucket_w), dtype=np.float32)

        expected_bs = self.det_batch_size_for_bucket(bucket_h, bucket_w)
        det_sess, sess_lock = self._get_det_session_with_lock(
            bucket_h, bucket_w, worker_idx=worker_idx
        )
        arr = np.ascontiguousarray(batch_tensor, dtype=np.float32)
        n = int(arr.shape[0])
        if n == expected_bs:
            with sess_lock:
                out = det_sess.run(None, {self._det_input_name: arr})[0]
            return np.asarray(out, dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, n, expected_bs):
            chunk = arr[start : start + expected_bs]
            valid_n = int(chunk.shape[0])
            if valid_n == expected_bs:
                inp = chunk
            else:
                inp = np.zeros((expected_bs, 3, bucket_h, bucket_w), dtype=np.float32)
                inp[:valid_n] = chunk
            with sess_lock:
                pred = det_sess.run(None, {self._det_input_name: inp})[0]
            if valid_n == expected_bs:
                outputs.append(np.asarray(pred, dtype=np.float32))
            else:
                outputs.append(np.array(pred[:valid_n], dtype=np.float32, copy=True))
            del pred
        return np.concatenate(outputs, axis=0) if len(outputs) > 1 else outputs[0]

    def postprocess_det_map(
        self,
        pred_single: np.ndarray,
        item: PreparedDetItem,
        prob_map_size: tuple[int, int] = (32, 192),
        *, lightweight: bool = False,
    ) -> DetPostResult:
        """Run thread-safe DBNet postprocessing and probability downsampling on CPU."""
        return postprocess_det_map(
            self._get_db_post(),
            pred_single,
            item,
            prob_map_size=prob_map_size, lightweight=lightweight,
        )

    def _ordered_rec_buckets(self, buckets: Iterable[int]) -> list[int]:
        """Order width buckets with cached MRU sessions first, then remaining ascending."""
        bucket_set = set(int(bw) for bw in buckets)
        if not bucket_set:
            return []
        with self._rec_lock:
            cached = list(self._rec_session_order)
        ordered: list[int] = []
        seen: set[int] = set()
        for bw in reversed(cached):
            if bw in bucket_set and bw not in seen:
                seen.add(bw)
                ordered.append(bw)
        for bw in sorted(bucket_set):
            if bw not in seen:
                seen.add(bw)
                ordered.append(bw)
        return ordered

    def _group_rec_crops_by_bucket(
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

    def _run_rec_minibatch(
        self,
        rec_sess: ort.InferenceSession,
        sess_lock: threading.Lock,
        batch_tensor: np.ndarray,
        bucket_w: int,
        bs: int,
        norm_crops: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, list[int], list[int]]:
        """Preprocess ``norm_crops`` into ``batch_tensor`` and run one static ORT mini-batch."""
        valid_n = len(norm_crops)
        actual_rws: list[int] = []
        for local_i, norm_crop in enumerate(norm_crops):
            rec_chw, actual_rw = preprocess_rec_chw(norm_crop, bucket_w, REC_IMG_HEIGHT)
            batch_tensor[local_i] = rec_chw
            actual_rws.append(actual_rw)
        if valid_n < bs:
            batch_tensor[valid_n:].fill(0.0)
        with sess_lock:
            full_probs = rec_sess.run(None, {self._rec_input_name: batch_tensor})[0]
        probs_arr = np.asarray(full_probs, dtype=np.float32)
        del full_probs
        max_t = int(probs_arr.shape[1])
        valid_steps = [
            max(1, min(max_t, int(math.ceil(max_t * (arw / float(bucket_w))))))
            for arw in actual_rws
        ]
        return probs_arr, valid_steps, actual_rws

    def iter_rec_probs_bucket(
        self, bucket_w: int, crops_bgr: Iterable[np.ndarray]
    ) -> Iterator[list[RecProbOutput]]:
        """Stream crops sharing ``bucket_w`` through bounded GPU mini-batches.

        Yields one list of owned ``RecProbOutput`` objects per GPU mini-batch so
        underlying ORT output buffers are freed immediately on each iteration.
        """
        bw = int(bucket_w)
        vocab_size = len(self._ctc_decode.character)
        crop_iter = iter(crops_bgr)
        bs = max(1, int(self.rec_batch_size_for_bucket(bw)))
        rec_sess: ort.InferenceSession | None = None
        sess_lock: threading.Lock | None = None
        batch_tensor: np.ndarray | None = None

        while True:
            slot_indices: list[int] = []
            valid_crops: list[np.ndarray] = []
            batch_outs: list[RecProbOutput | None] = []
            for _ in range(bs):
                try:
                    crop = next(crop_iter)
                except StopIteration:
                    break
                slot_idx = len(batch_outs)
                norm_crop = normalize_rec_crop_bgr(crop)
                if norm_crop is None:
                    batch_outs.append(_empty_rec_prob_output(vocab_size))
                    continue
                if batch_tensor is None:
                    rec_sess, sess_lock = self._get_rec_session_with_lock(bw, worker_idx=0)
                    batch_tensor = np.zeros((bs, 3, REC_IMG_HEIGHT, bw), dtype=np.float32)
                slot_indices.append(slot_idx)
                valid_crops.append(norm_crop)
                batch_outs.append(None)

            if not batch_outs:
                break

            if valid_crops:
                assert rec_sess is not None and sess_lock is not None and batch_tensor is not None
                probs_arr, valid_steps, actual_rws = self._run_rec_minibatch(
                    rec_sess, sess_lock, batch_tensor, bw, bs, valid_crops
                )
                for row_i, (slot_idx, vt, actual_rw) in enumerate(
                    zip(slot_indices, valid_steps, actual_rws)
                ):
                    # Must copy=True: slice of C-contiguous probs_arr would pin full ORT buffer.
                    item_probs = np.array(probs_arr[row_i, :vt], dtype=np.float32, copy=True)
                    batch_outs[slot_idx] = RecProbOutput(
                        probs=item_probs,
                        valid_steps=vt,
                        resized_w=actual_rw,
                        bucket_w=bw,
                    )
                del probs_arr

            yield [
                out if out is not None else _empty_rec_prob_output(vocab_size)
                for out in batch_outs
            ]

    def run_rec_texts_batch(
        self, crops_bgr: Sequence[np.ndarray]
    ) -> list[tuple[str, float]]:
        """Run bucketed batched recognition returning decoded ``(text, conf)`` without retaining logits."""
        if not crops_bgr:
            return []

        results: list[tuple[str, float]] = [("", 0.0)] * len(crops_bgr)
        by_bucket, _ = self._group_rec_crops_by_bucket(crops_bgr)
        chars = self._ctc_decode.character
        for bucket_w in self._ordered_rec_buckets(by_bucket.keys()):
            items = by_bucket[bucket_w]
            bs = self.rec_batch_size_for_bucket(bucket_w)
            rec_sess, sess_lock = self._get_rec_session_with_lock(
                bucket_w, worker_idx=0
            )
            batch_tensor = np.zeros((bs, 3, REC_IMG_HEIGHT, bucket_w), dtype=np.float32)
            for start in range(0, len(items), bs):
                chunk = items[start : start + bs]
                probs_arr, valid_steps, _ = self._run_rec_minibatch(
                    rec_sess,
                    sess_lock,
                    batch_tensor,
                    bucket_w,
                    bs,
                    [norm_crop for _, norm_crop in chunk],
                )
                decoded = decode_ctc_with_spaces(probs_arr[: len(chunk)], valid_steps, chars)
                for (orig_idx, _), (txt, conf) in zip(chunk, decoded):
                    results[orig_idx] = (txt, float(conf))
                del probs_arr

        return results

    def run_rec_probs_batch(self, crops_bgr: list[np.ndarray]) -> list[RecProbOutput]:
        """Run bucketed batched recognition and return owned per-crop CTC probability matrices."""
        if not crops_bgr:
            return []

        vocab_size = len(self._ctc_decode.character)
        outputs: list[RecProbOutput | None] = [None] * len(crops_bgr)
        by_bucket, invalid_indices = self._group_rec_crops_by_bucket(crops_bgr)
        for idx in invalid_indices:
            outputs[idx] = _empty_rec_prob_output(vocab_size)

        for bucket_w in sorted(by_bucket.keys()):
            items = by_bucket[bucket_w]
            bs = self.rec_batch_size_for_bucket(bucket_w)
            rec_sess, sess_lock = self._get_rec_session_with_lock(
                bucket_w, worker_idx=0
            )
            batch_tensor = np.zeros((bs, 3, REC_IMG_HEIGHT, bucket_w), dtype=np.float32)
            for start in range(0, len(items), bs):
                chunk = items[start : start + bs]
                probs_arr, valid_steps, actual_rws = self._run_rec_minibatch(
                    rec_sess,
                    sess_lock,
                    batch_tensor,
                    bucket_w,
                    bs,
                    [norm_crop for _, norm_crop in chunk],
                )
                for local_i, ((orig_idx, _), vt, actual_rw) in enumerate(
                    zip(chunk, valid_steps, actual_rws)
                ):
                    # Must copy=True: slice of C-contiguous probs_arr would pin full ORT buffer.
                    item_probs = np.array(probs_arr[local_i, :vt], dtype=np.float32, copy=True)
                    outputs[orig_idx] = RecProbOutput(
                        probs=item_probs,
                        valid_steps=vt,
                        resized_w=actual_rw,
                        bucket_w=bucket_w,
                    )
                del probs_arr

        return [
            out if out is not None else _empty_rec_prob_output(vocab_size)
            for out in outputs
        ]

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

        det_sess, sess_lock = self._get_det_session_with_lock(
            bucket_h, bucket_w, worker_idx=0
        )
        bs = self.det_batch_size_for_bucket(bucket_h, bucket_w)
        db_post = self._get_db_post()

        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            batch_tensor = np.zeros((bs, 3, bucket_h, bucket_w), dtype=np.float32)
            for i, item in enumerate(chunk):
                batch_tensor[i] = item.tensor_chw

            with sess_lock:
                det_pred = det_sess.run(None, {self._det_input_name: batch_tensor})[0]

            for local_i, item in enumerate(chunk):
                frame_idx = start + local_i
                pred_single = det_pred[local_i : local_i + 1, :, : item.new_h, : item.new_w]
                raw_boxes, _ = db_post(pred_single, (item.work_h, item.work_w))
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
        chars = self._ctc_decode.character

        for rec_bucket_w, crop_items in det_out.rec_batches_by_bucket.items():
            if not crop_items:
                continue
            bs = self.rec_batch_size_for_bucket(rec_bucket_w)
            rec_sess, sess_lock = self._get_rec_session_with_lock(
                rec_bucket_w, worker_idx=0
            )

            for start in range(0, len(crop_items), bs):
                chunk = crop_items[start : start + bs]
                valid_n = len(chunk)
                batch_tensor = np.zeros(
                    (bs, 3, REC_IMG_HEIGHT, rec_bucket_w), dtype=np.float32
                )
                for i, citem in enumerate(chunk):
                    batch_tensor[i] = citem.tensor_chw

                with sess_lock:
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
