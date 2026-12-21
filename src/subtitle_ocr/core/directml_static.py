"""Batched DirectML GPU runner for Windows (supports Intel/AMD iGPU & AMD/NVIDIA/Intel dGPU)."""

from __future__ import annotations

import gc
import math
import threading
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from rapidocr.ch_ppocr_det.main import TextDetector
from rapidocr.ch_ppocr_det.utils import DBPostProcess
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode
from rapidocr.utils.process_img import get_rotate_crop_image

from .coreml_static import (
    DET_BUCKETS,
    REC_IMG_HEIGHT,
    REC_WIDTH_BUCKETS,
    DetPostResult,
    DetStageOutput,
    PreparedDetItem,
    RecProbOutput,
    _calc_rec_resized_w,
    _empty_rec_prob_output,
    _inspect_model_input_and_chars,
    _RecCropItem,
    create_db_postprocess,
    decode_ctc_with_spaces,
    normalize_rec_crop_bgr,
    postprocess_det_map,
    prepare_det_item,
    preprocess_rec_chw,
    select_rec_width_bucket,
)
from .win_gpu import GpuAdapterInfo

# Batch presets tuned for high-VRAM discrete GPUs vs shared-memory / low-VRAM iGPUs.
DML_DET_BATCH_DISCRETE: dict[tuple[int, int], int] = {
    (128, 960): 12,
    (160, 960): 12,
    (256, 960): 8,
    (512, 960): 4,
}
DML_DET_BATCH_INTEGRATED: dict[tuple[int, int], int] = {
    (128, 960): 8,
    (160, 960): 8,
    (256, 960): 4,
    (512, 960): 2,
}
DML_REC_BATCH_DISCRETE: dict[int, int] = {
    192: 16,
    320: 16,
    480: 16,
    640: 8,
    1024: 4,
}
DML_REC_BATCH_INTEGRATED: dict[int, int] = {
    192: 12,
    320: 12,
    480: 8,
    640: 4,
    1024: 2,
}
DML_GPU_WORKERS = 1

_DML_DEVICE_LOCKS_GUARD = threading.Lock()
_DML_DEVICE_LOCKS: dict[int, threading.Lock] = {}


def _get_dml_device_lock(device_id: int) -> threading.Lock:
    """Return a process-wide lock serializing DirectML/DX12 calls per GPU adapter.

    ONNX Runtime's DirectML execution provider shares a process-global DX12 device
    and command queue per ``device_id``. Concurrent ``InferenceSession.run()`` calls
    across Det and Rec threads on the same GPU can race inside GPU drivers (e.g.
    ``amdxc64.dll`` access violation ``0xc0000005``). Serializing GPU submissions
    per adapter preserves full CPU-stage concurrency while keeping DX12 calls safe.
    """
    key = int(device_id)
    with _DML_DEVICE_LOCKS_GUARD:
        lock = _DML_DEVICE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DML_DEVICE_LOCKS[key] = lock
        return lock


def _is_high_vram_adapter(adapter: GpuAdapterInfo | None) -> bool:
    if adapter is None:
        return False
    return adapter.is_discrete and adapter.dedicated_vram_bytes >= 6 * 1024**3


class DirectMLRunner:
    """Runs PP-OCRv6 det & rec via batched ONNX Runtime DirectML on Windows iGPU/dGPU."""

    def __init__(
        self,
        det_path: Path,
        rec_path: Path,
        model_variant: str,
        dict_path: Path | None = None,
        device_id: int = 0,
        adapter: GpuAdapterInfo | None = None,
        force_cpu_providers: bool = False,
        batch_size: int | None = None,
    ) -> None:
        self.det_path = det_path
        self.rec_path = rec_path
        self.model_variant = model_variant
        self.dict_path = dict_path
        self.device_id = max(0, int(device_id))
        self.adapter = adapter
        self.force_cpu_providers = bool(force_cpu_providers)

        high_vram = _is_high_vram_adapter(adapter) and not self.force_cpu_providers
        self._det_batch_map = DML_DET_BATCH_DISCRETE if high_vram else DML_DET_BATCH_INTEGRATED
        self._rec_batch_map = DML_REC_BATCH_DISCRETE if high_vram else DML_REC_BATCH_INTEGRATED

        if batch_size is None:
            self._explicit_batch_size: int | None = None
            self.batch_size = 1 if self.force_cpu_providers else self._det_batch_map[DET_BUCKETS[0]]
        else:
            self._explicit_batch_size = max(1, int(batch_size))
            self.batch_size = self._explicit_batch_size

        self.num_gpu_workers = DML_GPU_WORKERS

        self._gpu_lock = (
            threading.Lock()
            if self.force_cpu_providers
            else _get_dml_device_lock(self.device_id)
        )
        self._db_local = threading.local()

        self._det_input_name, _, _ = _inspect_model_input_and_chars(det_path)
        self._rec_input_name, _, char_list = _inspect_model_input_and_chars(rec_path)

        self._ctc_decode = CTCLabelDecode(
            character=char_list,
            character_path=dict_path if char_list is None else None,
        )

        self._det_session: ort.InferenceSession | None = None
        self._rec_session: ort.InferenceSession | None = None

        self._warmup()

    @property
    def character_list(self) -> list[str]:
        """Return CTC character vocabulary matching recognition probability columns."""
        return list(self._ctc_decode.character)

    @property
    def cached_rec_buckets(self) -> list[int]:
        """DirectML shares one dynamic Rec session across all width buckets."""
        return list(REC_WIDTH_BUCKETS)

    def det_batch_size_for_bucket(self, bucket_h: int, bucket_w: int) -> int:
        if self._explicit_batch_size is not None:
            return self._explicit_batch_size
        if self.force_cpu_providers:
            return 1
        return self._det_batch_map.get((bucket_h, bucket_w), self.batch_size)

    def rec_batch_size_for_bucket(self, bucket_w: int) -> int:
        if self._explicit_batch_size is not None:
            return self._explicit_batch_size
        if self.force_cpu_providers:
            return 1
        return self._rec_batch_map.get(int(bucket_w), self.batch_size)

    def _get_db_post(self) -> DBPostProcess:
        db_post = getattr(self._db_local, "db_post", None)
        if db_post is None:
            db_post = create_db_postprocess()
            self._db_local.db_post = db_post
        return db_post

    def _build_session(self, model_path: Path) -> ort.InferenceSession:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Required by ONNX Runtime DirectML to avoid cross-shape allocator hazards / crashes.
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_cpu_mem_arena = False
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1

        if self.force_cpu_providers:
            providers: list[Any] = ["CPUExecutionProvider"]
        else:
            providers = [
                ("DmlExecutionProvider", {"device_id": self.device_id}),
                "CPUExecutionProvider",
            ]

        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        if not self.force_cpu_providers:
            active = set(sess.get_providers())
            if "DmlExecutionProvider" not in active:
                raise RuntimeError(
                    f"DmlExecutionProvider unavailable on GPU {self.device_id} for {model_path.name}: {active}"
                )
        return sess

    def _get_det_session(self) -> ort.InferenceSession:
        if self._det_session is None:
            self._det_session = self._build_session(self.det_path)
        return self._det_session

    def _get_rec_session(self) -> ort.InferenceSession:
        if self._rec_session is None:
            self._rec_session = self._build_session(self.rec_path)
        return self._rec_session

    def release_cached_sessions(self, *, keep_rec: int = 0, keep_det: int = 0) -> int:
        """Release DirectML sessions to reclaim GPU VRAM when idle."""
        released = 0
        with self._gpu_lock:
            if keep_det <= 0 and self._det_session is not None:
                self._det_session = None
                released += 1
            if keep_rec <= 0 and self._rec_session is not None:
                self._rec_session = None
                released += 1
            if released > 0:
                gc.collect()
        return released

    def _warmup(self) -> None:
        det_h, det_w = DET_BUCKETS[0]
        det_dummy = np.zeros((1, 3, det_h, det_w), dtype=np.float32)
        with self._gpu_lock:
            det_out = self._get_det_session().run(None, {self._det_input_name: det_dummy})[0]
        if not np.all(np.isfinite(det_out)):
            raise RuntimeError(f"DirectML GPU {self.device_id} det warmup produced non-finite output")

        rec_w = REC_WIDTH_BUCKETS[0]
        rec_dummy = np.zeros((1, 3, REC_IMG_HEIGHT, rec_w), dtype=np.float32)
        with self._gpu_lock:
            rec_out = self._get_rec_session().run(None, {self._rec_input_name: rec_dummy})[0]
        if not np.all(np.isfinite(rec_out)):
            raise RuntimeError(f"DirectML GPU {self.device_id} rec warmup produced non-finite output")

    def prepare_det_item(self, image_bgr: np.ndarray) -> PreparedDetItem | None:
        return prepare_det_item(image_bgr)

    def run_det_tensor(
        self,
        bucket_h: int,
        bucket_w: int,
        batch_tensor: np.ndarray,
        worker_idx: int = 0,
    ) -> np.ndarray:
        """Run batched DirectML detection inference without padding partial tail batches."""
        _ = worker_idx
        if batch_tensor is None or len(batch_tensor) == 0:
            return np.zeros((0, 1, bucket_h, bucket_w), dtype=np.float32)

        max_bs = max(1, int(self.det_batch_size_for_bucket(bucket_h, bucket_w)))
        arr = np.ascontiguousarray(batch_tensor, dtype=np.float32)
        n = int(arr.shape[0])

        if n <= max_bs:
            with self._gpu_lock:
                out = self._get_det_session().run(None, {self._det_input_name: arr})[0]
            return np.asarray(out, dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, n, max_bs):
            chunk = np.ascontiguousarray(arr[start : start + max_bs], dtype=np.float32)
            with self._gpu_lock:
                pred = self._get_det_session().run(None, {self._det_input_name: chunk})[0]
            outputs.append(np.asarray(pred, dtype=np.float32))
            del pred
        return np.concatenate(outputs, axis=0) if len(outputs) > 1 else outputs[0]

    def postprocess_det_map(
        self,
        pred_single: np.ndarray,
        item: PreparedDetItem,
        prob_map_size: tuple[int, int] = (32, 192),
        *,
        lightweight: bool = False,
    ) -> DetPostResult:
        return postprocess_det_map(
            self._get_db_post(),
            pred_single,
            item,
            prob_map_size=prob_map_size,
            lightweight=lightweight,
        )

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
        bucket_w: int,
        norm_crops: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, list[int], list[int]]:
        chws: list[np.ndarray] = []
        actual_rws: list[int] = []
        for norm_crop in norm_crops:
            rec_chw, actual_rw = preprocess_rec_chw(norm_crop, bucket_w, REC_IMG_HEIGHT)
            chws.append(rec_chw)
            actual_rws.append(actual_rw)
        batch_tensor = np.ascontiguousarray(np.stack(chws, axis=0), dtype=np.float32)
        with self._gpu_lock:
            full_probs = self._get_rec_session().run(None, {self._rec_input_name: batch_tensor})[0]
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
        bw = int(bucket_w)
        vocab_size = len(self._ctc_decode.character)
        crop_iter = iter(crops_bgr)
        bs = max(1, int(self.rec_batch_size_for_bucket(bw)))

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
                slot_indices.append(slot_idx)
                valid_crops.append(norm_crop)
                batch_outs.append(None)

            if not batch_outs:
                break

            if valid_crops:
                probs_arr, valid_steps, actual_rws = self._run_rec_minibatch(bw, valid_crops)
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
                out if out is not None else _empty_rec_prob_output(vocab_size)
                for out in batch_outs
            ]

    def run_rec_texts_batch(
        self, crops_bgr: Sequence[np.ndarray]
    ) -> list[tuple[str, float]]:
        if not crops_bgr:
            return []

        results: list[tuple[str, float]] = [("", 0.0)] * len(crops_bgr)
        by_bucket, _ = self._group_rec_crops_by_bucket(crops_bgr)
        chars = self._ctc_decode.character
        for bucket_w in sorted(by_bucket.keys()):
            items = by_bucket[bucket_w]
            bs = self.rec_batch_size_for_bucket(bucket_w)
            for start in range(0, len(items), bs):
                chunk = items[start : start + bs]
                probs_arr, valid_steps, _ = self._run_rec_minibatch(
                    bucket_w,
                    [norm_crop for _, norm_crop in chunk],
                )
                decoded = decode_ctc_with_spaces(probs_arr, valid_steps, chars)
                for (orig_idx, _), (txt, conf) in zip(chunk, decoded):
                    results[orig_idx] = (txt, float(conf))
                del probs_arr

        return results

    def run_rec_probs_batch(self, crops_bgr: list[np.ndarray]) -> list[RecProbOutput]:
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
            for start in range(0, len(items), bs):
                chunk = items[start : start + bs]
                probs_arr, valid_steps, actual_rws = self._run_rec_minibatch(
                    bucket_w,
                    [norm_crop for _, norm_crop in chunk],
                )
                for local_i, ((orig_idx, _), vt, actual_rw) in enumerate(
                    zip(chunk, valid_steps, actual_rws)
                ):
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
        det_out = DetStageOutput(num_frames=len(items))
        if not items:
            return det_out

        bs = self.det_batch_size_for_bucket(bucket_h, bucket_w)
        db_post = self._get_db_post()

        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            batch_tensor = np.stack([item.tensor_chw for item in chunk], axis=0).astype(np.float32)
            det_pred = self.run_det_tensor(bucket_h, bucket_w, batch_tensor, worker_idx=0)

            for local_i, item in enumerate(chunk):
                frame_idx = start + local_i
                pred_single = det_pred[local_i : local_i + 1, :, : item.new_h, : item.new_w]
                raw_boxes, _ = db_post(pred_single, (item.work_h, item.work_w))
                if raw_boxes is None or len(raw_boxes) == 0:
                    continue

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

                    det_out.rec_batches_by_bucket.setdefault(rec_bucket_w, []).append(
                        _RecCropItem(
                            frame_idx=frame_idx,
                            box_idx=box_idx,
                            mapped_box=mapped_box,
                            tensor_chw=rec_chw,
                            resized_w=actual_rw,
                        )
                    )

        return det_out

    def run_rec_stage(
        self, det_out: DetStageOutput
    ) -> list[tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]]:
        n = det_out.num_frames
        if n <= 0:
            return []

        per_frame_hits: list[list[tuple[int, np.ndarray, str, float]]] = [
            [] for _ in range(n)
        ]
        chars = self._ctc_decode.character

        for rec_bucket_w, crop_items in det_out.rec_batches_by_bucket.items():
            if not crop_items:
                continue
            bs = self.rec_batch_size_for_bucket(rec_bucket_w)
            for start in range(0, len(crop_items), bs):
                chunk = crop_items[start : start + bs]
                batch_tensor = np.ascontiguousarray(
                    np.stack([citem.tensor_chw for citem in chunk], axis=0),
                    dtype=np.float32,
                )
                with self._gpu_lock:
                    logits = np.asarray(
                        self._get_rec_session().run(None, {self._rec_input_name: batch_tensor})[0],
                        dtype=np.float32,
                    )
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
                        (citem.box_idx, citem.mapped_box, clean_txt, float(score))
                    )

        results: list[tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]] = []
        for hits in per_frame_hits:
            if not hits:
                results.append((None, (), ()))
                continue
            hits.sort(key=lambda h: h[0])
            boxes_stack = np.stack([h[1] for h in hits], axis=0)
            txts = tuple(h[2] for h in hits)
            scores = tuple(h[3] for h in hits)
            results.append((boxes_stack, txts, scores))
        return results

    def run_batch(
        self, images_bgr: list[np.ndarray]
    ) -> list[tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]]:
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

    def run(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[str, ...], tuple[float, ...]]:
        if image_bgr is None or image_bgr.size == 0:
            return None, (), ()
        return self.run_batch([image_bgr])[0]
