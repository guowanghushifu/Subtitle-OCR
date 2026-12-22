"""Automatic main subtitle ROI detection from periodic multi-frame visual sampling."""

from __future__ import annotations

import hashlib
import math
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..models import NormalizedRect, RoiRole, VideoMeta
from .candidates import _credit_fields
from .coreml_static import PreparedDetItem, decode_ctc_with_spaces
from .ffmpeg import (
    build_hdr_to_sdr_lut,
    extract_fast_keyframe_crop,
    extract_single_frame,
    ocr_decode_options,
    probe_video,
    stream_roi_frames,
)
from .fingerprints import count_distinct_visual_clusters, dedup_boxes_by_visual
from .line_layout import group_items_into_lines
from .measurements import DetBox, box_angle_limit, build_det_box, detect_polarity
from .observations import Reading
from .ocr_engine import OcrEngine
from .text_merger import normalize_for_compare

SEARCH_Y_START = 0.53
SEARCH_Y_END = 1.00
SEARCH_MAX_WIDTH = 960
DEFAULT_PASS1_SAMPLES = 64
SHORT_VIDEO_STREAM_THRESHOLD_SEC = 45.0
PASS2_TRIGGER_MIN_HITS = 12
MIN_AUTO_ROI_WIDTH = 0.85
MAX_SUBTITLE_BANDS = 3
MAX_VERIFICATION_FRAMES = 6


@dataclass(slots=True)
class AutoDetectRoiResult:
    """Result summary produced by automatic primary subtitle ROI detection."""

    detected: bool
    rect: NormalizedRect | None = None
    sample_interval_sec: float = 0.0
    sampled_frames: int = 0
    matched_frames: int = 0
    band_count: int = 0
    align_mode: str = "free"
    sample_texts: tuple[str, ...] = ()
    reason: str = ""


def _sampling_margin(duration_sec: float) -> float:
    """Seconds excluded at each end for automatic ROI detection only."""
    if duration_sec < 30.0:
        return 0.0
    return duration_sec * (0.05 if duration_sec < 600.0 else 0.10)


def plan_sample_timestamps(
    duration_sec: float,
    target_samples: int = DEFAULT_PASS1_SAMPLES,
) -> tuple[list[float], list[float], float]:
    """Plan Pass 1 and interleaved Pass 2 sampling timestamps + interval in seconds."""
    dur = float(duration_sec)
    if dur <= 0.0:
        return [], [], 2.0

    if dur <= 2.0:
        if dur < 0.5:
            pass1 = [round(dur * 0.5, 3)]
        else:
            pass1 = [round(dur * f, 3) for f in (0.25, 0.50, 0.75)]
        interval = max(0.5, round(dur / max(1, len(pass1)), 2))
        return pass1, [], interval

    n_target = max(1, int(target_samples))
    if dur < 30.0:
        margin = min(0.5, 0.05 * dur)
        start = margin
        end = max(start, dur - margin)
        span = max(0.1, end - start)
        raw_step = span / float(max(1, min(n_target, int(span / 0.5) + 1)))
        interval = max(0.5, round(raw_step * 2.0) / 2.0)
    else:
        start = _sampling_margin(dur)
        end = dur - start
        span = end - start
        raw_step = span / float(n_target)
        interval = (
            max(1.0, round(raw_step * 2.0) / 2.0)
            if dur < 600.0 and raw_step < 5.0
            else float(max(1, round(raw_step)))
        )

    pass1: list[float] = []
    max_entries = n_target + 4
    i = 0
    while len(pass1) < max_entries:
        t = start + i * interval
        if t > end + 1e-6:
            break
        pass1.append(round(min(end, t), 3))
        i += 1

    pass2 = [
        round(t + 0.5 * interval, 3)
        for t in pass1
        if t + 0.5 * interval <= end + 1e-6
    ]
    return pass1, pass2, interval


def _frame_signature(image_bgr: np.ndarray) -> bytes:
    return hashlib.blake2b(image_bgr[::4, ::4].tobytes(), digest_size=8).digest()


def _in_text_stack(row: DetBox, rows: list[DetBox]) -> bool:
    """Find a column of adjacent, similarly sized lines, not unrelated text nearby."""
    if len(rows) <= MAX_SUBTITLE_BANDS:
        return False
    # Count baselines, not words. A separate line above/below the block
    # (or drawn at a different scale) can still be the dialogue.
    offsets = [
        (other.cy - row.cy) / row.bh
        for other in rows
        if min(row.bh, other.bh) >= 0.7 * max(row.bh, other.bh)
        and min(row.x2, other.x2) - max(row.x1, other.x1) >= 0.5 * min(row.bw, other.bw)
    ]
    count = 1
    for direction in (-1, 1):
        prev = 0.0
        for offset in sorted(direction * dy for dy in offsets if direction * dy > 0):
            if offset - prev < 0.5:
                continue
            if offset - prev > 2:
                break
            prev = offset
            count += 1
    return count > MAX_SUBTITLE_BANDS


def _has_temporal_support(times: list[float], duration_sec: float) -> bool:
    """Require recurrence beyond one local sequence, even after denser sampling."""
    if len(times) < 2:
        return False
    # Short extracts can consist of a single scene. On long sources use
    # separation in video time, independent of pass, sample count and bin edges.
    first, last = min(times), max(times)
    if duration_sec <= SHORT_VIDEO_STREAM_THRESHOLD_SEC:
        return last > first
    # A title card and a closing roll alone must not support each other.
    gap = duration_sec / 10
    return any(first + gap <= t <= last - gap for t in times)


def _verification_frames(
    by_frame: dict[int, DetBox], frames: list[tuple[float, np.ndarray]]
) -> list[int]:
    """Spend the existing OCR budget on separated times, not the densest burst."""
    remaining = sorted(by_frame)
    if len(remaining) <= MAX_VERIFICATION_FRAMES:
        return remaining
    selected = [remaining.pop(0), remaining.pop()]
    while len(selected) < MAX_VERIFICATION_FRAMES:
        index = max(
            remaining,
            key=lambda i: min(abs(frames[i][0] - frames[j][0]) for j in selected),
        )
        selected.append(index)
        remaining.remove(index)
    return sorted(selected)


def _merge_frame_boxes_into_lines(
    frame_boxes: list[list[DetBox]],
    search_y_start: float,
) -> list[list[DetBox]]:
    """Pre-filter raw DetBoxes and merge tightly adjacent same-line boxes per frame."""
    merged_frames: list[list[DetBox]] = []
    for boxes in frame_boxes:
        filtered: list[DetBox] = []
        for b in boxes:
            if b.angle_deg > box_angle_limit(b, 7.0):
                continue
            if b.bh < 0.015 or b.bh > 0.20:
                continue
            if b.y1 <= search_y_start + 0.004 and b.y2 < search_y_start + 0.12:
                continue
            if b.visual.contrast < 40.0 or b.visual.grad95 < 90.0:
                continue
            filtered.append(b)

        if not filtered:
            merged_frames.append([])
            continue

        # Detect repeated columns before horizontal merging erases the gaps.
        # Only exclude the actual cells, never the entire frame.
        if len(filtered) >= 3:
            readings = [Reading(b) for b in filtered]
            fields = _credit_fields([r for r in readings if r.box.box is not None])
            filtered = [r.box for r in readings if r not in fields]
        items = [(b.x1, b.y1, b.x2, b.y2, b) for b in filtered]
        frame_lines: list[DetBox] = []
        for line in group_items_into_lines(items):
            clusters: list[list[DetBox]] = []
            for _, _, _, _, b in line:
                if not clusters:
                    clusters.append([b])
                    continue
                prev_x2 = max(x.x2 for x in clusters[-1])
                prev_bh = float(np.median([x.bh for x in clusters[-1]]))
                if (b.x1 - prev_x2) <= 0.055 and 0.55 <= (b.bh / max(1e-4, prev_bh)) <= 1.80:
                    clusters[-1].append(b)
                else:
                    clusters.append([b])

            for cl in clusters:
                if len(cl) == 1:
                    frame_lines.append(cl[0])
                    continue
                x1 = min(b.x1 for b in cl)
                y1 = min(b.y1 for b in cl)
                x2 = max(b.x2 for b in cl)
                y2 = max(b.y2 for b in cl)
                rep = max(cl, key=lambda item: item.bw)
                valid_pts = [
                    b.box
                    for b in cl
                    if b.box is not None and b.box.ndim == 2 and b.box.shape[0] >= 4
                ]
                if valid_pts:
                    px1 = min(float(np.min(p[:, 0])) for p in valid_pts)
                    py1 = min(float(np.min(p[:, 1])) for p in valid_pts)
                    px2 = max(float(np.max(p[:, 0])) for p in valid_pts)
                    py2 = max(float(np.max(p[:, 1])) for p in valid_pts)
                    pts = np.array(
                        [[px1, py1], [px2, py1], [px2, py2], [px1, py2]],
                        dtype=np.float32,
                    )
                else:
                    pts = rep.box
                frame_lines.append(
                    DetBox(
                        box=pts,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        cx=0.5 * (x1 + x2),
                        cy=0.5 * (y1 + y2),
                        bh=max(1e-4, y2 - y1),
                        bw=max(1e-4, x2 - x1),
                        angle_deg=rep.angle_deg,
                        visual=rep.visual,
                    )
                )
        merged_frames.append([b for b in frame_lines if not _in_text_stack(b, frame_lines)])
    return merged_frames


def _append_companion_bands(
    candidates: list[tuple[int, DetBox]],
    *,
    min_hits: int,
    bands: list[tuple[float, float, list[DetBox]]],
    max_total_bands: int = MAX_SUBTITLE_BANDS,
    allow_single_cluster_fn: Callable[[dict[int, DetBox], float], bool] | None = None,
) -> None:
    """Greedily append vertically adjacent companion bands (bilingual / multi-line wraps)."""
    remaining = list(candidates)
    while len(bands) < max_total_bands and remaining:
        cy_bins: dict[int, list[tuple[int, DetBox]]] = {}
        for fi, b in remaining:
            cy_bins.setdefault(int(round(b.cy * 200.0)), []).append((fi, b))

        best_cand: tuple[int, float, float, float, list[DetBox]] | None = None
        for cb in sorted(cy_bins):
            ccy = cb / 200.0
            grp = [
                (fi, b)
                for k in range(cb - 4, cb + 5)
                for fi, b in cy_bins.get(k, ())
                if abs(b.cy - ccy) <= 0.020
            ]
            by_frame: dict[int, DetBox] = {}
            for fi, b in grp:
                prev = by_frame.get(fi)
                if prev is None or abs(b.cy - ccy) < abs(prev.cy - ccy):
                    by_frame[fi] = b

            hits = len(by_frame)
            if hits < min_hits:
                continue
            sboxes = list(by_frame.values())
            s_cy = float(np.median([b.cy for b in sboxes]))
            if count_distinct_visual_clusters(sboxes, cap=5) < 2:
                if allow_single_cluster_fn is None or not allow_single_cluster_fn(by_frame, s_cy):
                    continue

            s_y1 = float(np.percentile([b.y1 for b in sboxes], 10))
            s_y2 = float(np.percentile([b.y2 for b in sboxes], 90))
            s_bh = float(np.median([b.bh for b in sboxes]))

            if any(abs(s_cy - eb_cy) <= max(0.022, 0.55 * eb_bh) for eb_cy, eb_bh, _ in bands):
                continue

            adjacent = False
            for _bcy, bbh, bboxes in bands:
                by1 = float(np.percentile([x.y1 for x in bboxes], 10))
                by2 = float(np.percentile([x.y2 for x in bboxes], 90))
                gap = max(s_y1 - by2, by1 - s_y2)
                if gap <= max(0.04, 1.0 * max(bbh, s_bh)):
                    adjacent = True
                    break
            if not adjacent:
                continue

            prim_dist = abs(s_cy - bands[0][0])
            if (
                best_cand is None
                or hits > best_cand[0]
                or (hits == best_cand[0] and prim_dist < best_cand[1])
            ):
                best_cand = (hits, prim_dist, s_cy, s_bh, sboxes)

        if best_cand is None:
            break
        _, _, best_cy, best_bh, best_boxes = best_cand
        bands.append((best_cy, best_bh, best_boxes))
        prune_r = max(0.022, 0.55 * best_bh)
        remaining = [(fi, b) for fi, b in remaining if abs(b.cy - best_cy) > prune_r]


def estimate_main_roi_from_detections(
    frame_boxes: list[list[DetBox]],
    timestamps: list[float],
    duration_sec: float,
    *,
    verify_band_fn: Callable[[dict[int, DetBox]], tuple[bool, list[str]]] | None = None,
    search_y_start: float = SEARCH_Y_START,
) -> AutoDetectRoiResult:
    """Estimate primary subtitle ROI from full-frame normalized DetBoxes across sampled frames."""
    n_frames = len(frame_boxes)
    if n_frames == 0:
        return AutoDetectRoiResult(
            detected=False,
            sampled_frames=0,
            reason="未能解码到有效视频帧",
        )

    merged_frames = _merge_frame_boxes_into_lines(frame_boxes, search_y_start=search_y_start)
    indexed = [(fi, b) for fi, fb in enumerate(merged_frames) for b in fb]
    if len(indexed) < 3:
        return AutoDetectRoiResult(
            detected=False,
            sampled_frames=n_frames,
            reason="未检测到足够的主字幕候选区域",
        )

    span_sec = max(
        1.0,
        float(duration_sec)
        if duration_sec > 0.0
        else ((max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 1.0),
    )

    cy_bins: dict[int, list[tuple[int, DetBox]]] = {}
    for fi, b in indexed:
        cy_bins.setdefault(int(round(b.cy * 200.0)), []).append((fi, b))

    def _eval_hypothesis(
        cand_cy: float,
        mode: str,
        pairs: list[tuple[int, DetBox]],
    ) -> tuple[float, str, float, float, float, float, int, int, dict[int, DetBox]] | None:
        by_frame: dict[int, DetBox] = {}
        for fi, b in pairs:
            prev = by_frame.get(fi)
            if prev is None or (
                abs(b.cy - cand_cy),
                -b.bw,
            ) < (abs(prev.cy - cand_cy), -prev.bw):
                by_frame[fi] = b

        frame_hits = len(by_frame)
        if frame_hits < 3:
            return None
        cboxes = list(by_frame.values())
        dist_vis = count_distinct_visual_clusters(cboxes, cap=17)
        if dist_vis < 2:
            return None

        dedup = dedup_boxes_by_visual(cboxes, 2) or cboxes
        bhs = [b.bh for b in dedup]
        cys = [b.cy for b in dedup]
        bws = [b.bw for b in dedup]
        med_bh = float(np.median(bhs))
        med_cy = float(np.median(cys))
        iqr_cy = float(np.percentile(cys, 75) - np.percentile(cys, 25))
        bw_span = float(np.percentile(bws, 90) - np.percentile(bws, 10))

        if mode == "center":
            vals = [b.cx for b in dedup]
            iqr_a = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            anc = float(np.median(vals))
            if abs(anc - 0.50) <= 0.06:
                align_bonus = 2.6
            else:
                tightness = max(0.0, 1.0 - iqr_a / 0.04)
                align_bonus = 1.35 * (1.0 + 0.25 * tightness)
        elif mode == "left":
            vals = [b.x1 for b in dedup]
            iqr_a = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            anc = float(np.median(vals))
            tightness = max(0.0, 1.0 - iqr_a / 0.04)
            align_bonus = 1.35 * (1.0 + 0.25 * tightness)
        elif mode == "right":
            vals = [b.x2 for b in dedup]
            iqr_a = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            anc = float(np.median(vals))
            tightness = max(0.0, 1.0 - iqr_a / 0.04)
            align_bonus = 1.35 * (1.0 + 0.25 * tightness)
        else:
            iqr_a = 0.25
            anc = 0.50
            align_bonus = 0.65

        hit_ts = [timestamps[fi] for fi in by_frame if 0 <= fi < len(timestamps)]
        if not _has_temporal_support(hit_ts, duration_sec):
            return None
        t_span = (max(hit_ts) - min(hit_ts)) / span_sec
        quintiles = len({min(4, max(0, int(5.0 * t / span_sec))) for t in hit_ts})
        temp_factor = 0.55 + 0.55 * min(1.0, t_span / 0.65) + 0.35 * (quintiles / 5.0)

        wvar_bonus = 1.30 if bw_span >= 0.03 else 0.80
        tight_bonus = 1.30 if iqr_cy <= 0.010 else 1.0
        pos_prior = 1.0 + 0.50 * max(0.0, min(1.0, (med_cy - 0.65) / 0.25))
        med_c = max(1.0, float(np.median([b.visual.contrast for b in dedup])))
        med_g = max(1.0, float(np.median([b.visual.grad95 for b in dedup])))
        med_o = float(np.median([b.visual.outline_score for b in dedup]))
        vis_score = math.sqrt(med_c * med_g) * (0.5 + 0.5 * med_o)
        tol = max(0.010, min(0.018, 0.22 * med_bh))
        center_f = max(0.25, 1.0 - 0.75 * min(1.0, abs(med_cy - cand_cy) / max(1e-4, tol)))
        score = (
            frame_hits
            * (1.0 + 0.45 * min(dist_vis, 16))
            * align_bonus
            * temp_factor
            * wvar_bonus
            * tight_bonus
            * pos_prior
            * vis_score
            * math.sqrt(max(0.02, med_bh))
            * center_f
        )
        align_tol = max(0.055, 4.0 * iqr_a) if mode != "free" else 1.0
        return (score, mode, anc, align_tol, med_cy, med_bh, frame_hits, dist_vis, by_frame)

    scored: list[
        tuple[float, str, float, float, float, float, int, int, dict[int, DetBox]]
    ] = []
    for c_bin in sorted(cy_bins):
        cand_cy = c_bin / 200.0
        raw_pairs = [
            pair
            for kb in range(c_bin - 4, c_bin + 5)
            for pair in cy_bins.get(kb, ())
            if abs(pair[1].cy - cand_cy) <= 0.020
        ]
        if len(raw_pairs) < 3:
            continue
        med_bh_init = float(np.median([b.bh for _, b in raw_pairs]))
        cy_tol = max(0.010, min(0.018, 0.22 * med_bh_init))
        tight_pairs = [
            (fi, b)
            for fi, b in raw_pairs
            if abs(b.cy - cand_cy) <= cy_tol and 0.60 * med_bh_init <= b.bh <= 1.50 * med_bh_init
        ]
        if len(tight_pairs) < 3:
            continue

        # 1) Screen-centered
        ctr_pairs = [(fi, b) for fi, b in tight_pairs if abs(b.cx - 0.50) <= 0.06]
        if len(ctr_pairs) >= 3:
            h = _eval_hypothesis(cand_cy, "center", ctr_pairs)
            if h is not None:
                scored.append(h)

        # 2) Quantized cx bins
        for xb in sorted({int(round(b.cx * 40.0)) for _, b in tight_pairs}):
            xc = xb / 40.0
            sub = [(fi, b) for fi, b in tight_pairs if abs(b.cx - xc) <= 0.045]
            if len(sub) >= 3:
                h = _eval_hypothesis(cand_cy, "center", sub)
                if h is not None:
                    scored.append(h)

        # 3) Quantized x1 left-aligned bins
        for xb in sorted({int(round(b.x1 * 40.0)) for _, b in tight_pairs}):
            x1c = xb / 40.0
            sub = [(fi, b) for fi, b in tight_pairs if abs(b.x1 - x1c) <= 0.035]
            if len(sub) >= 3:
                h = _eval_hypothesis(cand_cy, "left", sub)
                if h is not None:
                    scored.append(h)

        # 4) Quantized x2 right-aligned bins
        for xb in sorted({int(round(b.x2 * 40.0)) for _, b in tight_pairs}):
            x2c = xb / 40.0
            sub = [(fi, b) for fi, b in tight_pairs if abs(b.x2 - x2c) <= 0.035]
            if len(sub) >= 3:
                h = _eval_hypothesis(cand_cy, "right", sub)
                if h is not None:
                    scored.append(h)

        # 5) Free alignment fallback
        h = _eval_hypothesis(cand_cy, "free", tight_pairs)
        if h is not None:
            scored.append(h)

    if not scored:
        return AutoDetectRoiResult(
            detected=False,
            sampled_frames=n_frames,
            reason="未发现能在不同时段稳定复现的主字幕版式。",
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: tuple[
        tuple[float, str, float, float, float, float, int, int, dict[int, DetBox]],
        list[str],
    ] | None = None
    tested_keys: set[tuple[str, float, float]] = set()
    rejected_bands: list[tuple[float, float]] = []

    for cand in scored:
        dkey = (cand[1], round(cand[4], 2), round(cand[2], 2))
        if dkey in tested_keys:
            continue
        tested_keys.add(dkey)
        if verify_band_fn is not None:
            ok, txts = verify_band_fn(cand[8])
            if ok:
                chosen = (cand, txts)
                break
            rejected_bands.append((cand[4], cand[5]))
        else:
            chosen = (cand, [])
            break
        if len(tested_keys) >= 5:
            break

    if chosen is None:
        return AutoDetectRoiResult(
            detected=False,
            sampled_frames=n_frames,
            reason="未通过文本识别校验，可能无清晰主字幕或仅为背景文字/水印",
        )

    (
        _score,
        align_mode,
        align_anchor,
        align_tol,
        prim_cy,
        prim_bh,
        _prim_hits,
        _prim_dist,
        prim_by_frame,
    ), sample_texts = chosen

    def _matches_align(b: DetBox, tol_extra: float = 0.0) -> bool:
        t = align_tol + tol_extra
        if align_mode == "center":
            return abs(b.cx - align_anchor) <= t
        if align_mode == "left":
            return abs(b.x1 - align_anchor) <= t
        if align_mode == "right":
            return abs(b.x2 - align_anchor) <= t
        return True

    prim_kept = {fi: b for fi, b in prim_by_frame.items() if _matches_align(b)}
    if len(prim_kept) < 3:
        prim_kept = prim_by_frame

    prim_boxes = list(prim_kept.values())
    prim_dedup = dedup_boxes_by_visual(prim_boxes, 2) or prim_boxes
    med_p05 = float(np.median([b.visual.p05 for b in prim_dedup]))
    med_p50 = float(np.median([b.visual.p50 for b in prim_dedup]))
    med_p95 = float(np.median([b.visual.p95 for b in prim_dedup]))
    med_con = float(np.median([b.visual.contrast for b in prim_dedup]))
    med_grad = float(np.median([b.visual.grad95 for b in prim_dedup]))
    polarity = detect_polarity(med_p05, med_p50, med_p95)

    def _same_polarity(b: DetBox) -> bool:
        return detect_polarity(b.visual.p05, b.visual.p50, b.visual.p95) == polarity

    def _is_rejected_band(b: DetBox) -> bool:
        return any(
            abs(rej_cy - prim_cy) > max(0.022, 0.55 * prim_bh)
            and abs(b.cy - rej_cy) <= max(0.022, 0.55 * rej_bh)
            for rej_cy, rej_bh in rejected_bands
        )

    bands: list[tuple[float, float, list[DetBox]]] = [(prim_cy, prim_bh, prim_boxes)]

    # Pass A: Co-occurring secondary bands (bilingual & bottom-anchored wraps)
    co_cands: list[tuple[int, DetBox]] = []
    for fi in prim_kept:
        for b in merged_frames[fi]:
            if abs(b.cy - prim_cy) <= max(0.022, 0.55 * prim_bh):
                continue
            if _is_rejected_band(b):
                continue
            if not (0.40 * prim_bh <= b.bh <= 1.70 * prim_bh):
                continue
            if not _matches_align(b, tol_extra=0.02):
                continue
            if not _same_polarity(b):
                continue
            if b.visual.contrast < max(40.0, 0.40 * med_con) or b.visual.grad95 < 0.35 * med_grad:
                continue
            co_cands.append((fi, b))

    def _allow_transient_single_cue(by_frame: dict[int, DetBox], s_cy: float) -> bool:
        if len(by_frame) < 2 or (len(prim_kept) - len(by_frame)) < 2:
            return False
        hit_ts = [timestamps[fi] for fi in by_frame if 0 <= fi < len(timestamps)]
        if len(hit_ts) < 2 or (max(hit_ts) - min(hit_ts)) > 6.0:
            return False
        for fi, fb in enumerate(merged_frames):
            if fi in prim_kept:
                continue
            if any(
                abs(b.cy - s_cy) <= 0.020 and _matches_align(b, tol_extra=0.02)
                for b in fb
            ):
                return False
        return True

    _append_companion_bands(
        co_cands,
        min_hits=max(2, int(0.12 * len(prim_kept))),
        bands=bands,
        allow_single_cluster_fn=_allow_transient_single_cue,
    )

    # Pass B: Alternating multi-line wrapped frames (1-line / 2-line switching)
    if len(bands) < MAX_SUBTITLE_BANDS:
        wrap_cands: list[tuple[int, DetBox]] = []
        for fi, fb in enumerate(merged_frames):
            if fi in prim_kept or not fb:
                continue
            cand_in_frame = [
                b
                for b in fb
                if _matches_align(b, tol_extra=0.02)
                and _same_polarity(b)
                and (0.65 * prim_bh <= b.bh <= 1.35 * prim_bh)
                and b.visual.contrast >= max(40.0, 0.45 * med_con)
                and b.visual.grad95 >= 0.45 * med_grad
                and abs(b.cy - prim_cy) <= 1.8 * prim_bh
            ]
            if len(cand_in_frame) < 2:
                continue

            cand_in_frame.sort(key=lambda item: item.cy)
            paired: list[DetBox] = []
            max_gap = max(0.04, 1.0 * prim_bh)
            for idx_a in range(len(cand_in_frame)):
                ba = cand_in_frame[idx_a]
                has_pair = False
                for idx_b in range(len(cand_in_frame)):
                    if idx_a == idx_b:
                        continue
                    bb = cand_in_frame[idx_b]
                    v_ov = min(ba.y2, bb.y2) - max(ba.y1, bb.y1)
                    if v_ov >= 0.3 * min(ba.bh, bb.bh):
                        continue
                    gap = max(ba.y1 - bb.y2, bb.y1 - ba.y2)
                    if gap <= max_gap:
                        has_pair = True
                        break
                if has_pair and not _is_rejected_band(ba) and all(
                    abs(ba.cy - eb_cy) > max(0.022, 0.55 * eb_bh)
                    for eb_cy, eb_bh, _ in bands
                ):
                    paired.append(ba)
            for b in paired:
                wrap_cands.append((fi, b))

        _append_companion_bands(wrap_cands, min_hits=2, bands=bands)

    # Compute final tight vertical bounds (no extra vertical padding) and safe horizontal width
    y1 = min(float(np.percentile([b.y1 for b in bs], 10)) for _, _, bs in bands)
    y2 = max(float(np.percentile([b.y2 for b in bs], 90)) for _, _, bs in bands)
    ry1 = max(0.0, y1)
    ry2 = min(1.0, y2)

    all_kept = [b for _, _, bs in bands for b in bs]
    if align_mode == "center":
        min_half = 0.5 * MIN_AUTO_ROI_WIDTH
        center = 0.50 if abs(align_anchor - 0.50) <= 0.02 else align_anchor
        obs_half = max(max(center - b.x1, b.x2 - center) for b in all_kept)
        half_w = max(min_half, obs_half + 0.08)
        max_sym = min(center - 0.02, 0.98 - center)
        if half_w > max_sym:
            half_w = max(min(0.49, obs_half + 0.03), max_sym)
        rx1 = max(0.01, center - half_w)
        rx2 = min(0.99, center + half_w)
        if (rx2 - rx1) < MIN_AUTO_ROI_WIDTH:
            rx2 = min(0.99, rx1 + MIN_AUTO_ROI_WIDTH)
            rx1 = max(0.01, rx2 - MIN_AUTO_ROI_WIDTH)
    elif align_mode == "left":
        rx1 = max(0.01, float(np.percentile([b.x1 for b in all_kept], 10)) - 0.03)
        rx2 = min(0.99, max(max(b.x2 for b in all_kept) + 0.15, rx1 + MIN_AUTO_ROI_WIDTH))
        if (rx2 - rx1) < MIN_AUTO_ROI_WIDTH:
            rx1 = max(0.01, rx2 - MIN_AUTO_ROI_WIDTH)
    elif align_mode == "right":
        rx2 = min(0.99, float(np.percentile([b.x2 for b in all_kept], 90)) + 0.03)
        rx1 = max(0.01, min(min(b.x1 for b in all_kept) - 0.15, rx2 - MIN_AUTO_ROI_WIDTH))
        if (rx2 - rx1) < MIN_AUTO_ROI_WIDTH:
            rx2 = min(0.99, rx1 + MIN_AUTO_ROI_WIDTH)
    else:
        obs_x1 = min(b.x1 for b in all_kept) - 0.06
        obs_x2 = max(b.x2 for b in all_kept) + 0.06
        mid = 0.5 * (obs_x1 + obs_x2)
        if abs(mid - 0.50) <= 0.05:
            mid = 0.50
        hw = max(0.5 * MIN_AUTO_ROI_WIDTH, 0.5 * (obs_x2 - obs_x1))
        rx1 = max(0.01, mid - hw)
        rx2 = min(0.99, mid + hw)
        if (rx2 - rx1) < MIN_AUTO_ROI_WIDTH:
            rx2 = min(0.99, rx1 + MIN_AUTO_ROI_WIDTH)
            rx1 = max(0.01, rx2 - MIN_AUTO_ROI_WIDTH)

    rect = NormalizedRect(rx1, ry1, rx2 - rx1, ry2 - ry1).clamped()
    return AutoDetectRoiResult(
        detected=True,
        rect=rect,
        sampled_frames=n_frames,
        matched_frames=len(prim_kept),
        band_count=len(bands),
        align_mode=align_mode,
        sample_texts=tuple(sample_texts[:3]),
    )


def _detect_frames_to_full_boxes(
    ocr_engine: OcrEngine,
    frames: list[tuple[float, np.ndarray]],
    *,
    crop_y: int,
    crop_h: int,
    full_height: int,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    prog_start: float = 0.45,
    prog_end: float = 0.65,
    prog_msg: str = "正在全画面查找主字幕…",
) -> list[list[DetBox]]:
    """Run batched detection across sampled search-strip frames and map boxes to full frame."""
    if not frames:
        return []

    n = len(frames)
    det_results: list[Any] = [None] * n

    if (
        hasattr(ocr_engine, "prepare_det_item")
        and hasattr(ocr_engine, "run_det_tensor")
        and hasattr(ocr_engine, "postprocess_det_map")
    ):
        by_bucket: dict[tuple[int, int], list[tuple[int, PreparedDetItem]]] = {}
        for idx, (_, img) in enumerate(frames):
            if cancel_event is not None and cancel_event.is_set():
                return [[] for _ in frames]
            item = ocr_engine.prepare_det_item(img)
            if item is not None:
                by_bucket.setdefault((item.bucket_h, item.bucket_w), []).append((idx, item))

        total_buckets = max(1, len(by_bucket))
        done_b = 0
        for (bh, bw), grp in by_bucket.items():
            if cancel_event is not None and cancel_event.is_set():
                return [[] for _ in frames]
            batch_tensor = np.stack([it.tensor_chw for _, it in grp], axis=0)
            preds = ocr_engine.run_det_tensor(bh, bw, batch_tensor, worker_idx=0)
            for local_i, (orig_idx, it) in enumerate(grp):
                if cancel_event is not None and cancel_event.is_set():
                    return [[] for _ in frames]
                det_results[orig_idx] = ocr_engine.postprocess_det_map(
                    preds[local_i : local_i + 1], it
                )
            done_b += 1
            if on_progress:
                pct = prog_start + (prog_end - prog_start) * (done_b / float(total_buckets))
                on_progress(pct, prog_msg)
    else:
        for idx, (_, img) in enumerate(frames):
            if cancel_event is not None and cancel_event.is_set():
                return [[] for _ in frames]
            det_results[idx] = ocr_engine.detect_frame_raw(img)
            if on_progress:
                pct = prog_start + (prog_end - prog_start) * ((idx + 1) / float(n))
                on_progress(pct, prog_msg)

    fh = float(max(1, full_height))
    out: list[list[DetBox]] = []
    for dr in det_results:
        if dr is None:
            out.append([])
            continue
        fboxes: list[DetBox] = []
        for box, vis in zip(dr.boxes, dr.visuals):
            db = build_det_box(box, dr.ori_w, dr.ori_h, vis)
            if db is None:
                continue
            fy1 = (crop_y + db.y1 * crop_h) / fh
            fy2 = (crop_y + db.y2 * crop_h) / fh
            fbh = max(1e-4, fy2 - fy1)
            fboxes.append(
                DetBox(
                    box=db.box,
                    x1=db.x1,
                    y1=fy1,
                    x2=db.x2,
                    y2=fy2,
                    cx=db.cx,
                    cy=0.5 * (fy1 + fy2),
                    bh=fbh,
                    bw=db.bw,
                    angle_deg=db.angle_deg,
                    visual=vis,
                )
            )
        out.append(fboxes)
    return out


def _sample_fast_frames(
    video_path: Path,
    ffmpeg_path: Path,
    timestamps: list[float],
    *,
    sample_window: tuple[float, float],
    crop_rect: tuple[int, int, int, int],
    output_size: tuple[int, int],
    hdr_lut: np.ndarray | None,
    seen_sigs: set[bytes],
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    prog_start: float = 0.05,
    prog_end: float = 0.40,
    prog_msg: str = "正在抽取视频画面…",
) -> tuple[list[tuple[float, np.ndarray]], int]:
    """Sample frames concurrently via fast keyframe crop and deduplicate identical snaps."""
    if not timestamps:
        return [], 0

    max_workers = min(6, os.cpu_count() or 4, len(timestamps))
    raw_by_idx: dict[int, np.ndarray | None] = {}
    total = len(timestamps)
    completed = 0

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        fut_to_idx = {
            ex.submit(
                extract_fast_keyframe_crop,
                video_path,
                ts,
                ffmpeg_path,
                crop_rect,
                output_size,
                hdr_lut,
                sample_window=sample_window,
            ): idx
            for idx, ts in enumerate(timestamps)
        }
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            if cancel_event is not None and cancel_event.is_set():
                for pending in fut_to_idx:
                    pending.cancel()
                break
            try:
                raw_by_idx[idx] = fut.result()
            except Exception:
                raw_by_idx[idx] = None
            completed += 1
            if on_progress:
                pct = prog_start + (prog_end - prog_start) * (completed / float(total))
                on_progress(pct, prog_msg)

    if cancel_event is not None and cancel_event.is_set():
        return [], 0

    decoded_count = 0
    unique_frames: list[tuple[float, np.ndarray]] = []
    for idx, ts in enumerate(timestamps):
        img = raw_by_idx.get(idx)
        if img is None:
            continue
        decoded_count += 1
        sig = _frame_signature(img)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        unique_frames.append((ts, img))
    return unique_frames, decoded_count


def _sample_accurate_frames(
    video_path: Path,
    ffmpeg_path: Path,
    timestamps: list[float],
    *,
    crop_rect: tuple[int, int, int, int],
    output_size: tuple[int, int],
    hdr_lut: np.ndarray | None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    prog_start: float = 0.05,
    prog_end: float = 0.40,
    use_hwaccel: bool = True,
    gpu_device_id: int = -1,
) -> list[tuple[float, np.ndarray]]:
    """Accurate single-frame extraction fallback when keyframe-only sampling returns too few frames."""
    if not timestamps:
        return []
    out_w, out_h = output_size
    _, _, cw, ch = crop_rect
    need_resize = (out_w, out_h) != (cw, ch)
    max_workers = min(4, os.cpu_count() or 4, len(timestamps))
    raw_by_idx: dict[int, np.ndarray | None] = {}
    total = len(timestamps)
    completed = 0
    hw_kwargs: dict[str, Any] = {}
    if not use_hwaccel:
        hw_kwargs["use_hwaccel"] = False
    if gpu_device_id >= 0:
        hw_kwargs["gpu_device_id"] = gpu_device_id

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        fut_to_idx = {
            ex.submit(
                extract_single_frame,
                video_path,
                ts,
                ffmpeg_path,
                None,
                crop_rect,
                hdr_lut,
                **hw_kwargs,
            ): idx
            for idx, ts in enumerate(timestamps)
        }
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            if cancel_event is not None and cancel_event.is_set():
                for pending in fut_to_idx:
                    pending.cancel()
                break
            try:
                img = fut.result()
                if img is not None and need_resize:
                    img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
                raw_by_idx[idx] = img
            except Exception:
                raw_by_idx[idx] = None
            completed += 1
            if on_progress:
                pct = prog_start + (prog_end - prog_start) * (completed / float(total))
                on_progress(pct, "正在按指定时间提取画面…")

    if cancel_event is not None and cancel_event.is_set():
        return []

    return [
        (ts, raw_by_idx[idx])  # type: ignore[misc]
        for idx, ts in enumerate(timestamps)
        if raw_by_idx.get(idx) is not None
    ]


def _sample_stream_frames(
    video_path: Path,
    ffmpeg_path: Path,
    duration_sec: float,
    *,
    crop_rect: tuple[int, int, int, int],
    output_size: tuple[int, int],
    hdr_lut: np.ndarray | None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    prog_start: float = 0.05,
    prog_end: float = 0.40,
    use_hwaccel: bool = True,
    gpu_device_id: int = -1,
) -> tuple[list[tuple[float, np.ndarray]], float]:
    """Single-pass streaming frame sampler for short or unknown-duration videos."""
    margin = _sampling_margin(duration_sec)
    span = duration_sec - 2 * margin if duration_sec > 0.0 else 20.0
    sample_fps = min(
        2.0,
        max(0.5, DEFAULT_PASS1_SAMPLES / max(1.0, span)),
    )
    interval_sec = round(1.0 / sample_fps, 2)
    out_w, out_h = output_size
    _, _, cw, ch = crop_rect
    need_resize = (out_w, out_h) != (cw, ch)
    max_frames = DEFAULT_PASS1_SAMPLES + 4

    frames: list[tuple[float, np.ndarray]] = []
    est_total = max(1, min(max_frames, int(round(span * sample_fps))))
    hw_kwargs: dict[str, Any] = {}
    if not use_hwaccel:
        hw_kwargs["use_hwaccel"] = False
    if gpu_device_id >= 0:
        hw_kwargs["gpu_device_id"] = gpu_device_id
    for ts, role_map in stream_roi_frames(
        video_path=video_path,
        roi_pixel_rects={RoiRole.MAIN: crop_rect},
        sample_fps=sample_fps,
        start_sec=margin,
        end_sec=duration_sec - margin if margin else None,
        ffmpeg_path=ffmpeg_path,
        cancel_event=cancel_event,
        hdr_lut=hdr_lut,
        **hw_kwargs,
    ):
        if cancel_event is not None and cancel_event.is_set():
            break
        img = role_map[RoiRole.MAIN]
        if need_resize:
            img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        frames.append((ts, img))
        if on_progress:
            pct = prog_start + (prog_end - prog_start) * min(1.0, len(frames) / float(est_total))
            on_progress(pct, "正在抽取视频画面…")
        if len(frames) >= max_frames:
            break

    return frames, interval_sec


def _is_counter(texts, times):
    """Look for a constant-rate overlay, allowing one display tick of rounding."""
    if len(texts) < 4 or not all(t.isdecimal() and len(t) <= 18 for t in texts):
        return False
    values = [int(t) for t in texts]
    delta = values[-1] - values[0]
    duration = times[-1] - times[0]
    if abs(delta) < len(values) - 1 or duration <= 0:
        return False
    return all(
        abs(value - values[0] - delta * (ts - times[0]) / duration) <= 1
        for ts, value in zip(times, values, strict=True)
    )


def _needs_full_search(result, frames):
    if not result.detected or result.rect is None:
        return True
    rect = result.rect
    if rect.y <= SEARCH_Y_START + .25 * rect.h or rect.y + rect.h >= .998:
        return True
    if result.matched_frames < min(PASS2_TRIGGER_MIN_HITS, max(3, len(frames) // 4)):
        return True
    # A second changing band with compatible geometry during absences of
    # the primary band warrants a full-height audit. A logo does not.
    alternatives = {}
    for rows in frames:
        if any(rect.y <= row.cy <= rect.y + rect.h for row in rows):
            continue
        for row in rows:
            if .55 * rect.h / max(1, result.band_count) < row.bh < 1.5 * rect.h:
                key = round(row.cy / (row.bh * .5))
                alternatives.setdefault(key, []).append(row)
    return any(len(rows) >= 4 and count_distinct_visual_clusters(rows, cap=4) >= 3
               for rows in alternatives.values())


def detect_main_subtitle_roi(
    video_path: Path,
    ffmpeg_path: Path,
    ocr_engine: OcrEngine,
    *,
    meta: VideoMeta | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> AutoDetectRoiResult:
    """Automatically sample frames across the video and locate the primary subtitle ROI."""
    if cancel_event is not None and cancel_event.is_set():
        return AutoDetectRoiResult(detected=False, reason="已取消")

    if on_progress:
        on_progress(0.02, "正在读取视频信息…")

    if meta is None:
        meta = probe_video(video_path, ffmpeg_path)
    hdr_lut = build_hdr_to_sdr_lut(meta.color_transfer) if meta.is_hdr else None

    crop_y = int(round(meta.height * SEARCH_Y_START))
    crop_h = max(16, meta.height - crop_y)
    crop_rect = (0, crop_y, meta.width, crop_h)
    scale = min(1.0, SEARCH_MAX_WIDTH / float(max(1, meta.width)))
    out_w = max(16, int(round(meta.width * scale)))
    out_h = max(16, int(round(crop_h * scale)))
    output_size = (out_w, out_h)

    ts1, ts2, interval_sec = plan_sample_timestamps(meta.duration_sec)
    margin = _sampling_margin(meta.duration_sec)
    sample_window = (margin, meta.duration_sec - margin)
    use_fast_keyframe = (
        meta.duration_sec > SHORT_VIDEO_STREAM_THRESHOLD_SEC
        and interval_sec >= 2.0
        and bool(ts1)
    )

    hw_kwargs = ocr_decode_options(
        getattr(ocr_engine, "requested_gpu", True),
        getattr(ocr_engine, "requested_gpu_device_id", -1),
    )

    seen_sigs: set[bytes] = set()
    if use_fast_keyframe:
        frames1, _ = _sample_fast_frames(
            video_path,
            ffmpeg_path,
            ts1,
            sample_window=sample_window,
            crop_rect=crop_rect,
            output_size=output_size,
            hdr_lut=hdr_lut,
            seen_sigs=seen_sigs,
            cancel_event=cancel_event,
            on_progress=on_progress,
            prog_start=0.05,
            prog_end=0.40,
            prog_msg=f"正在抽取视频画面（约每 {interval_sec:g} 秒一帧）",
        )
        if cancel_event is not None and cancel_event.is_set():
            return AutoDetectRoiResult(detected=False, reason="已取消")

        if len(frames1) < max(6, len(ts1) // 3):
            use_fast_keyframe = False
            frames1 = _sample_accurate_frames(
                video_path,
                ffmpeg_path,
                ts1,
                crop_rect=crop_rect,
                output_size=output_size,
                hdr_lut=hdr_lut,
                cancel_event=cancel_event,
                on_progress=on_progress,
                prog_start=0.40,
                prog_end=0.45,
                **hw_kwargs,
            )
    else:
        frames1, stream_interval = _sample_stream_frames(
            video_path,
            ffmpeg_path,
            meta.duration_sec,
            crop_rect=crop_rect,
            output_size=output_size,
            hdr_lut=hdr_lut,
            cancel_event=cancel_event,
            on_progress=on_progress,
            prog_start=0.05,
            prog_end=0.45,
            **hw_kwargs,
        )
        interval_sec = stream_interval

    if cancel_event is not None and cancel_event.is_set():
        return AutoDetectRoiResult(detected=False, reason="已取消")

    if not frames1:
        return AutoDetectRoiResult(
            detected=False,
            sample_interval_sec=interval_sec,
            sampled_frames=0,
            reason="未能从视频中抽取到有效帧",
        )

    boxes1 = _detect_frames_to_full_boxes(
        ocr_engine,
        frames1,
        crop_y=crop_y,
        crop_h=crop_h,
        full_height=meta.height,
        cancel_event=cancel_event,
        on_progress=on_progress,
        prog_start=0.45,
        prog_end=0.65,
        prog_msg="正在查找字幕区域…",
    )
    if cancel_event is not None and cancel_event.is_set():
        return AutoDetectRoiResult(detected=False, reason="已取消")

    all_frames = list(frames1)
    all_boxes = list(boxes1)

    def _verify_band(by_frame: dict[int, DetBox]) -> tuple[bool, list[str]]:
        crops: list[np.ndarray] = []
        times = []
        for fi in _verification_frames(by_frame, all_frames):
            times.append(all_frames[fi][0])
            img = all_frames[fi][1]
            b = by_frame[fi]
            ih, iw = img.shape[:2]
            if b.box is not None and b.box.ndim == 2 and b.box.shape[0] >= 4:
                px1 = int(math.floor(float(np.min(b.box[:, 0])))) - 2
                py1 = int(math.floor(float(np.min(b.box[:, 1])))) - 2
                px2 = int(math.ceil(float(np.max(b.box[:, 0])))) + 2
                py2 = int(math.ceil(float(np.max(b.box[:, 1])))) + 2
            else:
                px1 = int(math.floor(b.x1 * iw)) - 2
                py1 = int(math.floor((b.y1 * meta.height - crop_y) * (ih / float(crop_h)))) - 2
                px2 = int(math.ceil(b.x2 * iw)) + 2
                py2 = int(math.ceil((b.y2 * meta.height - crop_y) * (ih / float(crop_h)))) + 2
            x1 = max(0, min(iw - 1, px1))
            y1 = max(0, min(ih - 1, py1))
            x2 = max(x1 + 1, min(iw, px2))
            y2 = max(y1 + 1, min(ih, py2))
            crops.append(np.ascontiguousarray(img[y1:y2, x1:x2], dtype=np.uint8))

        if not crops:
            return False, []

        valid_texts: list[str] = []
        valid_times = []
        if hasattr(ocr_engine, "run_rec_probs_batch") and hasattr(ocr_engine, "character_list"):
            outs = ocr_engine.run_rec_probs_batch(crops)
            chars = ocr_engine.character_list
            for ts, o in zip(times, outs):
                txt, conf = decode_ctc_with_spaces(
                    o.probs[np.newaxis, ...], [o.valid_steps], chars
                )[0]
                if txt and conf >= 0.60:
                    valid_texts.append(txt)
                    valid_times.append(ts)
        else:
            for ts, crop in zip(times, crops):
                txt, conf = ocr_engine.recognize(crop, min_confidence=0.60)
                if txt and conf >= 0.60:
                    valid_texts.append(txt)
                    valid_times.append(ts)

        if _is_counter(valid_texts, valid_times):
            return False, valid_texts
        # A stray, unreadable box far from the readable sequence cannot
        # establish recurrence. Verify timing again on actual OCR evidence.
        if not _has_temporal_support(valid_times, meta.duration_sec):
            return False, valid_texts
        norm_set = {normalize_for_compare(t) or t.strip().lower() for t in valid_texts}
        if len(norm_set) < 2:
            return False, valid_texts
        return True, valid_texts

    if on_progress:
        on_progress(0.66, "正在验证主字幕位置…")

    result = estimate_main_roi_from_detections(
        all_boxes,
        [ts for ts, _ in all_frames],
        meta.duration_sec,
        verify_band_fn=_verify_band,
    )
    effective_interval = interval_sec

    if (
        use_fast_keyframe
        and ts2
        and (cancel_event is None or not cancel_event.is_set())
        and (not result.detected or result.matched_frames < PASS2_TRIGGER_MIN_HITS)
    ):
        frames2, _ = _sample_fast_frames(
            video_path,
            ffmpeg_path,
            ts2,
            sample_window=sample_window,
            crop_rect=crop_rect,
            output_size=output_size,
            hdr_lut=hdr_lut,
            seen_sigs=seen_sigs,
            cancel_event=cancel_event,
            on_progress=on_progress,
            prog_start=0.68,
            prog_end=0.84,
            prog_msg="字幕样本不足，正在增加采样…",
        )
        if cancel_event is not None and cancel_event.is_set():
            return AutoDetectRoiResult(detected=False, reason="已取消")

        if frames2:
            boxes2 = _detect_frames_to_full_boxes(
                ocr_engine,
                frames2,
                crop_y=crop_y,
                crop_h=crop_h,
                full_height=meta.height,
                cancel_event=cancel_event,
                on_progress=on_progress,
                prog_start=0.84,
                prog_end=0.95,
                prog_msg="正在重新验证主字幕位置…",
            )
            if cancel_event is not None and cancel_event.is_set():
                return AutoDetectRoiResult(detected=False, reason="已取消")

            combined = sorted(
                zip(all_frames + frames2, all_boxes + boxes2),
                key=lambda pair: pair[0][0],
            )
            all_frames = [pair[0] for pair in combined]
            all_boxes = [pair[1] for pair in combined]
            effective_interval = round(interval_sec * 0.5, 2)
            result = estimate_main_roi_from_detections(
                all_boxes,
                [ts for ts, _ in all_frames],
                meta.duration_sec,
                verify_band_fn=_verify_band,
            )

    if cancel_event is not None and cancel_event.is_set():
        return AutoDetectRoiResult(detected=False, reason="已取消")

    if _needs_full_search(result, all_boxes):
        # Do not mix coordinates of cropped and full-height detection images.
        # Manual ROIs never pass through this function.
        times, _, _ = plan_sample_timestamps(meta.duration_sec, target_samples=24)
        full = _sample_accurate_frames(
            video_path, ffmpeg_path, times, crop_rect=(0, 0, meta.width, meta.height),
            output_size=(out_w, max(16, round(meta.height * scale))), hdr_lut=hdr_lut,
            cancel_event=cancel_event, on_progress=on_progress, prog_start=.95, prog_end=.97,
            **hw_kwargs,
        )
        if cancel_event is not None and cancel_event.is_set():
            return AutoDetectRoiResult(detected=False, reason="已取消")
        if full:
            crop_y, crop_h = 0, meta.height
            sampled = len(all_frames)
            all_frames = full
            boxes = _detect_frames_to_full_boxes(
                ocr_engine, full, crop_y=0, crop_h=crop_h, full_height=meta.height,
                cancel_event=cancel_event, on_progress=on_progress, prog_start=.97, prog_end=.99,
            )
            audited = estimate_main_roi_from_detections(
                boxes, [ts for ts, _ in full], meta.duration_sec,
                verify_band_fn=_verify_band, search_y_start=0.,
            )
            if cancel_event is not None and cancel_event.is_set():
                return AutoDetectRoiResult(detected=False, reason="已取消")
            if audited.detected and audited.rect:
                if result.rect and result.detected and audited.align_mode == result.align_mode:
                    a, b = result.rect, audited.rect
                    # Merge only compatible heights. Incompatible bands could
                    # be a separate annotation role.
                    if .65 <= a.h / b.h <= 1.55:
                        x, y = min(a.x, b.x), min(a.y, b.y)
                        audited.rect = NormalizedRect(
                            x, y, max(a.x+a.w, b.x+b.w)-x, max(a.y+a.h, b.y+b.h)-y
                        ).clamped()
                if not result.detected or audited.matched_frames * sampled >= result.matched_frames * len(full):
                    result = audited
            result.sampled_frames = sampled + len(full)

    if on_progress:
        on_progress(1.0, "已定位主字幕区域" if result.detected else "未检测到稳定的主字幕区域")

    return AutoDetectRoiResult(
        detected=result.detected,
        rect=result.rect,
        sample_interval_sec=effective_interval,
        sampled_frames=max(result.sampled_frames, len(all_frames)),
        matched_frames=result.matched_frames,
        band_count=result.band_count,
        align_mode=result.align_mode,
        sample_texts=result.sample_texts,
        reason=result.reason,
    )
