"""Unit tests for consensus line boxes, temporal background suppression, and CTC fusion."""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from subtitle_ocr.core.temporal_fusion import (
    AlignedLineViews,
    ConsensusLineBox,
    _align_ctc_probs_to_anchor,
    _pad_and_clamp_box,
    compute_consensus_line_boxes,
    detect_ctc_narrow_punct_squeeze,
    detect_raw_view_text_conflict,
    fuse_aligned_ctc_probs,
    refine_line_boxes_with_frames,
    shift_rec_crop_half_stride,
    should_accept_phase_shifted_result,
    synthesize_aligned_line_views,
)


@dataclass(slots=True)
class _FakeDetBox:
    box: np.ndarray
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    bh: float
    bw: float


@dataclass(slots=True)
class _FakeRecProbOutput:
    probs: np.ndarray
    valid_steps: int
    resized_w: int
    bucket_w: int


def _make_det_box(px1: float, py1: float, px2: float, py2: float, rw: int, rh: int) -> _FakeDetBox:
    quad = np.array(
        [[px1, py1], [px2, py1], [px2, py2], [px1, py2]],
        dtype=np.float32,
    )
    nx1 = px1 / float(rw)
    ny1 = py1 / float(rh)
    nx2 = px2 / float(rw)
    ny2 = py2 / float(rh)
    return _FakeDetBox(
        box=quad,
        x1=nx1,
        y1=ny1,
        x2=nx2,
        y2=ny2,
        cx=0.5 * (nx1 + nx2),
        cy=0.5 * (ny1 + ny2),
        bh=ny2 - ny1,
        bw=nx2 - nx1,
    )


def test_compute_consensus_line_boxes_clustering_padding_clamping_and_order() -> None:
    rw, rh = 1000, 200
    # Band 1 (top, e.g. Chinese line) split into 2 tight sub-boxes (gap 0.03 <= 0.08)
    # Band 0 (bottom, e.g. dual speaker) split by wide gap (0.35 > 0.08)
    frames = [
        {
            0: [
                _make_det_box(50, 140, 250, 178, rw, rh),
                _make_det_box(600, 142, 900, 180, rw, rh),
            ],
            1: [
                _make_det_box(300, 30, 480, 70, rw, rh),
                _make_det_box(510, 32, 700, 72, rw, rh),  # gap = 0.03 <= 0.08 -> same cluster
            ],
        },
        {
            0: [
                _make_det_box(52, 142, 252, 180, rw, rh),
                _make_det_box(598, 140, 898, 178, rw, rh),
            ],
            1: [
                _make_det_box(302, 28, 702, 70, rw, rh),
            ],
        },
        {
            0: [
                _make_det_box(48, 138, 248, 176, rw, rh),
                _make_det_box(602, 144, 902, 182, rw, rh),
            ],
            1: [
                _make_det_box(298, 30, 698, 70, rw, rh),
            ],
        },
    ]

    consensus = compute_consensus_line_boxes(
        frames,
        roi_width=rw,
        roi_height=rh,
        band_polarities={0: "light", 1: "dark"},
    )
    assert len(consensus) == 3
    # Top line (band 1) comes first
    assert consensus[0] == ConsensusLineBox(
        band_idx=1, line_order=0, x1=296, y1=28, x2=704, y2=72, polarity="dark"
    )
    # Bottom dual-speaker row ordered left-to-right
    assert consensus[1] == ConsensusLineBox(
        band_idx=0, line_order=1, x1=46, y1=138, x2=254, y2=180, polarity="light"
    )
    assert consensus[2] == ConsensusLineBox(
        band_idx=0, line_order=2, x1=596, y1=140, x2=904, y2=182, polarity="light"
    )

    # Edge clamping + min 4px size near top-left and bottom-right boundaries
    tiny_frames = [
        {
            0: [
                _make_det_box(0, 0, 1, 1, 100, 50),
                _make_det_box(99, 49, 100, 50, 100, 50),
            ]
        }
    ]
    tiny_res = compute_consensus_line_boxes(tiny_frames, roi_width=100, roi_height=50)
    assert len(tiny_res) == 2
    for b in tiny_res:
        assert 0 <= b.x1 < b.x2 <= 100
        assert 0 <= b.y1 < b.y2 <= 50
        assert (b.x2 - b.x1) >= 4
        assert (b.y2 - b.y1) >= 4


def test_compute_consensus_line_boxes_drops_minority_occlusion_fragment() -> None:
    rw, rh = 1000, 120
    frames = [
        {0: [_make_det_box(200, 20, 800, 70, rw, rh)]},
        {0: [_make_det_box(200, 20, 800, 70, rw, rh)]},
        {0: [_make_det_box(200, 20, 800, 70, rw, rh)]},
        # Single frame split by mid-sentence occlusion (gap 0.15 > 0.08)
        {
            0: [
                _make_det_box(200, 20, 400, 70, rw, rh),
                _make_det_box(550, 20, 800, 70, rw, rh),
            ]
        },
    ]
    res = compute_consensus_line_boxes(frames, roi_width=rw, roi_height=rh)
    assert len(res) == 1
    assert res[0].x1 == 196 and res[0].x2 == 804


def test_compute_consensus_line_boxes_5000_frames_linear_perf() -> None:
    rw, rh = 1920, 200
    box = _make_det_box(400, 50, 1500, 100, rw, rh)
    frames = [{0: [box]} for _ in range(5000)]

    t0 = time.perf_counter()
    res = compute_consensus_line_boxes(frames, roi_width=rw, roi_height=rh)
    elapsed = time.perf_counter() - t0

    assert len(res) == 1
    assert res[0] == ConsensusLineBox(
        band_idx=0, line_order=0, x1=396, y1=48, x2=1504, y2=102, polarity="light"
    )
    assert elapsed < 1.0


def test_synthesize_aligned_line_views_k1_k2_moving_bg_and_static_bg() -> None:
    line_box = ConsensusLineBox(band_idx=0, line_order=0, x1=20, y1=10, x2=180, y2=58, polarity="light")

    # Build static bright subtitle stroke mask inside [10:58, 20:180]
    base_roi = np.zeros((70, 200, 3), dtype=np.uint8)
    cv2.putText(base_roi, "TEST 123", (30, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    text_mask = base_roi[10:58, 20:180, 0] > 180

    # K == 1 and K == 2
    v1 = synthesize_aligned_line_views([base_roi], line_box)
    assert len(v1.views) == 1 and v1.weights == [1.0] and v1.has_cleaned_view is False
    assert v1.views[0].shape == (48, 160, 3)

    v2 = synthesize_aligned_line_views([base_roi, base_roi], line_box)
    assert len(v2.views) == 2 and v2.weights == [0.5, 0.5] and v2.has_cleaned_view is False

    # K == 7 with moving panning striped background -> clean_crop removes moving bg everywhere
    moving_frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:70, 0:200]
    for k in range(7):
        pattern = (((xx + k * 17) // 14) % 2) == 0
        frame = np.where(pattern[..., None], np.uint8(210), np.uint8(40))
        frame = np.repeat(frame, 3, axis=2)
        # Re-stamp static white text with dark border so text pixels stay stationary
        cv2.putText(frame, "TEST 123", (30, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 4)
        cv2.putText(frame, "TEST 123", (30, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2)
        moving_frames.append(frame)

    aligned_moving: AlignedLineViews = synthesize_aligned_line_views(moving_frames, line_box)
    assert aligned_moving.has_cleaned_view is True
    assert len(aligned_moving.views) == 5
    assert abs(sum(aligned_moving.weights) - 1.0) < 1e-6
    assert np.allclose(aligned_moving.weights, [0.30, 0.25, 0.18, 0.15, 0.12])
    for view in aligned_moving.views:
        assert view.shape == (48, 160, 3)

    clean_crop = aligned_moving.views[0]
    # Static bright text stays bright (> 200), while distant moving background collapses toward (28,28,28)
    assert float(np.mean(clean_crop[text_mask])) > 200.0
    bg_strip = clean_crop[:4, :]  # far from text baseline
    assert float(np.max(np.abs(bg_strip.astype(np.float32) - 28.0))) < 5.0

    # Dark polarity moves background toward (228, 228, 228)
    dark_box = ConsensusLineBox(band_idx=0, line_order=0, x1=20, y1=10, x2=180, y2=58, polarity="dark")
    dark_frames: list[np.ndarray] = []
    for k in range(5):
        pattern = (((xx + k * 6) // 14) % 2) == 0
        frame = np.where(pattern[..., None], np.uint8(210), np.uint8(50))
        frame = np.repeat(frame, 3, axis=2)
        cv2.putText(frame, "DARK", (40, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
        dark_frames.append(frame)
    aligned_dark = synthesize_aligned_line_views(dark_frames, dark_box)
    assert aligned_dark.has_cleaned_view is True
    assert float(np.max(np.abs(aligned_dark.views[0][:4, :].astype(np.float32) - 228.0))) < 5.0

    # Static-camera protection: low spread (< 12) preserves original background & skips clean_crop
    static_frames: list[np.ndarray] = []
    for k in range(6):
        frame = np.full((70, 200, 3), 90 + (k % 2), dtype=np.uint8)
        cv2.putText(frame, "STATIC", (30, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2)
        static_frames.append(frame)
    aligned_static = synthesize_aligned_line_views(static_frames, line_box)
    assert aligned_static.has_cleaned_view is False
    assert len(aligned_static.views) == 4
    assert np.allclose(aligned_static.weights, [0.40, 0.25, 0.20, 0.15])
    # Background stays around original 90 (NOT replaced with 28)
    assert float(np.mean(aligned_static.views[0][:4, :40])) > 80.0

    # Uniform subsampling when len > max_frames
    many = [static_frames[0]] * 20
    sub_res = synthesize_aligned_line_views(many, line_box, max_frames=5)
    assert sub_res.has_cleaned_view is False
    assert len(sub_res.views) == 4


def _build_ctc_probs(
    char_to_idx: dict[str, int],
    vocab_size: int,
    seq_tokens: list[tuple[str, dict[str, float]]],
    pad_steps: int = 24,
) -> np.ndarray:
    """Build (T, V) probability matrix where each step specifies distribution overrides."""
    probs = np.zeros((pad_steps, vocab_size), dtype=np.float32)
    probs[:, 0] = 0.99
    for t, (primary, overrides) in enumerate(seq_tokens):
        row = np.zeros(vocab_size, dtype=np.float32)
        for ch, p in overrides.items():
            row[char_to_idx[ch]] = p
        if primary not in overrides:
            rem = max(0.0, 1.0 - float(row.sum()))
            row[char_to_idx[primary]] = rem
        probs[t] = row
    return probs


def test_fuse_aligned_ctc_probs_flips_misread_and_truncates_valid_steps() -> None:
    # Vocab: blank + "哪个是减減盐的酱油啊" + space
    chars = ["blank", "哪", "个", "是", "减", "減", "盐", "的", "酱", "油", "啊", " "]
    c2i = {c: i for i, c in enumerate(chars)}
    vocab_size = len(chars)

    # Construct 9-char cue "哪个是减盐的酱油啊" over 18 timesteps (alternating blank to avoid collapse)
    base_chars = list("哪个是减盐的酱油啊")
    seq_good: list[tuple[str, dict[str, float]]] = []
    seq_noisy: list[tuple[str, dict[str, float]]] = []
    for ch in base_chars:
        if ch == "减":
            seq_good.append(("减", {"减": 0.90, "減": 0.10}))
            # Noisy single frame flips 减 -> 減 at 0.73 vs 0.27
            seq_noisy.append(("減", {"減": 0.73, "减": 0.27}))
        else:
            seq_good.append((ch, {ch: 0.98}))
            seq_noisy.append((ch, {ch: 0.96}))
        seq_good.append(("blank", {"blank": 0.99}))
        seq_noisy.append(("blank", {"blank": 0.99}))

    # Make clean_crop slightly lean 减 (0.52) while 2 frames lean 減 and 2 lean 减 -> fusion wins 减!
    seq_mild_clean: list[tuple[str, dict[str, float]]] = []
    for ch in base_chars:
        if ch == "减":
            seq_mild_clean.append(("减", {"减": 0.75, "減": 0.25}))
        else:
            seq_mild_clean.append((ch, {ch: 0.98}))
        seq_mild_clean.append(("blank", {"blank": 0.99}))

    outputs = [
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_mild_clean, 24), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_good, 24), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_noisy, 24), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_noisy, 24), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_good, 24), 17, 120, 192),
    ]
    weights = [0.30, 0.25, 0.18, 0.15, 0.12]
    text, conf = fuse_aligned_ctc_probs(outputs, weights, chars, has_cleaned_view=True)
    assert text == "哪个是减盐的酱油啊"
    assert conf > 0.85

    # Exact 50/50 single-frame ambiguity (0.49 减 vs 0.51 減) flipped by aligned fusion + 3D probs
    seq_fifty_fifty: list[tuple[str, dict[str, float]]] = []
    for ch in base_chars:
        if ch == "减":
            seq_fifty_fifty.append(("減", {"減": 0.51, "减": 0.49}))
        else:
            seq_fifty_fifty.append((ch, {ch: 0.96}))
        seq_fifty_fifty.append(("blank", {"blank": 0.99}))

    ff_outputs = [
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_good, 20)[None, ...], 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_fifty_fifty, 20), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, seq_fifty_fifty, 20), 18, 120, 192),
    ]
    ff_text, ff_conf = fuse_aligned_ctc_probs(
        ff_outputs, [0.30, 0.35, 0.35], chars, has_cleaned_view=True
    )
    assert ff_text == "哪个是减盐的酱油啊"
    assert ff_conf > 0.85
    assert fuse_aligned_ctc_probs([], [], chars) == ("", 0.0)


def test_fuse_aligned_ctc_probs_clean_view_safety_guard_fallback() -> None:
    chars = ["blank", "哪", "个", "是", "减", "盐", "的", "酱", "油", "啊", " "]
    c2i = {c: i for i, c in enumerate(chars)}
    vocab_size = len(chars)

    # Clean view got over-erased and only preserves "哪个" (len 2 < 0.75 * 9)
    clean_seq = [("哪", {"哪": 0.95}), ("blank", {"blank": 0.99}), ("个", {"个": 0.95})] + [
        ("blank", {"blank": 0.99})
    ] * 15
    full_seq: list[tuple[str, dict[str, float]]] = []
    for ch in "哪个是减盐的酱油啊":
        full_seq.append((ch, {ch: 0.96}))
        full_seq.append(("blank", {"blank": 0.99}))

    outputs = [
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, clean_seq, 20), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, full_seq, 20), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, full_seq, 20), 18, 120, 192),
    ]
    text, conf = fuse_aligned_ctc_probs(
        outputs, [0.50, 0.30, 0.20], chars, has_cleaned_view=True
    )
    assert text == "哪个是减盐的酱油啊"
    assert conf >= 0.95

    # If non_clean_conf < 0.85, guard does NOT fall back
    low_seq: list[tuple[str, dict[str, float]]] = []
    for ch in "哪个是减盐的酱油啊":
        low_seq.append((ch, {ch: 0.70, "blank": 0.30}))
        low_seq.append(("blank", {"blank": 0.99}))
    low_outputs = [
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, clean_seq, 20), 18, 120, 192),
        _FakeRecProbOutput(_build_ctc_probs(c2i, vocab_size, low_seq, 20), 18, 120, 192),
    ]
    guarded_off_txt, _ = fuse_aligned_ctc_probs(
        low_outputs, [0.70, 0.30], chars, has_cleaned_view=True
    )
    assert len(guarded_off_txt) < 9


def _build_sparse_ctc_probs(
    char_to_idx: dict[str, int],
    vocab_size: int,
    placements: dict[int, str],
    pad_steps: int,
    peak_prob: float = 0.995,
) -> np.ndarray:
    probs = np.zeros((pad_steps, vocab_size), dtype=np.float32)
    probs[:, 0] = peak_prob
    for t, ch in placements.items():
        row = np.zeros(vocab_size, dtype=np.float32)
        row[char_to_idx[ch]] = peak_prob
        row[0] = max(0.0, 1.0 - peak_prob)
        probs[t] = row
    return probs


def test_ctc_timestep_jitter_alignment_and_anchor_selection() -> None:
    # (a) 2-view 50/50 split with +/-1 col jitter: "有何贵干", '贵' at col 13 vs 12
    chars_a = ["blank", "有", "何", "贵", "干", " "]
    c2i_a = {c: i for i, c in enumerate(chars_a)}
    p_a0 = _build_sparse_ctc_probs(c2i_a, len(chars_a), {5: "有", 9: "何", 13: "贵", 17: "干"}, 20)
    p_a1 = _build_sparse_ctc_probs(c2i_a, len(chars_a), {5: "有", 9: "何", 12: "贵", 17: "干"}, 20)
    txt_a, conf_a = fuse_aligned_ctc_probs(
        [_FakeRecProbOutput(p_a0, 20, 120, 192), _FakeRecProbOutput(p_a1, 20, 120, 192)],
        [0.5, 0.5],
        chars_a,
    )
    assert txt_a == "有何贵干"
    assert conf_a >= 0.99

    # (b) 5-view weighted fusion with +/-1 col jitter: "三天前", '三' at col 3 vs 4
    chars_b = ["blank", "三", "天", "前", " "]
    c2i_b = {c: i for i, c in enumerate(chars_b)}
    views_b = [
        _FakeRecProbOutput(
            _build_sparse_ctc_probs(c2i_b, len(chars_b), {3: "三", 7: "天", 11: "前"}, 16),
            16,
            100,
            192,
        ),
        _FakeRecProbOutput(
            _build_sparse_ctc_probs(c2i_b, len(chars_b), {4: "三", 7: "天", 11: "前"}, 16),
            16,
            100,
            192,
        ),
        _FakeRecProbOutput(
            _build_sparse_ctc_probs(c2i_b, len(chars_b), {3: "三", 8: "天", 10: "前"}, 16),
            16,
            100,
            192,
        ),
        _FakeRecProbOutput(
            _build_sparse_ctc_probs(c2i_b, len(chars_b), {4: "三", 6: "天", 12: "前"}, 16),
            16,
            100,
            192,
        ),
        _FakeRecProbOutput(
            _build_sparse_ctc_probs(c2i_b, len(chars_b), {4: "三", 8: "天", 11: "前"}, 16),
            16,
            100,
            192,
        ),
    ]
    txt_b, conf_b = fuse_aligned_ctc_probs(
        views_b, [0.30, 0.25, 0.18, 0.15, 0.12], chars_b, has_cleaned_view=True
    )
    assert txt_b == "三天前"
    assert conf_b >= 0.99

    # (c) English double-letter word ("Hello", blank between 'l' and 'l') with +/-1 col jitter
    chars_c = ["blank", "H", "e", "l", "o", " "]
    c2i_c = {c: i for i, c in enumerate(chars_c)}
    p_c0 = _build_sparse_ctc_probs(
        c2i_c, len(chars_c), {2: "H", 4: "e", 6: "l", 8: "l", 10: "o"}, 14
    )
    p_c1 = _build_sparse_ctc_probs(
        c2i_c, len(chars_c), {3: "H", 5: "e", 7: "l", 9: "l", 11: "o"}, 14
    )
    p_c2 = _build_sparse_ctc_probs(
        c2i_c, len(chars_c), {1: "H", 4: "e", 5: "l", 9: "l", 10: "o"}, 14
    )
    txt_c, conf_c = fuse_aligned_ctc_probs(
        [
            _FakeRecProbOutput(p_c0, 14, 120, 192),
            _FakeRecProbOutput(p_c1, 14, 120, 192),
            _FakeRecProbOutput(p_c2, 14, 120, 192),
        ],
        [0.40, 0.35, 0.25],
        chars_c,
    )
    assert txt_c == "Hello"
    assert conf_c >= 0.99

    # (d) Noisy view with spurious extra peaks (even with highest weight) cannot become anchor
    noisy_high_w = _build_sparse_ctc_probs(
        c2i_b,
        len(chars_b),
        {2: "三", 4: "天", 6: "天", 8: "前", 10: "前", 12: "三"},
        16,
        peak_prob=0.60,
    )
    clean_anchor = _build_sparse_ctc_probs(c2i_b, len(chars_b), {3: "三", 7: "天", 11: "前"}, 16)
    clean_jitter = _build_sparse_ctc_probs(c2i_b, len(chars_b), {2: "三", 8: "天", 10: "前"}, 16)
    aligned_d = _align_ctc_probs_to_anchor(
        [noisy_high_w, clean_anchor, clean_jitter],
        16,
        [0.34, 0.33, 0.33],
    )
    # Clean median view (idx=1, peaks at [3, 7, 11]) was chosen as anchor, so view 2 aligns to [3, 7, 11]
    jitter_peaks = [t for t in range(16) if int(aligned_d[2][t].argmax()) != 0]
    assert jitter_peaks == [3, 7, 11]
    txt_d, _ = fuse_aligned_ctc_probs(
        [
            _FakeRecProbOutput(noisy_high_w, 16, 100, 192),
            _FakeRecProbOutput(clean_anchor, 16, 100, 192),
            _FakeRecProbOutput(clean_jitter, 16, 100, 192),
        ],
        [0.34, 0.33, 0.33],
        chars_b,
    )
    assert txt_d == "三天前"


def test_stratified_raw_view_selection_and_conflict_detection() -> None:
    line_box = ConsensusLineBox(band_idx=0, line_order=0, x1=0, y1=0, x2=120, y2=40)
    # 11 static frames -> stratified indices cover [0, best_mid in 1..9, 10]
    frames_11: list[np.ndarray] = []
    for k in range(11):
        img = np.full((40, 120, 3), 24, dtype=np.uint8)
        cv2.putText(img, "CUE", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
        frames_11.append(img)

    strat = synthesize_aligned_line_views(frames_11, line_box, max_frames=11)
    assert strat.has_cleaned_view is False
    assert strat.raw_view_offset == 1
    assert len(strat.raw_view_frame_indices) == 3
    covered = set(strat.raw_view_frame_indices)
    assert 0 in covered
    assert 10 in covered
    assert any(1 <= i <= 9 for i in covered)

    # Conflict detector tests
    chars = ["blank", "我", "七", "十", "一", "五", "减", "減", " "]
    c2i = {c: i for i, c in enumerate(chars)}
    p_71 = _FakeRecProbOutput(
        _build_sparse_ctc_probs(c2i, len(chars), {2: "我", 5: "七", 8: "十", 11: "一"}, 14, peak_prob=0.99),
        14, 100, 192,
    )
    p_75 = _FakeRecProbOutput(
        _build_sparse_ctc_probs(c2i, len(chars), {2: "我", 5: "七", 8: "十", 11: "五"}, 14, peak_prob=0.99),
        14, 100, 192,
    )
    p_var = _FakeRecProbOutput(
        _build_sparse_ctc_probs(c2i, len(chars), {2: "我", 5: "七", 8: "十", 11: "减"}, 14, peak_prob=0.99),
        14, 100, 192,
    )
    p_var_trad = _FakeRecProbOutput(
        _build_sparse_ctc_probs(c2i, len(chars), {2: "我", 5: "七", 8: "十", 11: "減"}, 14, peak_prob=0.99),
        14, 100, 192,
    )
    p_low = _FakeRecProbOutput(
        _build_sparse_ctc_probs(c2i, len(chars), {2: "我", 5: "七", 8: "十", 11: "五"}, 14, peak_prob=0.70),
        14, 100, 192,
    )

    # 1) Early vs late genuine switch -> True (even when unordered by quality weight)
    assert detect_raw_view_text_conflict([p_75, p_75, p_75, p_71, p_71], 2, (9, 0, 5), chars) is True
    # 2) Identical raw views -> False
    assert detect_raw_view_text_conflict([p_75, p_75, p_71, p_71, p_71], 2, (9, 0, 5), chars) is False
    # 3) Transient middle glitch (A, B, A chronologically) -> False
    assert detect_raw_view_text_conflict([p_71, p_71, p_71, p_75, p_71], 2, (0, 5, 10), chars) is False
    # 4) Low confidence (< 0.90) differing view ignored -> False
    assert detect_raw_view_text_conflict([p_71, p_71, p_71, p_low, p_71], 2, (0, 10, 5), chars) is False
    # 5) CJK variant difference (减 vs 減) folds equal -> False
    assert detect_raw_view_text_conflict([p_var, p_var, p_var, p_var_trad], 2, (0, 10), chars) is False


def test_compute_consensus_line_boxes_dedups_cross_band_and_same_band_overlaps() -> None:
    rw, rh = 1705, 120

    # 1) Cross-band asymmetric 5:3 split on the English row + top Chinese line -> 2 boxes total
    asym_frames: list[dict[int, list[_FakeDetBox]]] = []
    for fi in range(8):
        en_box = (
            _make_det_box(550, 65, 1167, 120, rw, rh)
            if fi < 5
            else _make_det_box(554, 69, 1169, 120, rw, rh)
        )
        en_band = 1 if fi < 5 else 2
        asym_frames.append(
            {
                0: [_make_det_box(686, 0, 1038, 72, rw, rh)],
                en_band: [en_box],
            }
        )
    asym_boxes = compute_consensus_line_boxes(
        asym_frames, roi_width=rw, roi_height=rh, band_polarities={0: "light", 1: "light", 2: "light"}
    )
    assert len(asym_boxes) == 2
    assert asym_boxes[0].band_idx == 0 and asym_boxes[0].y2 <= 74
    assert asym_boxes[1].band_idx == 1 and asym_boxes[1].y1 >= 63

    # 2) Tied 1:1 cross-band split -> still merged to 1 bottom box
    tied_frames = [
        {0: [_make_det_box(700, 0, 983, 73, rw, rh)], 1: [_make_det_box(722, 66, 992, 120, rw, rh)]},
        {0: [_make_det_box(700, 0, 983, 73, rw, rh)], 2: [_make_det_box(727, 68, 992, 120, rw, rh)]},
    ]
    tied_boxes = compute_consensus_line_boxes(tied_frames, roi_width=rw, roi_height=rh)
    assert len(tied_boxes) == 2
    assert tied_boxes[1].y1 >= 64

    # 3) Same-band overlapping fragment when len(big) < 2 * len(small) (3 full vs 2 half) -> 1 full box
    same_band_frames = [
        {0: [_make_det_box(200, 20, 800, 70, rw, rh)]},
        {0: [_make_det_box(200, 20, 800, 70, rw, rh)]},
        {0: [_make_det_box(200, 20, 800, 70, rw, rh)]},
        {0: [_make_det_box(200, 20, 450, 70, rw, rh)]},
        {0: [_make_det_box(200, 20, 450, 70, rw, rh)]},
    ]
    same_band_res = compute_consensus_line_boxes(same_band_frames, roi_width=rw, roi_height=rh)
    assert len(same_band_res) == 1
    assert same_band_res[0].x1 == 196 and same_band_res[0].x2 == 804

    # 4) Tightly stacked bilingual lines (v_ov < 0.5 * min_h) and disjoint same-row dual-speaker stay separate
    stacked_dual = [
        {
            0: [_make_det_box(686, 0, 1038, 76, rw, rh)],
            1: [
                _make_det_box(50, 65, 250, 115, rw, rh),
                _make_det_box(600, 65, 900, 115, rw, rh),
            ],
        }
    ]
    stacked_res = compute_consensus_line_boxes(stacked_dual, roi_width=rw, roi_height=rh)
    assert len(stacked_res) == 3
    assert stacked_res[0].band_idx == 0
    assert stacked_res[1].x2 < 300 and stacked_res[2].x1 > 550


def test_synthesize_views_single_sort_parity_odd_and_even_and_lazy_align() -> None:
    rng = np.random.default_rng(123)
    line_box = ConsensusLineBox(band_idx=0, line_order=0, x1=4, y1=4, x2=124, y2=44, polarity="light")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for k in (3, 4, 5, 6, 7, 8):
        frames = [rng.integers(0, 256, size=(52, 132, 3), dtype=np.uint8) for _ in range(k)]
        # Add static white strokes so quality & spread behave realistically
        for f in frames:
            cv2.putText(f, "ABC", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 250, 250), 2)

        alv = synthesize_aligned_line_views(frames, line_box, max_frames=k)
        assert alv.has_cleaned_view is True

        crops = [f[4:44, 4:124] for f in frames]
        stack = np.stack(crops, axis=0)
        ref_med = np.median(stack, axis=0).astype(np.uint8)
        ref_p80 = np.percentile(stack, 80, axis=0)
        ref_p20 = np.percentile(stack, 20, axis=0)
        ref_spread = np.max(ref_p80 - ref_p20, axis=-1).astype(np.float32)
        ref_alpha = np.clip((36.0 - ref_spread) / 22.0, 0.0, 1.0).astype(np.float32)
        ref_alpha = cv2.dilate(ref_alpha, kernel)
        ref_alpha = cv2.GaussianBlur(ref_alpha, (3, 3), 0)[..., None]
        ref_clean = np.clip(
            np.rint(ref_alpha * ref_med.astype(np.float32) + (1.0 - ref_alpha) * 28.0),
            0,
            255,
        ).astype(np.uint8)

        assert np.array_equal(alv.views[1], ref_med)
        assert int(np.max(np.abs(alv.views[0].astype(np.int16) - ref_clean.astype(np.int16)))) <= 1

    # Lazy no-move path in _align_ctc_probs_to_anchor preserves exact values without mutating inputs
    chars = ["blank", "A", "B", " "]
    c2i = {c: i for i, c in enumerate(chars)}
    p0 = _build_sparse_ctc_probs(c2i, len(chars), {2: "A", 6: "B"}, 10)
    p1 = _build_sparse_ctc_probs(c2i, len(chars), {2: "A", 6: "B"}, 10)
    p1_orig = p1.copy()
    aligned_nomove = _align_ctc_probs_to_anchor([p0, p1], 10, [0.5, 0.5])
    assert np.array_equal(aligned_nomove[0], p0)
    assert np.array_equal(aligned_nomove[1], p1_orig)
    assert np.array_equal(p1, p1_orig)

    # Moved-peaks path aligns shifted peak without mutating input array
    p2 = _build_sparse_ctc_probs(c2i, len(chars), {3: "A", 6: "B"}, 10)
    p2_orig = p2.copy()
    aligned_moved = _align_ctc_probs_to_anchor([p0, p2], 10, [0.5, 0.5])
    assert int(aligned_moved[1][2].argmax()) == c2i["A"]
    assert int(aligned_moved[1][3].argmax()) == 0
    assert np.array_equal(p2, p2_orig)


def test_ctc_alignment_preserves_repeated_runs_and_blocks_cross_token_swap() -> None:
    # 1) Exact reproduction of "Are you hurt?": multi-step 'u' run must NOT split on adjacent space
    chars = ["blank", "A", "r", "e", "y", "o", "u", "h", "t", "?", " "]
    c2i = {c: i for i, c in enumerate(chars)}
    p0 = _build_sparse_ctc_probs(
        c2i,
        len(chars),
        {2: "A", 5: "r", 7: "e", 9: " ", 11: "y", 13: "o", 15: "u", 17: " ", 18: " ", 20: "h", 22: "u", 24: "r", 26: "t", 28: "?"},
        30,
    )
    p0[17, c2i[" "]] = 0.52
    p0[17, 0] = 0.48
    p1 = _build_sparse_ctc_probs(
        c2i,
        len(chars),
        {2: "A", 5: "r", 7: "e", 9: " ", 11: "y", 13: "o", 15: "u", 16: "u", 18: " ", 20: "h", 22: "u", 24: "r", 26: "t", 28: "?"},
        30,
    )
    p1[15, c2i["u"]] = 0.965
    p1[15, 0] = 0.035
    p1[17, 0] = 0.508
    p1[17, c2i[" "]] = 0.492

    aligned = _align_ctc_probs_to_anchor([p0, p1], 30, [0.5, 0.5], space_idx=c2i[" "])
    # 'u' run in view 1 stays contiguous at (15, 16) without inserting a blank
    assert int(aligned[1][15].argmax()) == c2i["u"]
    assert int(aligned[1][16].argmax()) == c2i["u"]
    txt, conf = fuse_aligned_ctc_probs(
        [_FakeRecProbOutput(p0, 30, 239, 320), _FakeRecProbOutput(p1, 30, 239, 320)],
        [0.5, 0.5],
        chars,
    )
    assert txt == "Are you hurt?"
    assert conf >= 0.95

    # 2) Uniform left-shifted double-letter "Hello" aligns all runs cleanly without merging 'll'
    chars_h = ["blank", "H", "e", "l", "o", " "]
    c2i_h = {c: i for i, c in enumerate(chars_h)}
    ph0 = _build_sparse_ctc_probs(c2i_h, len(chars_h), {1: "H", 3: "e", 5: "l", 7: "l", 9: "o"}, 14)
    ph1 = _build_sparse_ctc_probs(c2i_h, len(chars_h), {2: "H", 4: "e", 6: "l", 8: "l", 10: "o"}, 14)
    txt_h, conf_h = fuse_aligned_ctc_probs(
        [_FakeRecProbOutput(ph0, 14, 120, 192), _FakeRecProbOutput(ph1, 14, 120, 192)],
        [0.5, 0.5],
        chars_h,
    )
    assert txt_h == "Hello"
    assert conf_h >= 0.99

    # 3) Confusable variant char ('减' vs '減') shifted by +/-1 with >= 0.02 cross-prob still aligns
    chars_v = ["blank", "减", "減", "盐", " "]
    c2i_v = {c: i for i, c in enumerate(chars_v)}
    pv0 = _build_sparse_ctc_probs(c2i_v, len(chars_v), {3: "减", 7: "盐"}, 12)
    pv1 = _build_sparse_ctc_probs(c2i_v, len(chars_v), {4: "減", 7: "盐"}, 12)
    pv1[4, c2i_v["減"]] = 0.75
    pv1[4, c2i_v["减"]] = 0.25
    pv1[4, 0] = 0.0
    txt_v, _ = fuse_aligned_ctc_probs(
        [_FakeRecProbOutput(pv0, 12, 100, 192), _FakeRecProbOutput(pv1, 12, 100, 192)],
        [0.5, 0.5],
        chars_v,
    )
    assert txt_v == "减盐"

    # 4) Unrelated tokens with zero cross-prob ('a' vs 'z') separated by blank must NOT swap
    chars_u = ["blank", "a", "z", " "]
    c2i_u = {c: i for i, c in enumerate(chars_u)}
    pu0 = _build_sparse_ctc_probs(c2i_u, len(chars_u), {2: "a"}, 8)
    pu1 = _build_sparse_ctc_probs(c2i_u, len(chars_u), {3: "z"}, 8)
    al_u = _align_ctc_probs_to_anchor([pu0, pu1], 8, [0.5, 0.5], space_idx=c2i_u[" "])
    assert int(al_u[1][3].argmax()) == c2i_u["z"]
    assert int(al_u[1][2].argmax()) == 0


def test_pad_and_clamp_box_minimal_padding_and_clamping() -> None:
    # Minimal 4px x-pad / 2px y-pad holds consistently across 1080p and 4K heights
    x1_sd, y1_sd, x2_sd, y2_sd = _pad_and_clamp_box(100.0, 20.0, 400.0, 64.0, 1000, 120)
    assert (x1_sd, y1_sd, x2_sd, y2_sd) == (96, 18, 404, 66)

    x1_4k, y1_4k, x2_4k, y2_4k = _pad_and_clamp_box(1500.0, 160.0, 2200.0, 260.0, 3840, 280)
    assert (x1_4k, y1_4k, x2_4k, y2_4k) == (1496, 158, 2204, 262)

    # Clamps cleanly to ROI bounds
    x1_cl, y1_cl, x2_cl, y2_cl = _pad_and_clamp_box(1.2, 0.5, 999.1, 119.2, 1000, 120)
    assert (x1_cl, y1_cl, x2_cl, y2_cl) == (0, 0, 1000, 120)


def test_refine_line_boxes_with_frames_recovers_clipped_edges_and_guards_neighbors() -> None:
    # 1) 4K-like light-on-dark with moving distracting bright block + clipped leading "I"
    roi_h, roi_w = 140, 900
    frames_light: list[np.ndarray] = []
    for k in range(5):
        img = np.full((roi_h, roi_w, 3), 24, dtype=np.uint8)
        # Moving bright distractor left of text (must be ignored by temporal stability)
        dx = 160 + k * 25
        cv2.rectangle(img, (dx, 25), (dx + 30, 115), (240, 240, 240), -1)
        # Smooth bright cyan column right next to left edge (no sharp text strokes inside)
        cv2.rectangle(img, (295, 0), (345, roi_h), (210, 210, 140), -1)
        # Crisp static white outlined subtitle "I can"
        cv2.putText(img, "I can", (355, 105), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 10)
        cv2.putText(img, "I can", (355, 105), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (240, 240, 240), 5)
        frames_light.append(img)

    # Simulate DBNet clipping the leading 'I' (x1 starts around 'c' at x=415)
    clipped_box = ConsensusLineBox(
        band_idx=0, line_order=0, x1=415, y1=20, x2=620, y2=120, polarity="light"
    )
    refined = refine_line_boxes_with_frames(frames_light, [clipped_box], max_frames=5)
    assert len(refined) == 1
    assert refined[0].x1 <= 360  # Expanded left to include the 'I'
    assert refined[0].x1 >= 335  # Did NOT expand into the smooth cyan pillar or moving distractor
    assert refined[0].x2 == 620  # Right edge untouched (no over-expansion)

    # Already-complete box does not over-expand into distant noise
    complete_box = ConsensusLineBox(
        band_idx=0, line_order=0, x1=350, y1=20, x2=620, y2=120, polarity="light"
    )
    refined_complete = refine_line_boxes_with_frames(frames_light, [complete_box], max_frames=5)
    assert refined_complete[0].x1 == 350
    assert refined_complete[0].x2 == 620

    # 2) Dark-on-light (polarity="dark") clipped trailing punctuation recovers rightward
    dark_img = np.full((120, 600, 3), 235, dtype=np.uint8)
    cv2.putText(dark_img, "Go!", (150, 88), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 5)
    clipped_dark = ConsensusLineBox(
        band_idx=0, line_order=0, x1=145, y1=20, x2=232, y2=102, polarity="dark"
    )
    refined_dark = refine_line_boxes_with_frames([dark_img], [clipped_dark], max_frames=3)
    assert refined_dark[0].x2 >= 246

    # 3) Same-row dual-speaker sibling guard rail prevents crossing midpoint
    dual_img = np.full((100, 700, 3), 20, dtype=np.uint8)
    cv2.putText(dual_img, "AB", (80, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (240, 240, 240), 4)
    cv2.putText(dual_img, "CD", (220, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (240, 240, 240), 4)
    left_speaker = ConsensusLineBox(band_idx=0, line_order=0, x1=75, y1=18, x2=135, y2=84, polarity="light")
    right_speaker = ConsensusLineBox(band_idx=0, line_order=1, x1=215, y1=18, x2=295, y2=84, polarity="light")
    refined_dual = refine_line_boxes_with_frames([dual_img], [left_speaker, right_speaker])
    midpoint = (135 + 215) // 2
    assert refined_dual[0].x2 <= midpoint
    assert refined_dual[1].x1 >= midpoint

    # 4) Stacked abutting vertical pair snaps seam to clean inter-line gradient valley
    stacked_img = np.full((220, 400, 3), 18, dtype=np.uint8)
    cv2.putText(stacked_img, "TOP", (120, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (245, 245, 245), 4)
    cv2.putText(stacked_img, "Go.", (130, 148), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (245, 245, 245), 4)
    # Initial naive split cuts right across top of 'G' (y=120 instead of clean gap 96..110)
    upper_b = ConsensusLineBox(band_idx=0, line_order=0, x1=110, y1=42, x2=280, y2=120, polarity="light")
    lower_b = ConsensusLineBox(band_idx=1, line_order=1, x1=110, y1=120, x2=280, y2=165, polarity="light")
    refined_stacked = refine_line_boxes_with_frames([stacked_img], [upper_b, lower_b])
    assert 96 <= refined_stacked[0].y2 <= 108
    assert 95 <= refined_stacked[1].y1 <= 108

    # 5) Clean stacked DBNet boxes already resting inside flat gap must stay untouched
    clean_upper = ConsensusLineBox(band_idx=0, line_order=0, x1=110, y1=42, x2=280, y2=106, polarity="light")
    clean_lower = ConsensusLineBox(band_idx=1, line_order=1, x1=110, y1=100, x2=280, y2=165, polarity="light")
    refined_clean = refine_line_boxes_with_frames([stacked_img], [clean_upper, clean_lower])
    assert refined_clean[0].y2 == 106
    assert refined_clean[1].y1 == 100

    # 6) Asymmetric bleed (only upper.y2 cuts into lower glyph) fixes ONLY upper.y2
    asym_upper = ConsensusLineBox(band_idx=0, line_order=0, x1=110, y1=42, x2=280, y2=120, polarity="light")
    asym_lower = ConsensusLineBox(band_idx=1, line_order=1, x1=110, y1=107, x2=280, y2=165, polarity="light")
    refined_asym = refine_line_boxes_with_frames([stacked_img], [asym_upper, asym_lower])
    assert 96 <= refined_asym[0].y2 <= 108
    assert refined_asym[1].y1 == 107


def test_detect_narrow_punct_squeeze_and_phase_shift_acceptance() -> None:
    chars = ["blank", "a", "n", "d", "I", "l", "g", "o", "h", "m", "e", ".", "'", "一", "-"]
    c2i = {c: i for i, c in enumerate(chars)}
    T, V = 14, len(chars)

    def _base_mat(tokens: list[int | tuple[int, float, int, float]]) -> np.ndarray:
        p = np.zeros((T, V), dtype=np.float32)
        for t in range(T):
            spec = tokens[t] if t < len(tokens) else 0
            if isinstance(spec, int):
                p[t, spec] = 0.99
                if V > 1:
                    p[t, 1 if spec == 0 else 0] = 0.01
            else:
                k1, p1, k2, p2 = spec
                p[t, k1] = p1
                p[t, k2] = p2
                p[t, 0] = max(0.0, 1.0 - p1 - p2)
        return p

    # 1) Squeezed "'" across 'I'(0.865)/"'"(0.104) + 'l'(0.888)/"'"(0.108) triggers squeeze
    squeezed = _base_mat(
        [
            c2i["I"],
            (c2i["I"], 0.865, c2i["'"], 0.104),
            (c2i["l"], 0.888, c2i["'"], 0.108),
            0,
            c2i["l"],
        ]
    )
    assert detect_ctc_narrow_punct_squeeze(squeezed, chars) == {"'"}

    # 2) Already-emitted "'" at adjacent step suppresses redundant retry
    already_decoded = _base_mat(
        [
            c2i["I"],
            c2i["'"],
            (c2i["l"], 0.88, c2i["'"], 0.11),
            0,
            c2i["l"],
        ]
    )
    assert detect_ctc_narrow_punct_squeeze(already_decoded, chars) == set()

    # 3) CJK token holding secondary '-' must NOT trigger narrow punctuation retry
    cjk_mat = _base_mat([(c2i["一"], 0.84, c2i["-"], 0.15)])
    assert detect_ctc_narrow_punct_squeeze(cjk_mat, chars) == set()

    # 4) Half-stride left padding adds 4px replicate border at REC_IMG_HEIGHT=48
    crop_dark = np.full((48, 120, 3), 235, dtype=np.uint8)
    crop_dark[:, 10:] = 20
    shifted = shift_rec_crop_half_stride(crop_dark)
    assert shifted.shape == (48, 124, 3)
    assert np.all(shifted[:, :4] == 235)

    # 5) Acceptance guard checks exact inserted-punct diff and >=0.85 peak prob
    shift_ok_mat = _base_mat([c2i["I"], c2i["'"], c2i["l"], 0, c2i["l"]])
    assert should_accept_phase_shifted_result(
        "Ill", 0.92, "I'll", 0.96, shift_ok_mat, chars, {"'"}
    )
    # Rejects if shifted prob on inserted "'" is weak
    shift_weak_mat = _base_mat(
        [c2i["I"], (c2i["'"], 0.72, 0, 0.28), c2i["l"], 0, c2i["l"]]
    )
    assert not should_accept_phase_shifted_result(
        "Ill", 0.92, "I'll", 0.90, shift_weak_mat, chars, {"'"}
    )
    # Rejects if any existing letter changed (e.g. 'm' -> 'n')
    assert not should_accept_phase_shifted_result(
        "I'll home", 0.92, "I'll horne", 0.96, shift_ok_mat, chars, {"'"}
    )
    # Rejects if non-suspected punctuation was inserted
    dot_mat = _base_mat([c2i["I"], c2i["."], c2i["l"], 0, c2i["l"]])
    assert not should_accept_phase_shifted_result(
        "Ill", 0.92, "I.ll", 0.96, dot_mat, chars, {"'"}
    )


def test_refine_line_boxes_blocks_clutter_runaway_and_uses_overlap_seam() -> None:
    # 1) Continuous high-gradient foreground-colored clutter on both sides must NOT trigger expansion
    clutter_img = np.full((140, 1100, 3), 26, dtype=np.uint8)
    for x in range(40, 1060, 14):
        cv2.line(clutter_img, (x, 4), (x + 12, 134), (0, 0, 0), 7)
        cv2.line(clutter_img, (x, 4), (x + 12, 134), (235, 235, 235), 3)
    # Clear small stage in middle for outlined "GO" so core metrics match bright outlined text
    cv2.rectangle(clutter_img, (466, 16), (634, 120), (26, 26, 26), -1)
    cv2.putText(clutter_img, "GO", (485, 98), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 10)
    cv2.putText(clutter_img, "GO", (485, 98), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (240, 240, 240), 5)

    tight_box = ConsensusLineBox(
        band_idx=0, line_order=0, x1=468, y1=20, x2=632, y2=116, polarity="light"
    )
    res_clutter = refine_line_boxes_with_frames([clutter_img], [tight_box], max_frames=3)
    assert len(res_clutter) == 1
    assert res_clutter[0].x1 == 468
    assert res_clutter[0].x2 == 632

    # 2) Bounded clipped wider glyph ("M") recovers cleanly when exterior is quiet
    clipped_img = np.full((120, 700, 3), 22, dtype=np.uint8)
    cv2.putText(clipped_img, "M can", (210, 88), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 9)
    cv2.putText(clipped_img, "M can", (210, 88), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (240, 240, 240), 4)
    clipped_wide = ConsensusLineBox(
        band_idx=0, line_order=0, x1=295, y1=18, x2=480, y2=98, polarity="light"
    )
    res_clipped = refine_line_boxes_with_frames([clipped_img], [clipped_wide], max_frames=3)
    assert res_clipped[0].x1 <= 215
    assert res_clipped[0].x1 >= 185

    # 3) Stacked seam refinement evaluates row gradient energy over horizontal overlap only
    overlap_img = np.full((240, 900, 3), 18, dtype=np.uint8)
    cv2.putText(overlap_img, "HI", (405, 94), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (245, 245, 245), 4)
    cv2.putText(overlap_img, "WORLD", (335, 168), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (245, 245, 245), 4)
    # Paint dense stripes in non-overlapping wings of the lower wide box across the gap (y=96..136)
    # and a deceptive flat band at y=138..154 inside the wings; overlap [360..540] stays clean.
    for wx1, wx2 in ((120, 325), (575, 780)):
        for yy in range(96, 136, 4):
            cv2.line(overlap_img, (wx1, yy), (wx2, yy), (235, 235, 235), 2)

    upper_narrow = ConsensusLineBox(
        band_idx=0, line_order=0, x1=360, y1=42, x2=540, y2=134, polarity="light"
    )
    lower_wide = ConsensusLineBox(
        band_idx=1, line_order=1, x1=120, y1=130, x2=780, y2=185, polarity="light"
    )
    res_overlap = refine_line_boxes_with_frames([overlap_img], [upper_narrow, lower_wide], max_frames=3)
    assert 100 <= res_overlap[0].y2 <= 124
    assert 96 <= res_overlap[1].y1 <= 122

    # 4) Extended 2-glyph bounded recovery (~1.36*h) works when vertically clean & dense,
    #    while border-bleeding diagonal clutter of similar width is rejected.
    two_char_img = np.full((120, 800, 3), 22, dtype=np.uint8)
    cv2.putText(two_char_img, "GoWMW", (220, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8)
    cv2.putText(two_char_img, "GoWMW", (220, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (240, 240, 240), 4)
    # Tight core covers "Go", leaving trailing "WMW" (~109px on h=80 -> ~1.36*h > 1.15*h=92) in clean quiet margin
    clipped_two = ConsensusLineBox(
        band_idx=0, line_order=0, x1=212, y1=18, x2=286, y2=98, polarity="light"
    )
    res_two = refine_line_boxes_with_frames([two_char_img], [clipped_two], max_frames=3)
    assert res_two[0].x2 >= 395

    bleed_img = np.full((120, 800, 3), 22, dtype=np.uint8)
    cv2.putText(bleed_img, "Go", (220, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8)
    cv2.putText(bleed_img, "Go", (220, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (240, 240, 240), 4)
    # Paint diagonal bars across x=294..398 (~112px > 1.15*h=92) bleeding through top/bottom 10% bands
    for x in range(294, 398, 12):
        cv2.line(bleed_img, (x, 2), (x + 10, 118), (0, 0, 0), 6)
        cv2.line(bleed_img, (x, 2), (x + 10, 118), (235, 235, 235), 3)
    bleed_box = ConsensusLineBox(
        band_idx=0, line_order=0, x1=212, y1=18, x2=286, y2=98, polarity="light"
    )
    res_bleed = refine_line_boxes_with_frames([bleed_img], [bleed_box], max_frames=3)
    assert res_bleed[0].x2 == 286


def test_fuse_aligned_ctc_probs_majority_consensus_confidence_calibration() -> None:
    chars = ["blank", "走", "V"]
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    def _view(seq: list[tuple[str, dict[str, float]]]) -> _FakeRecProbOutput:
        return _FakeRecProbOutput(_build_ctc_probs(c2i, V, seq, 10), 6, 80, 128)

    # 3/5 views (60% >= 50%) decode exact "走" with top-2 agreeing confs 0.97 and 0.94,
    # while lower-confidence / noisy views dilute fused probability mean < 0.85.
    seq_hi1 = [("走", {"走": 0.97}), ("blank", {"blank": 0.99})]
    seq_hi2 = [("走", {"走": 0.94}), ("blank", {"blank": 0.99})]
    seq_mid = [("走", {"走": 0.60, "V": 0.15}), ("blank", {"blank": 0.99})]
    seq_v = [("V", {"V": 0.70, "走": 0.25}), ("走", {"走": 0.65}), ("blank", {"blank": 0.99})]
    # Equal weights dilute fused prob on single "走" while keeping exact consensus text "走"
    outputs_maj = [_view(seq_mid), _view(seq_mid), _view(seq_hi1), _view(seq_v), _view(seq_hi2)]
    txt_maj, conf_maj = fuse_aligned_ctc_probs(
        outputs_maj, [0.20, 0.20, 0.20, 0.20, 0.20], chars, has_cleaned_view=True
    )
    assert txt_maj == "走"
    assert abs(conf_maj - 0.94) < 1e-4

    # When < 50% of views agree (only 2/5 exact "走", while 3/5 have "V走" with heavier dilution?
    # Keep fused_txt == "走" via weights, but only 2/5 views individually decode "走"):
    seq_low_alt = [("走", {"走": 0.55, "V": 0.45}), ("blank", {"blank": 0.99})]
    seq_minor_v = [("V", {"V": 0.52, "走": 0.48}), ("走", {"走": 0.65}), ("blank", {"blank": 0.99})]
    outputs_sub50 = [
        _view(seq_hi1),
        _view(seq_hi2),
        _view(seq_minor_v),
        _view(seq_minor_v),
        _view(seq_low_alt),
    ]
    # Test explicitly with 2/5 exact "走" (2*2=4 < 5) by making 3 views decode "V走" or diluted
    # Wait: _view(seq_low_alt) decodes "走"! So make the 3 other views decode "V走" with small weights:
    outputs_min = [
        _view(seq_hi1),
        _view(seq_hi2),
        _view(seq_minor_v),
        _view(seq_minor_v),
        _view(seq_minor_v),
    ]
    txt_min, conf_min = fuse_aligned_ctc_probs(
        outputs_min, [0.40, 0.36, 0.08, 0.08, 0.08], chars, has_cleaned_view=True
    )
    assert txt_min == "走"
    assert conf_min < 0.90  # No majority boost because only 2/5 views (< 50%) agree
