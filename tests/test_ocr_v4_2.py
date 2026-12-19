"""V4.3 pipeline controls. No movie names, dictionaries or exported transcripts."""

import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from subtitle_ocr.core import adaptive, exposures, layers
from subtitle_ocr.core.candidates import dialogue_rows
from subtitle_ocr.core.coreml_static import prepare_det_item
from subtitle_ocr.core.ffmpeg import find_ffmpeg, stream_roi_frames_sharded
from subtitle_ocr.core.measurements import build_det_box, extract_box_visual_stats
from subtitle_ocr.core.observations import Reading, Sample
from subtitle_ocr.core.revision import measure_seam, segment_costs
from subtitle_ocr.core.timeline import complete_rows
from subtitle_ocr.models import RoiRole


def row(label, x=0.45, y=0.5, w=0.22, h=0.2):
    quad = np.array(
        [
            [x - w / 2, y - h / 2],
            [x + w / 2, y - h / 2],
            [x + w / 2, y + h / 2],
            [x - w / 2, y + h / 2],
        ]
    )
    image = np.zeros((100, 1000, 3), np.uint8)
    image[::3] = 255
    visual = extract_box_visual_stats(image, 0, 0, 1000, 100)
    return Reading(build_det_box(quad * [1000, 100], 1000, 100, visual), label, 0.99)


def source(alternate=False):
    data = []
    for j in range(36):
        for k in range(2):
            x = 0.71 if alternate and j % 2 else 0.45
            r = row(f"subtitle {j}", x, w=0.12 + 0.03 * (j % 5))
            data.append(Sample(len(data), 5 * j + k * 0.2, [r]))
    return data


def test_validation_rejects_one_scene_and_keeps_real_alternation():
    data = source()
    for j in range(8):
        for k in range(2):
            r = row(f"tag{j}", 0.77, 0.23, 0.06, 0.08)
            data.append(Sample(len(data), 176 + j * 0.4 + k * 0.2, [r]))
    (first,) = layers.learn_layers(data)
    assert first.anchor == pytest.approx(0.45)
    assert first.groups > 2 and first.gain > 0
    assert sorted(l.anchor for l in layers.learn_layers(source(True))) == pytest.approx(
        [0.45, 0.71]
    )


def test_foreground_may_coexist_with_card_and_filter_can_be_disabled():
    layers_ = layers.learn_layers(source())
    data = [
        Sample(i, 0.2 * i, [row("x", 0.15, w=0.08), row("y", w=0.10), row("z", 0.75, w=0.08)])
        for i in range(2)
    ]
    clean = dialogue_rows(data, RoiRole.MAIN, 5, True, 100, profiles=layers_)
    assert [[r.text for r in rows] for rows in clean] == [["y"], ["y"]]
    assert dialogue_rows(data, RoiRole.MAIN, 5, False, 100) == [s.readings for s in data]
    for sample in data:
        sample.readings[1] = row("y", y=0.18, w=0.10, h=0.09)
    assert not any(dialogue_rows(data, RoiRole.MAIN, 5, True, 100, profiles=layers_))


def test_missing_tail_needs_its_own_ink_and_never_votes():
    full, partial = row("abcde"), row("abc", x=0.39, w=0.1)
    full.edges = np.arange(265, 425, dtype=np.uint16)
    partial.edges = full.edges[:75]

    def recover(edges):
        bitmap = np.zeros(768 * 72, np.uint8)
        bitmap[edges] = 1
        rows = [[full], [partial]]
        samples = [Sample(0, 0, rows[0]), Sample(1, 0.2, rows[1], np.packbits(bitmap))]
        return complete_rows(samples, rows)[1]

    assert recover(partial.edges).text == "abc"
    inferred = recover(full.edges)
    assert inferred.text == "abcde" and inferred.rows[0][0].inferred


def test_native_strokes_can_reverse_a_cut_but_never_cross_a_blank():
    box = SimpleNamespace(x1=0, x2=220, y1=0, y2=20)
    first = np.zeros((20, 220, 3), np.uint8)
    first[3:17, ::6] = 255
    changed = first.copy()
    changed[:, 180:190] = 0
    confidence = np.ones(2)

    def solve(second, blank, texts):
        scores = np.array([1, 0, 1]) if blank else confidence
        frames = [(0, first), (0.1, second)]
        seam = measure_seam(frames, [box], scores, scores)
        events = [
            SimpleNamespace(start_sec=i, end_sec=i + 1, abut_next=True, seam=seam) for i in range(2)
        ]
        return segment_costs(events, [(t, 0.98, []) for t in texts])

    assert len(solve(first, False, ["ABC", "ABC"])) == 1
    assert len(solve(first, True, ["ABC", "ABC"])) == 2
    assert len(solve(changed, False, ["ABC", "ABD"])) == 2
    assert len(solve(first, False, ["ABC", "ABD"])) == 1


def test_repeated_exposure_is_not_a_vote_and_origin_is_not_zero():
    idx = exposures.parse_index(
        [
            "packet|pts=500",
            "packet|pts=900",
            "packet|pts=620",
            "stream|index=1|time_base=1/1000",
            "format|start_time=0.5",
        ]
    )
    assert [idx.at(t) for t in (0.0, 0.11, 0.12, 0.39, 0.4)] == [500, 500, 620, 620, 900]
    assert exposures.redundant_ticks(idx, 0, 0.51) == {0, 2, 4}
    data = [Sample(i, i / 10, []) for i in range(6)]
    unique = exposures.unique_samples(data, idx)
    assert [s.source_pts for s in unique] == [500, 620, 900]
    assert not exposures.novel_ticks({1, 2, 3, 4}, unique, idx, 10, 0)
    assert exposures.parse_index(["packet|pts=7", "packet|pts=7"]) is None


def test_parallel_review_preroll_does_not_resubmit_ticks():
    role = RoiRole.MAIN
    wanted = set(range(1, 32, 2)) | {100, 200, 300, 400}

    def frames(hz, lo, hi, ordered):
        for i in range(round((hi - lo) * hz)):
            yield i, lo + i / hz, {role: 1}

    stats = adaptive.ScanStats()
    got = list(adaptive._supplement(frames, {role: wanted}, 10, 0, 42, stats))
    assert [k for k, _, _ in got] == sorted(wanted)
    assert stats.supplemental == len(wanted)


@pytest.mark.parametrize("h,bucket", [(116, 128), (208, 128)])
def test_thin_bucket_keeps_every_resized_pixel(h, bucket):
    from subtitle_ocr.core.coreml_static import preprocess_det_chw, select_det_bucket

    image = np.random.default_rng(42).integers(0, 256, (h, 3280, 3), np.uint8)
    thin = prepare_det_item(image)
    height, width = select_det_bucket(thin.work_h, thin.work_w)
    reference, new_h, new_w = preprocess_det_chw(thin.work_img, height, width)
    assert thin.bucket_h == bucket < height
    assert (thin.new_h, thin.new_w) == (new_h, new_w)
    np.testing.assert_array_equal(thin.tensor_chw, reference[:, : thin.bucket_h])
    assert not reference[:, thin.bucket_h :].any()


def test_grid_pts_matches_displayed_pixels_at_held_vfr_ticks(tmp_path):
    ff = find_ffmpeg()
    path = tmp_path / "held.mkv"
    subprocess.run(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x96:r=25:d=2",
            "-vf",
            "select='eq(mod(n,7),0)+eq(mod(n,7),1)'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
    )
    index = exposures.index_video(path, ff)
    assert index and len(index.pts) == 15
    stream = stream_roi_frames_sharded(
        path, {RoiRole.MAIN: (0, 0, 160, 96)}, 10, ff, use_hwaccel=False, max_shards=1
    )
    raw = subprocess.check_output(
        [
            str(ff),
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            "scale=iw:ih,format=bgr24",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    source = np.frombuffer(raw, np.uint8).reshape(-1, 96, 160, 3)
    seen = []
    for _, t, frames in stream:
        pts = index.at(t)
        seen.append(pts)
        np.testing.assert_array_equal(frames[RoiRole.MAIN], source[index.pts.index(pts)])
    assert len(set(seen)) < len(seen)


def test_displaced_surroundings_are_independent_of_strokes():
    rng = np.random.default_rng(7)
    a = (rng.random((72, 768)) < 0.15).astype(np.uint8)
    r, s = row("plate"), row("plate")
    y, x = np.nonzero(a[30:42, 270:410])
    r.edges = ((y + 30) * 768 + x + 270).astype(np.uint16)
    b = np.roll(a, 5, axis=1)

    def score():
        samples = [Sample(0, 0, [r], np.packbits(a)), Sample(1, 0.2, [s], np.packbits(b))]
        return layers.screen_motion(samples, {r})

    assert score()[r] < 0
    b[30:42, 270:410] = a[30:42, 270:410]
    assert score()[r] > 0


def test_ordered_score_is_global_and_does_not_double_count_background(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.ocr_metrics import ordered_matches, summary

    truth = [(0, 10, "A"), (10, 20, "B")]
    predicted = [(0, 4, "A"), (4, 15, "B")]
    assert ordered_matches(truth, predicted, 0.3) == [(0, 0), (1, 1)]
    data = summary([], [(0, 10, "A"), (8, 12, "B")], 10, 2)
    assert data["cer"] is None
    assert data["false_seconds"] == pytest.approx(1.2)
    assert data["blank_fraction"] == pytest.approx(0.6)


def test_counter_needs_a_stable_clock_not_just_numbers():
    from subtitle_ocr.core.roi_detector import _is_counter

    times = [0.0, 0.5, 1.0, 2.0, 4.0]
    assert _is_counter(["0", "12", "25", "50", "100"], times)
    assert not _is_counter(["0", "12", "25", "30", "100"], times)
    assert not _is_counter(["5", "3", "2"], times[:3])
    assert not _is_counter(["50", "40", "30", "20", "10"], times)


def test_empty_handles_outside_both_views_are_not_a_gap():
    first = np.zeros((24, 240, 3), np.uint8)
    first[6:18, ::6] = 255
    blank = np.zeros_like(first)
    frames = list(enumerate([blank, first, first, first, blank]))
    boxes = [SimpleNamespace(x1=0, x2=240, y1=0, y2=24)]
    score = np.array([0, 1, 1, 1, 0])
    seam = measure_seam(frames, boxes, score, score)
    assert not seam.blank and seam.continuity == 1
    score[2] = 0
    frames[2] = (2, blank)
    assert measure_seam(frames, boxes, score, score).blank


def test_fused_quality_cannot_borrow_a_confidence_to_pass_threshold():
    from subtitle_ocr.core.timeline import transcript

    assert transcript([("x", 0.99)] * 5, "x", 0.92) == ("x", 0.92)


def test_short_context_uses_geometry_when_folds_are_underidentified():
    few = source()[:20]
    for s in few:
        s.readings.append(row("badge", 0.84, 0.8, 0.1))
    profiles = layers.learn_layers(few)
    assert len(profiles) == 1 and not isinstance(profiles[0], layers.Layer)
    result = dialogue_rows(few, RoiRole.MAIN, 5, True, 60, profiles=profiles)
    assert all(len(kept) == 1 and kept[0].text.startswith("subtitle") for kept in result)


def test_partial_index_with_nonzero_pts_origin(tmp_path):
    ff = find_ffmpeg()
    path = tmp_path / "clock.mkv"
    subprocess.run(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x32:r=10:d=5",
            "-output_ts_offset",
            "120",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
    )
    idx = exposures.index_video(path, ff, start=3.0, end=3.8)
    assert idx is not None and idx.origin == 120
    assert idx.time(idx.at(3.7)) == pytest.approx(3.7)


def test_only_new_phase_can_introduce_a_cue():
    from subtitle_ocr.models import OcrSettings

    data = [Sample(i, i / 10, [row("Go!")] if i == 4 else []) for i in range(10)]
    low = adaptive.estimate(data[1::2], RoiRole.MAIN, OcrSettings(), 1.0, 0.0, 1.0)
    high = adaptive.estimate(data, RoiRole.MAIN, OcrSettings(sample_fps=10), 1.0, 0.0, 1.0, low)
    assert not any(low.path.states)
    assert [i for i, s in enumerate(high.path.states) if s] == [4]
    assert high.path.cost < high.path.prior_cost


def test_benchmark_gate_requires_both_presets_and_unrounded_medians(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.compare_benchmarks import compare, compare_once

    runs = []
    for hz in (5, 10):
        for tag in ("dev", "base", "base", "dev", "dev", "base"):
            runs.append(
                {
                    "started_at": 300 * len(runs),
                    "duration": 20,
                    "total_s": 100 if tag == "base" else 160,
                    "revision": tag,
                    "pipeline": "v4.3" if tag == "dev" else None,
                    "source": "one",
                    "backend": "gpu",
                    "stages": {"1.0": 1},
                    "hardware_requests": 4,
                    "videotoolbox_preflight": True,
                    "entries": [[1, 2, "a"]],
                    "count": 1,
                    "model_s": 2,
                    "roi_s": 2,
                    "child_cpu_s": 10,
                    "peak_rss_bytes": 400,
                    "settings": {"start_sec": 0, "end_sec": None, "sample_fps": hz},
                }
            )
    assert compare_once(runs[1], runs[0])[5]["passed"]
    runs[0]["total_s"] = 200
    assert not compare_once(runs[1], runs[0])[5]["passed"]
    runs[6]["total_s"] = 160.001
    runs[9]["total_s"] = 160.002
    result = compare(runs[::-1], "base", "dev")
    assert result[5]["passed"] and not result[10]["passed"]
    with pytest.raises(ValueError, match="Overlapping"):
        compare(runs[:-1] + [runs[0]], "base", "dev")
    runs[-1]["settings"]["start_sec"] = 10
    with pytest.raises(ValueError, match="settings"):
        compare(runs, "base", "dev")


def test_confidence_is_an_export_gate_not_a_review_trigger():
    from subtitle_ocr.core.timeline import render
    from subtitle_ocr.models import OcrSettings

    role = RoiRole.MAIN
    settings = OcrSettings()
    assert settings.min_confidence == 0.90
    assert OcrSettings.from_persisted_dict({"min_confidence": .95}).min_confidence == .95
    events = {role: [
        SimpleNamespace(start_sec=i, end_sec=i + d, review_note="check")
        for i, d in enumerate((.5, .5, .03, .5))
    ]}
    values = {(role, i): (t, c, []) for i, (t, c) in enumerate(
        [("A", .9), ("B", .899), ("C", .1), ("", .99)]
    )}
    pending, counts = [], {}
    entries = render(events, values, settings, 4, pending=pending, counts=counts)
    assert [(e.text, e.review_note) for e in entries] == [("A", "check")]
    assert [e.text for e in pending] == ["B"]
    assert counts == {"confidence": 1, "accepted": 1, "duration": 1, "no_readout": 1}
    settings.min_confidence = .95
    assert not render(events, values, settings, 4)


def test_visual_tracks_require_ink_for_disagreeing_transcripts():
    from subtitle_ocr.core.candidates import _tracks

    first, flicker, changed = row("abcd"), row("abed"), row("abfd")
    first.edges = np.arange(100)
    flicker.edges = np.arange(5, 105)
    changed.edges = np.arange(80, 180)
    samples = [Sample(i, .2*i, [r]) for i, r in enumerate((first, flicker, changed))]
    assert [len(track) for track in _tracks(samples)] == [2, 1]
    flicker.edges = None
    assert [len(track) for track in _tracks(samples)] == [1, 1, 1]


def test_ctc_distinguishes_spaces_punctuation_and_ambiguous_glyphs():
    from subtitle_ocr.core.character_evidence import measure_line

    vocab = ["blank", "A", "B", " ", "!"]
    matrix = np.array([
        [0, .55, .45, 0, 0], [0, .8, .2, 0, 0], [.3, 0, 0, .7, 0],
        [0, 0, 1, 0, 0], [.2, 0, 0, 0, .8],
    ])
    view = SimpleNamespace(views=[np.zeros((30, 100), np.uint8)], raw_view_offset=0)
    result = measure_line("A B!", .76, matrix, vocab, view)
    assert result.summary()["mean"] == {"body": .775, "space": .7, "punctuation": .8}
    assert result.disputed[0].other == "B"
    assert "A / B" in result.note() and "空格" in result.note() and "标点" in result.note()
    assert result.confidence == .76
    # A recovered space in a CTC blank has no emitted token of its own.
    matrix[2] = [1, 0, 0, 0, 0]
    result = measure_line("A B!", .76, matrix, vocab, view)
    assert [g.position for g in result.glyphs] == [0, 2, 3]


@pytest.mark.parametrize("retry", [.68, .999])
def test_same_text_recheck_neither_reduces_nor_inflates_score(retry):
    from subtitle_ocr.core.character_evidence import GlyphLibrary, LineEvidence, select_line

    line = LineEvidence("GO", .91, retry=[("GO", retry)] * 3)
    selected, source = select_line(
        line, [("GO", .98)] * 4, [], ("GO", .91), True, GlyphLibrary(), ("main", 0)
    )
    assert selected == ("GO", .91)
    assert source == "first"


def test_glyphs_require_other_events_both_classes_and_a_complete_reading():
    from subtitle_ocr.core.character_evidence import GlyphLibrary, Glyph, LineEvidence

    def record(char, ink, score=1.):
        return LineEvidence(char, score, [Glyph(0, 0, char, score, "B", 1-score, ink)])

    key = ("main", 0)
    lib = GlyphLibrary()
    a, b = np.eye(2)
    refs = [record("A", a), record("B", b), record("A", a), record("B", b)]
    target = record("A", b, .65)
    for r in refs[:3]:
        lib.learn(key, r, [(r.text, 1.)] * 3)
    assert lib.choose(key, target, [("B", .92)]) is None
    lib.learn(key, refs[3], [("B", 1.)] * 2)
    assert lib.choose(key, target, []) is None
    assert lib.choose(("top", 0), target, [("B", .92)]) is None
    assert lib.choose(key, target, [("B", .92)]) == ("B", .92)
    assert lib.choose(key, record("A", a, .65), [("B", .92)]) is None


def test_low_rate_alternatives_survive_extra_observations():
    from subtitle_ocr.core.timeline import infer_events, observe

    role = RoiRole.MAIN
    samples = [Sample(i, i / 10, [row("Hi")]) for i in range(6)]
    common = {s.timestamp_sec: observe([row("Hi!")]) for s in samples[1::2]}
    events = infer_events(role, samples, [s.readings for s in samples], 10, 0, .6, low_rows=common)
    assert events[0].common_readings[0] == [("Hi!", .99)] * 3
    assert events[0].row_readings[0] == [("Hi", .99)] * 3


def test_high_rate_needs_support_to_replace_native_text():
    from subtitle_ocr.core.character_evidence import GlyphLibrary, LineEvidence, select_line

    lib = GlyphLibrary()
    primary = ("Well", .91)
    alternative = ("We'll", .98)
    evidence = LineEvidence(*primary)
    # A conflicting scale alone cannot replace even a lower scoring line.
    evidence.retry = [alternative, alternative]
    assert select_line(evidence, [primary], [], primary, False, lib, 0)[0] == primary
    assert select_line(evidence, [primary, alternative], [], primary, False, lib, 0) == (
        primary, "scale_conflict"
    )
    assert select_line(evidence, [alternative] * 2, [], primary, False, lib, 0) == (
        alternative, "scale"
    )
    evidence.retry = [primary, alternative]
    chosen, source = select_line(
        evidence, [primary, primary, alternative], [alternative] * 2, primary, False, lib, 0
    )
    assert chosen == alternative and source == "common"


def test_default_pipeline_keeps_rejected_cues_for_review():
    from subtitle_ocr.core.pipeline import SubtitleOcrPipeline
    from subtitle_ocr.core.timeline import render
    from subtitle_ocr.models import OcrSettings

    assert SubtitleOcrPipeline.version == "v4.3"
    pending = []
    result = render(
        {RoiRole.MAIN: [SimpleNamespace(start_sec=0, end_sec=1)]},
        {(RoiRole.MAIN, 0): ("Hello", .8, [])},
        OcrSettings(), 1, pending=pending,
    )
    assert result == []
    assert [e.text for e in pending] == ["Hello"]


def _first_reads(order, low=False):
    from subtitle_ocr.core.first_read import Line, read_stream

    class Engine:
        def rec_batch_size_for_bucket(self, bucket):
            return 8

        def run_rec_texts_batch(self, inputs):
            return [
                ("uncertain", 0.94) if low and im[0, 0, 0] == 1 else ("Hi!", 0.99)
                for im in inputs
            ]

    records = {}
    frames = []
    for role, tick, visible in order:
        lines = []
        if visible:
            reading = row("")
            records[role, tick] = reading
            image = np.full((24, 160, 3), tick, np.uint8)
            ink = np.zeros(image.shape[:2], np.uint8)
            ink[3:-3, 6:-6:3] = 1
            lines.append(Line((reading, image), 30, 12, ink))
        frames.append((role, tick, lines))
    stats = adaptive.ScanStats()
    read_stream(iter(frames), Engine(), lambda: False, stats)
    return records, stats


def test_out_of_order_shared_reads_keep_geometry_and_cast_only_one_vote():
    from subtitle_ocr.core.timeline import infer_events

    role = RoiRole.MAIN
    records, stats = _first_reads([(role, i, True) for i in (9, 4, 7, 1, 5, 2, 3)])
    assert (stats.initial_reads, stats.reused, stats.rereads) == (3, 4, 0)
    assert {i for (_, i), r in records.items() if not r.reused} == {1, 2, 4}
    samples = [Sample(i, i / 10, [records[role, i]]) for i in range(1, 10, 2)]
    (event,) = infer_events(role, samples, [s.readings for s in samples], 5, 0, 1)
    assert event.timestamps == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert event.row_readings == [[("Hi!", 0.99)]]
    assert event.readings == [("Hi!", 0.99)]


def test_low_score_is_read_again_even_above_export_threshold():
    role = RoiRole.MAIN
    records, stats = _first_reads([(role, i, True) for i in (5, 3, 1)], low=True)
    assert (stats.initial_reads, stats.reused, stats.rereads) == (3, 0, 2)
    assert records[role, 1].text == "uncertain"
    assert records[role, 3].text == records[role, 5].text == "Hi!"


def test_reuse_never_crosses_a_gap_role_or_source_second():
    role = RoiRole.MAIN
    order = [(role, i, i != 5) for i in (3, 5, 7, 9, 11)] + [(RoiRole.TOP_NOTE, 9, True)]
    records, stats = _first_reads(order)
    assert stats.reused == 1 and records[role, 9].reused


def test_matching_ink_uses_screen_coordinates_and_checks_the_outer_margin():
    from subtitle_ocr.core.first_read import Line

    ink = np.zeros((30, 720), np.uint8)
    ink[5:25, 10:710:3] = 1
    left = Line(None, 8, 20, ink)
    wider = Line(None, 6, 20, np.pad(ink, ((0, 0), (2, 6))))
    assert left.matches(wider) and wider.matches(left)
    wider.ink[22:27, -5:-1] = 1
    assert not left.matches(wider) and not wider.matches(left)
    assert not Line(None, 8, 20, ink * 0).matches(Line(None, 8, 20, ink * 0))


@pytest.mark.parametrize("other,segments", [
    ("A・B 2", 1), ("A · B2", 1), ("A·B3", 2), ("A·B2!", 2), ("A·B\n2", 2),
])
def test_seams_distinguish_spacing_from_a_changed_glyph(other, segments):
    from subtitle_ocr.core.revision import Seam

    seam = Seam(0.96, 0.84, False, localized_change=True)
    events = [SimpleNamespace(start_sec=i, end_sec=i + 1, abut_next=True, seam=seam)
              for i in range(2)]
    assert len(segment_costs(events, [("A·B2", .99, []), (other, .99, [])])) == segments


def test_foreground_trim_requires_both_margins_and_agreement_across_frames():
    from subtitle_ocr.core.revision import isolate_foreground
    from subtitle_ocr.core.temporal_fusion import ConsensusLineBox

    box = ConsensusLineBox(0, 0, 0, 0, 320, 40)
    frame = np.zeros((40, 320, 3), np.uint8)
    frame[14:26, 5:315:4] = 80
    frame[4:36, 60:260:4] = 255
    clean = isolate_foreground([frame, frame.copy()], box)
    assert clean.isolated and 45 < clean.x1 < 60 and 256 < clean.x2 < 270
    marked = frame.copy()
    marked[27:33, 307:313] = 255
    assert isolate_foreground([frame, marked], box) == box
    assert isolate_foreground([marked, marked.copy()], box) == box
    assert isolate_foreground([frame], box) == box


def test_recovering_another_space_preserves_the_existing_break():
    from subtitle_ocr.core.separators import separator_retry
    from subtitle_ocr.core.temporal_fusion import AlignedLineViews, ConsensusLineBox

    image = np.zeros((48, 250, 3), np.uint8)
    for x in (6, 42, 92, 128, 178, 214):
        image[8:40, x:x + 29] = 255
    box = ConsensusLineBox(0, 0, 0, 0, 250, 48)
    views = AlignedLineViews(box, [image.copy() for _ in range(4)], [.25] * 4, False, 1)
    retry = separator_retry(views, "一二 三四五六")
    assert retry and retry.expected == "一二 三四 五六"
    assert not retry.accepts("一二三四 五六", .99, .98)
    assert separator_retry(views, retry.expected) is None


def test_missing_companion_between_complete_cues_requests_unseen_points():
    from subtitle_ocr.core.timeline import observe

    def lines(i):
        if i in (2, 7):
            return []
        if 3 <= i <= 6:
            return [row("one", y=.75)]
        return [row("two", y=.35), row("more", y=.75)]

    samples = [Sample(2*i+1, (2*i+1)/10, lines(i)) for i in range(10)]
    obs = [observe(s.readings) for s in samples]
    path = SimpleNamespace(states=[o.key for o in obs], margins=[.9] * len(obs))
    estimate = adaptive.Estimate(samples, [s.readings for s in samples], obs, path, None)
    stats = adaptive.ScanStats()
    targets = adaptive.requests(estimate, 0, 2, 10, stats)
    assert stats.reasons["missing_row"] == 1
    assert {8, 10, 12} <= targets
    assert not any(k % 2 for k in targets)


def test_sparse_rechecks_are_bounded_by_retained_frames_instead_of_span():
    def stream(hz, lo, hi, ordered):
        for i in range(round((hi-lo)*hz)):
            yield i, lo + i/hz, {RoiRole.MAIN: i}

    wanted = {1, 10, 19, 28, 37, 46, 90, 140, 220, 310}
    stats = adaptive.ScanStats()
    values = adaptive._supplement(
        stream, {RoiRole.MAIN: wanted}, 10, 0, 32, stats, frame_bytes=16 * 1024**2
    )
    assert [k for k, _, _ in values] == sorted(wanted)
    assert stats.windows == 6


def test_complete_reading_never_combines_conflicting_rows_or_invents_punctuation():
    from subtitle_ocr.core.revision import _complete_reading

    events = [
        SimpleNamespace(start_sec=a, end_sec=b, row_readings=[[("OK?", .99)]])
        for a, b in [(0, .2), (.2, 1.8), (1.8, 2)]
    ]

    def choose(*texts):
        values = [(t, .98, []) for t in texts]
        return texts[_complete_reading(events, values, 0, 3, 1)]

    assert choose("是\nOK", "OK", "是\nOK") == "是\nOK"
    assert choose("是\nOK", "OK", "好\nOK") == "OK"
    assert choose("OK", "OK", "OK") == "OK"
    assert choose("OK?", "OK", "OK") == "OK?"
    assert choose("OK?", "OK", "OK!") == "OK"
    events[0].row_readings = events[2].row_readings = [[]]
    assert choose("OK?", "OK", "OK") == "OK"
    assert choose("OK?", "OK", "OK?") == "OK?"


def test_rejected_neighbour_cannot_lend_alignment_to_a_lonely_fragment():
    profile, = layers.learn_layers(source())
    left = row("left", x=.38, w=.137)
    right = row("right", x=.52, w=.137)
    samples = [Sample(0, 0, [left, right])]
    role = RoiRole.MAIN
    assert len(dialogue_rows(samples, role, 5, True, 20, profiles=(profile,))[0]) == 2
    # A misoriented neighbour cannot support the combined horizontal extent.
    left.box.angle_deg = 45
    assert dialogue_rows(samples, role, 5, True, 20, profiles=(profile,)) == [[]]


def test_partial_glyph_edit_is_visible_against_a_stable_line():
    # One changed stroke accounts for much less than a whole character.
    # Comparable loss spread over the entire screen is scene noise.
    first = np.zeros((40, 400, 3), np.uint8)
    first[4:36, 3::5] = 255
    box = SimpleNamespace(x1=0, x2=400, y1=0, y2=40)
    scores = np.ones(2)

    def seam(second):
        return measure_seam([(0, first), (.04, second)], [box], scores, scores)

    second = first.copy()
    second[4:36, 103] = 0
    change = seam(second)
    assert change.strict_tile > .65 and change.localized_change
    second[4:36, 3::20] = 0
    assert not seam(second).localized_change


def test_local_overlay_needs_an_independent_moving_layout():
    from dataclasses import replace

    primary, = layers.learn_layers(source())
    local = replace(primary, axis="x1", anchor=0.05, height=0.09, groups=3,
                    location=(0.05, 0.15, 0.09, *primary.location[3:]))
    samples = [Sample(i, i / 5, [
        row(str(i), x=.15, w=.20, y=.15, h=.09),
        row("a", x=.8), row("b", x=.9),
    ]) for i in range(5)]
    models = (primary, local)
    assert layers.independent_overlays(samples, models, set(), set()) == set()
    moving = {r for s in samples for r in s.readings[1:]}
    assert layers.independent_overlays(samples, models, moving, set()) == {1}
    for s in samples:
        s.readings.append(row("companion"))
    assert layers.independent_overlays(samples, models, moving, set()) == set()


def test_track_axis_survives_two_profiles_and_vertical_reordering():
    from subtitle_ocr.core.timeline import infer_events

    profiles = sorted(layers.learn_layers(source(True)), key=lambda p: p.anchor)
    upper, lower = row("test", .71, .27), row("next", .45, .71)
    upper.track, lower.track = 1, 0
    sample = Sample(0, .2, [lower, upper])
    event, = infer_events(RoiRole.MAIN, [sample], [sample.readings], 5, 0, .4,
                          profiles=profiles)
    assert event.tracks == {0: 1, 1: 0}
    assert event.alignment[1][1] == pytest.approx(.45)
    assert event.alignment[0][1] == pytest.approx(.71)


@pytest.mark.parametrize("offset", [0, 19])
def test_foreground_requires_independent_frames_and_retains_edge_marks(offset):
    from subtitle_ocr.core.foreground import separate
    from subtitle_ocr.core.temporal_fusion import ConsensusLineBox

    b = ConsensusLineBox(0, 0, 0, 0, 400, 50)
    frames = [np.zeros((50, 400, 3), np.uint8) for _ in range(2)]
    for i, frame in enumerate(frames):
        frame[14:33, 5+i:390:4] = 80
        frame[6:44, 110+offset:290+offset:6] = 255
    event = SimpleNamespace(
        styles={0: (250., .97)}, alignment={0: ("cx", (200+offset)/400)},
        band_boxes_per_frame=[{0: [row("text").box]}],
        row_readings=[[("bad", .95), ("text", .91)]],
    )
    assert separate(event, b, frames, [0, 0]) is None
    alt = separate(event, b, frames, [0, .1])
    assert alt and alt.box.x1 < 110 + offset and alt.box.x2 >= 286 + offset
    assert len(alt.crops) == 2
    for frame in frames:
        frame[35:41, 360:366] = 255
    assert separate(event, b, frames, [0, .1]) is None


def test_masked_conflict_has_its_own_confidence_and_keeps_apostrophe():
    from subtitle_ocr.core.character_evidence import confirmed_foreground
    from subtitle_ocr.core.timeline import render
    from subtitle_ocr.models import OcrSettings

    original = ("I'll", .92)
    assert confirmed_foreground([("Ill", .99)] * 2, original) == original
    assert confirmed_foreground([("X", .99), ("Y", .99)], original) is None
    assert confirmed_foreground([("X", .96)] * 2, ("left X", .999)) == ("X", .96)
    pending = []
    ev = SimpleNamespace(start_sec=0, end_sec=1, ownership_note="check track")
    entries = render({RoiRole.MAIN: [ev]}, {(RoiRole.MAIN, 0): ("X", .99, [])},
                     OcrSettings(), 1, pending=pending)
    assert entries == [] and pending[0].review_note == "check track"


def test_native_gap_needs_every_row_to_disappear_and_dense_coverage():
    from subtitle_ocr.core.revision import check_interval

    bands = [[row("line", y=y, h=.45, w=.9).box] for y in (.25, .75)]
    image = np.zeros((80, 240, 3), np.uint8)
    image[:, 20:200:6] = 255
    empty = np.zeros_like(image)
    single = image.copy()
    single[:40] = 0
    def measure(middle, end=.08):
        return check_interval([(0., image), (.04, middle), (end, image)], bands, 25)
    assert measure(empty) == (.04, .08)
    assert measure(single) is None
    assert measure(image) is True
    assert measure(image, .2) is None


def test_repeated_text_requires_continuity_to_bridge_a_missing_box():
    events = [SimpleNamespace(start_sec=i, end_sec=i+.8, abut_next=False,
                              continuous_next=True) for i in range(2)]
    values = [("same", .96, [])] * 2
    assert len(segment_costs(events, values)) == 1
    assert len(segment_costs(events, [values[0], ("diff", .98, [])])) == 2
    events[0].continuous_next = False
    assert len(segment_costs(events, values)) == 2


def test_weak_or_transient_edge_does_not_establish_a_glyph_change():
    first = np.zeros((40, 400, 3), np.uint8)
    first[4:36, 3::5] = 255
    box = SimpleNamespace(x1=0, x2=400, y1=0, y2=40)
    scores = np.ones(4)

    def measure(*images):
        frames = [(i / 25, image) for i, image in enumerate(images)]
        return measure_seam(frames, [box], scores, scores).localized_change

    different = first.copy()
    different[4:36, 103] = 0
    assert measure(first, first, different, different)
    assert measure(different, different, first, first)
    assert not measure(first, different, different, different)
    assert not measure(different, different, different, first)
    weak = first.copy()
    weak[4:36, 103] = 165
    assert not measure(weak, weak, different, different)


def test_ownership_dispute_needs_evidence_across_the_event():
    from subtitle_ocr.core.readout import _check_ownership

    event = SimpleNamespace(
        disputed_bands={1}, tracks={0: 2, 1: 1}, ownership_note="",
        row_readings=[[("line", 0.98)], [("background", 0.99)]],
    )
    boxes = [SimpleNamespace(band_idx=i) for i in range(2)]
    notes = []
    _check_ownership(event, boxes, ["line", "background"], notes)
    assert notes and not event.ownership_note
    _check_ownership(event, boxes[1:], ["background"], [])
    assert event.ownership_note
