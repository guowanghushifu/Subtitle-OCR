"""Contracts for the observation, sequence, and readout layers of V4.2."""

import subprocess

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core import OcrEngine, SubtitleOcrPipeline, find_ffmpeg
from subtitle_ocr.core.candidates import dialogue_rows
from subtitle_ocr.core.ffmpeg import _crop_bgr, stream_roi_frames_sharded
from subtitle_ocr.core.observations import Sample
from subtitle_ocr.core.timeline import Evidence, infer_path, transcript
from subtitle_ocr.models import NormalizedRect, OcrSettings, RoiRole


def evidence(*lines):
    return Evidence(lines, "\n".join(lines), 0.99, [])


def test_defaults_and_path_identity():
    assert OcrSettings().sample_fps == 5
    assert OcrSettings().model_variant == "medium"
    a = evidence("I was born in the Year of the Rooster.")
    b = evidence("I was born in the Year of the Tiger.")
    for fps in (5, 10):
        path = [a] * fps + [b] * fps + [a] * fps
        assert infer_path(path, fps) == [e.key for e in path]
        glitch = [a] * fps + [b] + [a] * fps
        assert infer_path(glitch, fps) == [a.key] * len(glitch)


@pytest.mark.parametrize("fps", [5, 10])
def test_short_interruption_missing_line_and_real_change(fps):
    a, b = evidence("等等", "Wait."), evidence("走", "Go!")
    lost = evidence("等等")
    run = [a] * fps + [lost] + [a] * fps
    assert infer_path(run, fps) == [a.key] * len(run)
    interruption = [a] * fps + [b] + [a] * fps
    assert infer_path(interruption, fps) == [o.key for o in interruption]
    assert infer_path([evidence(), b, evidence()], fps) == [(), b.key, ()]


@pytest.mark.parametrize(
    ("actual", "artifact"),
    [
        ("I'll give you a raise.", "Ill give you a raise."),
        ("How many people work there?", "How many people e work there?"),
        ("He had had enough.", "He had enough."),
        ("letter", "leter"),
    ],
)
def test_whole_path_consensus(actual, artifact):
    assert (
        transcript([(actual, 0.99), (actual, 0.98), (artifact, 0.97)], artifact, 0.99)[0] == actual
    )


@pytest.mark.parametrize("source_fps", ["24", "25", "60", "24000/1001"])
def test_grid_pixel_subset_in_both_rois(tmp_path, source_fps):
    ff = find_ffmpeg()
    assert ff
    video = tmp_path / "ticks.mp4"
    subprocess.run(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=320x180:r={source_fps}:d=5",
            "-c:v",
            "libx264",
            str(video),
        ],
        check=True,
    )

    def frames(fps, end=4.6):
        return list(
            stream_roi_frames_sharded(
                video,
                {RoiRole.MAIN: (0, 80, 260, 80), RoiRole.TOP_NOTE: (0, 0, 180, 60)},
                fps,
                ff,
                start_sec=0.4,
                end_sec=end,
                min_shard_span_sec=1.5,
                max_shards=2,
                use_hwaccel=False,
            )
        )

    for end, expected in [(4.6, (21, 42)), (4.51, (21, 42)), (4.5, (20, 41))]:
        low, high = frames(5, end), frames(10, end)
        assert (len(low), len(high)) == expected
        assert max(low[-1][1], high[-1][1]) < end
        for (_, ts, lo), (_, ts2, hi) in zip(low, high[1::2], strict=True):
            assert ts == pytest.approx(ts2)
            for role in lo:
                np.testing.assert_array_equal(lo[role], hi[role])


def test_short_cue_only_visible_on_added_ticks(tmp_path):
    """Three native frames, all between successive 5 Hz ticks."""
    ff = find_ffmpeg()
    assert ff
    video = tmp_path / "short.mp4"
    proc = subprocess.Popen(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "640x360",
            "-pix_fmt",
            "rgb24",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin
    blank = Image.new("RGB", (640, 360), (30, 30, 30))
    cue = blank.copy()
    ImageDraw.Draw(cue).text(
        (320, 305),
        "GO",
        font=ImageFont.load_default(size=40),
        fill="white",
        anchor="mm",
        stroke_width=2,
        stroke_fill="black",
    )
    with proc.stdin:
        for i in range(25):
            proc.stdin.write((cue if 4 <= i < 7 else blank).tobytes())
    assert proc.wait() == 0
    pipe = SubtitleOcrPipeline(OcrEngine(use_gpu=False), ff)
    roi = {RoiRole.MAIN: NormalizedRect(0.05, 0.7, 0.9, 0.28)}
    (recovered,) = pipe.run(video, roi, OcrSettings(sample_fps=5))
    assert recovered.text == "GO"
    assert pipe.stats.primary == 5 and pipe.stats.transient > 0
    (entry,) = pipe.run(video, roi, OcrSettings(sample_fps=10))
    assert entry.text == "GO"
    assert entry.start_sec == pytest.approx(0.16, abs=0.041)
    assert entry.end_sec == pytest.approx(0.28, abs=0.041)


def reading(text, center, y, width=0.1):
    from subtitle_ocr.core.measurements import build_det_box, extract_box_visual_stats
    from subtitle_ocr.core.observations import Reading

    image = np.zeros((100, 1000, 3), np.uint8)
    x1, x2 = (center - width / 2) * 1000, (center + width / 2) * 1000
    y1, y2 = y * 100 - 5, y * 100 + 5
    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    visual = extract_box_visual_stats(image, x1, y1, x2, y2)
    box = build_det_box(quad, 1000, 100, visual)
    assert box
    return Reading(box, text, 0.99)


@pytest.mark.parametrize("fps", [5, 10])
def test_translation_vs_expansion_on_same_frame(fps):
    samples = [
        Sample(
            i,
            i / fps,
            [
                reading("走", 0.5 - offset / 2, 0.7, 0.1 + offset),
                reading("消防", 0.7 - offset, 0.3),
            ],
        )
        for i, offset in enumerate([0.12, 0.06, 0])
    ]
    rows = dialogue_rows(samples, RoiRole.MAIN, fps, True, 500)
    assert [[r.text for r in row] for row in rows] == [["走"]] * 3


def test_credits_are_excluded_before_learning_and_only_in_main():
    names = [reading("A", 0.30, 0.15), reading("B", 0.50, 0.15), reading("C", 0.70, 0.15)]
    words = [reading("这是谁？", 0.50, 0.8)]
    samples = [Sample(0, 10.0, names + words), Sample(1, 10.2, [names[1]] + words)]
    assert dialogue_rows(samples, RoiRole.MAIN, 5, True, 500) == [words, words]
    for role, enabled in [(RoiRole.TOP_NOTE, True), (RoiRole.MAIN, False)]:
        assert dialogue_rows(samples, role, 5, enabled, 500) == [s.readings for s in samples]


def test_separators_require_observed_support():
    run = [("别吐别吐", 0.99)] * 3
    assert transcript(run + [("别吐 别吐", 0.99)] * 2, "别吐别吐", 0.99)[0] == "别吐 别吐"
    assert transcript(run + [("别吐 别吐", 0.99)], "别吐别吐", 0.99)[0] == "别吐别吐"


def test_table_with_partially_detected_small_print():
    from dataclasses import replace

    grid = [
        reading(t, x, y)
        for t, x, y in [("a", 0.35, 0.15), ("b", 0.65, 0.15), ("c", 0.35, 0.45), ("d", 0.65, 0.45)]
    ]
    small = reading("fragment", 0.42, 0.25)
    small.box = replace(small.box, bh=0.04)
    line = reading("Hello!", 0.5, 0.8)
    sample = Sample(0, 0.0, grid + [small, line])
    assert dialogue_rows([sample], RoiRole.MAIN, 5, True, 30) == [[line]]


def test_dialogue_competes_with_names_and_logo():
    samples = []
    lines = ["这是什么地方", "请往这边走", "到了吗"]
    for i in range(6):
        rows = [
            reading("甲乙丙"[i // 2], 0.28, 0.4),
            reading(lines[i // 2], 0.57, 0.4, 0.2),
            reading("节目名称", 0.92, 0.6),
        ]
        samples.append(Sample(i, i / 5, rows))
    kept = dialogue_rows(samples, RoiRole.MAIN, 5, True, 20)
    assert [[r.text for r in row] for row in kept] == [[lines[i // 2]] for i in range(6)]


def test_first_read_preserves_identity_across_buckets_and_cancellation():
    from subtitle_ocr.core.observations import recognize

    class Engine:
        def rec_batch_size_for_bucket(self, _):
            return 16

        def run_rec_texts_batch(self, crops):
            assert len(crops) <= 64
            return [(str(im[0, 0, 0]), 0.98) for im in crops]

    crops = [
        (reading("", 0.5, 0.5), np.full((48, 320 if i % 2 else 120, 3), i % 251, np.uint8))
        for i in range(530)
    ]
    recognize(crops, Engine(), lambda: True)
    assert not any(r.text for r, _ in crops)
    recognize(crops, Engine(), lambda: False)
    assert [r.text for r, _ in crops] == [str(i % 251) for i in range(len(crops))]


def test_spacing_containment_and_two_baselines():
    from subtitle_ocr.core.line_layout import join_same_line_segments, render_lines

    assert (
        join_same_line_segments([(0, 14, 24, "I"), (14, 17, 10, "'"), (17, 32, 24, "ll")]) == "I'll"
    )
    assert (
        join_same_line_segments([(0, 98, 24, "people"), (90, 98, 24, "e"), (108, 189, 24, "work")])
        == "people work"
    )
    assert join_same_line_segments([(0, 40, 24, "had"), (46, 86, 24, "had")]) == "had had"
    items = [
        (0, 4, 14, 28, ("I", 1.0)),
        (14, 4, 17, 14, ("'", 1.0)),
        (17, 4, 32, 28, ("ll", 1.0)),
        (0, 18, 40, 55, ("好的", 1.0)),
    ]
    assert render_lines(items) == ("I'll\n好的", 1.0)


@pytest.mark.parametrize("fps", [5, 10])
def test_weak_repeated_textures_and_clear_single_tick(fps):
    from subtitle_ocr.core.timeline import observe

    def path(scores, strength):
        samples = [Sample(0, 0, [])]
        for i, score in enumerate(scores, 1):
            r = reading("行", 0.5, 0.6)
            r.edges = np.arange(30)
            r.box.visual.outline_score = strength
            r.confidence = score
            samples.append(Sample(i, i / fps, [r]))
        samples.append(Sample(len(samples), len(samples) / fps, []))
        rows = dialogue_rows(samples, RoiRole.MAIN, fps, True, 100)
        return infer_path([observe(row) for row in rows], fps)

    assert not any(path([0.96, 0.28], 0.15))
    assert path([0.96], 0.8)[1]
    assert all(path([0.96] * fps, 0.15)[1:-1])


def test_fragment_alignment_is_a_property_of_the_whole_line():
    from subtitle_ocr.core.candidates import Layout, _aligned_fragments

    center = Layout("cx", 0.5, 0.1, 200)
    left, right = reading("first", 0.4, 0.5, 0.195), reading("last", 0.6, 0.5, 0.195)
    distant = reading("logo", 0.86, 0.5)
    assert _aligned_fragments([left, right, distant], center, False) == {left, right}
    assert not _aligned_fragments(
        [reading("name", 0.35, 0.5), reading("title", 0.65, 0.5)], center, False
    )
    edge = Layout("x1", 0.03, 0.1, 200)
    side = [reading("one", 0.08, 0.5), reading("two", 0.18, 0.5)]
    assert not _aligned_fragments(side, edge, True)


def test_expansion_requires_screen_and_text_agreement():
    from subtitle_ocr.core.candidates import Layout, _recover_expansions

    clean = reading("好了", 0.5, 0.5)
    clean.edges = np.arange(30)
    noisy = reading("大好了", 0.44, 0.5, 0.22)
    noisy.edges = np.arange(40)
    rows = [Sample(0, 0, [noisy]), Sample(1, 0.2, [clean])]
    layout = Layout("cx", 0.5, 0.1, 200)

    def recover():
        return _recover_expansions(rows, layout, {clean}, set())

    assert recover()[noisy].inferred and recover()[noisy].text == clean.text
    noisy.text = "下雨了"
    assert not recover()
    noisy.text = "大好了"
    noisy.edges = np.arange(100, 140)
    assert not recover()


def test_lightweight_measurements_keep_dialogue_features():
    from subtitle_ocr.core.measurements import extract_box_visual_stats

    im = np.random.default_rng(17).integers(0, 256, (80, 360, 3), dtype=np.uint8)
    full = extract_box_visual_stats(im, 0, 0, 360, 80)
    light = extract_box_visual_stats(im, 0, 0, 360, 80, lightweight=True)
    assert full.pixel_samples.size and not light.pixel_samples.size
    for name in ("p05", "p50", "p95", "contrast", "grad95", "outline_score"):
        assert getattr(full, name) == getattr(light, name)


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("failure", ["callback", "decoder", "cancel"])
def test_scan_returns_only_after_all_workers_stop(tmp_path, monkeypatch, batched, failure):
    import threading
    from types import SimpleNamespace

    from subtitle_ocr.core import scan
    from subtitle_ocr.models import VideoMeta

    cancel = threading.Event()
    done = threading.Event()
    dummy = np.zeros((32, 64, 3), dtype=np.uint8)

    class Engine:
        supports_async_gpu_pipeline = batched

        def prepare_det_item(self, frame):
            assert batched
            return None

        def detect_frame_raw(self, frame, *, lightweight):
            assert not batched and lightweight
            return SimpleNamespace(boxes=[], visuals=[])

    def stream(**kwargs):
        try:
            for index in range(10000):
                if kwargs["cancel_event"].is_set():
                    break
                if failure == "decoder" and index == 20:
                    raise ValueError("decode error")
                yield index, index / 5, {RoiRole.MAIN: dummy}
        finally:
            done.set()

    def progress(*_):
        if failure == "callback":
            raise ValueError("progress error")
        if failure == "cancel":
            cancel.set()

    monkeypatch.setattr(scan, "stream_roi_frames_sharded", stream)
    meta = VideoMeta(tmp_path / "video.mp4", 64, 32, 25.0, 2000.0)

    def run():
        return scan.detect_samples(
            Engine(),
            tmp_path / "ffmpeg",
            meta.path,
            meta,
            {RoiRole.MAIN: (0, 0, 64, 32)},
            OcrSettings(),
            0.0,
            2000.0,
            2000.0,
            None,
            cancel,
            progress,
        )

    if failure == "cancel":
        assert run() is None
    else:
        with pytest.raises(ValueError, match="decode error|progress error"):
            run()
    assert done.is_set()
    assert not any(t.name.startswith("Stage1") for t in threading.enumerate())


def test_rejected_texture_never_moves_the_dialogue_anchor():
    # Fixed left-aligned title and a neighbouring faint detection. The faint
    # box must not extend the title into the centre of the screen.
    samples = []
    for i in range(8):
        r = reading(str(i // 2), 0.105, 0.5, 0.15)
        r.box.visual.contrast = 210
        samples.append(Sample(i, i * 0.2, [r]))
    noise = reading("noise", 0.26, 0.5, 0.15)
    noise.box.visual.contrast = 30
    samples[-1].readings.append(noise)
    assert not any(dialogue_rows(samples, RoiRole.MAIN, 5, True, 500))


def test_three_adjacent_words_are_not_three_credit_columns():
    words = [
        reading(t, x, 0.5, 0.156) for t, x in zip(("How", "many", "people"), (0.34, 0.5, 0.66))
    ]
    samples = [Sample(0, 10, words)]
    assert dialogue_rows(samples, RoiRole.MAIN, 5, True, 500) == [words]


@pytest.mark.parametrize("fps", [5, 10, 20])
def test_one_exposure_has_the_same_opportunity_to_propose_an_event(fps):
    # The readout may later achieve a higher score in a local window.
    clear = Evidence(("go",), "go", 0.80, [])
    weak = Evidence(("go",), "go", 0.80, [], 0.40)
    assert infer_path([evidence(), clear, evidence()], fps) == [(), clear.key, ()]
    assert not any(infer_path([evidence(), weak, evidence()], fps))


def test_motion_associates_same_word_at_two_screen_positions():
    from subtitle_ocr.core.candidates import _motion

    fixed = [reading("Go", 0.5, 0.6) for _ in range(7)]
    moving = [reading("Go", x, 0.3) for x in (0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2)]
    samples = [Sample(i, i / 10, [fixed[i], moving[i]][:: 1 if i % 2 else -1]) for i in range(7)]
    assert _motion(samples) == (set(moving), set(fixed))


def test_small_print_cannot_borrow_the_dialogue_alignment():
    from dataclasses import replace

    from subtitle_ocr.core.candidates import Layout, _aligned_fragments

    layout = Layout("cx", 0.50, 0.1, 200)
    left = reading("go", 0.45, 0.5)
    right = reading("now", 0.55, 0.5)
    mark = reading("!", 0.605, 0.52, 0.01)
    mark.box = replace(mark.box, bh=0.03)
    noise = reading("tag", 0.36, 0.52, 0.08)
    noise.box = replace(noise.box, bh=0.06)
    assert _aligned_fragments([left, right, noise, mark], layout, False) == {left, right, mark}


def test_subregion_is_an_alternative_not_a_second_vote():
    from subtitle_ocr.core.candidates import Layout, _independent_crops
    from subtitle_ocr.core.measurements import extract_box_visual_stats
    from subtitle_ocr.core.observations import measure

    def scan(i, mixed=True):
        image = np.zeros((60, 800, 3), np.uint8)
        for x in range(0, 560, 14):
            height = 14 if x < 240 and mixed else 42
            image[30 - height // 2 : 30 + height // 2, x : x + 6] = 255
        quad = np.array([[0, 3], [562, 3], [562, 57], [0, 57]], np.float32)
        visual = extract_box_visual_stats(image, 0, 3, 562, 57)
        crops = []

        def enqueue(crop):
            crops.append(crop)
            return True

        sample = measure(i, i / 5, image, [quad], [visual], enqueue, separate_scales=True)
        (original,) = sample.readings
        original.text, original.confidence = "blur", 0.61
        if mixed:
            assert len(crops) == 2
            assert original.alternative is crops[1][0]
            original.alternative.text, original.alternative.confidence = "Main", 0.99
        else:
            assert len(crops) == 1
        return sample

    samples = [scan(0), scan(1), scan(2, False)]
    layout = Layout("cx", 0.5, 0.9, 210)
    assert not _independent_crops(samples[:1], layout, set())
    assert not _independent_crops(samples, Layout("x1", 0, 0.9, 210), set())
    result = _independent_crops(samples, layout, set())
    assert len(result) == 2
    assert all(src.alternative is alt and alt.text == "Main" for src, alt in result.items())
    assert dialogue_rows(samples, RoiRole.MAIN, 5, False, 30) == [s.readings for s in samples]


def test_line_separators_require_consistent_pixels_and_a_matching_model_read():
    from subtitle_ocr.core.separators import separator_retry
    from subtitle_ocr.core.temporal_fusion import AlignedLineViews, ConsensusLineBox

    def line(image):
        h, w = image.shape[:2]
        box = ConsensusLineBox(0, 0, 0, 0, w, h)
        return AlignedLineViews(box, [image.copy() for _ in range(4)], [0.25] * 4, False, 1)

    image = np.zeros((48, 168, 3), np.uint8)
    for x in (6, 42, 92, 128):
        image[8:40, x : x + 29] = 255
    views = line(image)
    retry = separator_retry(views, "没有看到")
    assert retry and retry.expected == "没有 看到"
    assert retry.accepts("没有 看到", 0.99, 0.99)
    assert not retry.accepts("没有 看错", 0.999, 0.99)
    assert not retry.accepts("没有 看到", 0.8, 0.99)
    assert not separator_retry(views, "abcd")
    for crop in views.views[1:]:
        crop[:, 72:92] = 255
    assert not separator_retry(views, "没有看到")
    regular = np.zeros((48, 156, 3), np.uint8)
    for x in (6, 42, 78, 114):
        regular[8:40, x : x + 29] = 255
    assert not separator_retry(line(regular), "没有看到")

    dots = np.zeros((48, 100, 3), np.uint8)
    for x in (65, 75, 85):
        dots[30:35, x : x + 5] = 255
    views = line(dots)
    assert separator_retry(views, "Hi..").expected == "Hi..."
    assert not separator_retry(views, "Hi...")
    views.views[1].fill(0)
    views.views[2].fill(0)
    assert not separator_retry(views, "Hi..")


@pytest.mark.parametrize("fps", [5, 10])
def test_narrow_unrelated_labels_sharing_an_edge_do_not_beat_the_dialogue(fps):
    # Several unrelated labels and a speaker column share a right edge.
    # They have more distinct spellings than the dialogue over this window.
    samples = []
    lines = ["今天去哪啊", "我们去走走", "看那边"]
    for i, label in enumerate(("示例甲", "示例乙", "姓名甲", "姓名乙", "姓名丙")):
        for _ in range(fps // 2):
            rows = [reading(label, 0.27, 0.2 if i < 2 else 0.6, 0.06)]
            if i >= 2:
                rows.append(reading(lines[i - 2], 0.59, 0.6, 0.3 - 0.04 * i))
            samples.append(Sample(len(samples), 200 + len(samples) / fps, rows))
    output = dialogue_rows(samples, RoiRole.MAIN, fps, True, 900)
    assert [r.text for row in output for r in row] == [
        line for line in lines for _ in range(fps // 2)
    ]


@pytest.mark.parametrize("fps", [5, 10])
def test_repeated_second_band_and_an_isolated_short_cue_survive_fine_print(fps):
    from dataclasses import replace

    def small(text, y):
        r = reading(text, 0.5, y)
        r.box = replace(r.box, bh=0.06, y1=y - 0.03, y2=y + 0.03)
        return r

    samples = []
    expected = []
    for zh, en in [("早上好", "Morning."), ("快来", "Come."), ("等等", "Wait.")]:
        for _ in range(fps):
            rows = [reading(zh, 0.5, 0.5), small(en, 0.62)]
            expected.append(rows.copy())
            if zh == "快来":
                rows.append(small("overlay", 0.23))
            samples.append(Sample(len(samples), 200 + len(samples) / fps, rows))
    short = [reading("走", 0.5, 0.5), small("GO", 0.62)]
    samples.append(Sample(len(samples), 203.0, short))
    standalone = [small("single", 0.23)]
    samples.append(Sample(len(samples), 203.0 + 1 / fps, standalone))
    assert dialogue_rows(samples, RoiRole.MAIN, fps, True, 900) == [*expected, short, standalone]


def test_overlay_cannot_erase_observed_blanks_without_reading_the_frames(monkeypatch, tmp_path):
    from subtitle_ocr.core import event_windows
    from subtitle_ocr.core.timeline import infer_events
    from subtitle_ocr.models import VideoMeta

    role = RoiRole.MAIN
    samples = [
        Sample(i, i / 5, [reading("Hi", 0.5, 0.5)] if 5 <= i <= 10 else []) for i in range(16)
    ]
    events = infer_events(role, samples, [s.readings for s in samples], 5, 0, 3.2)
    (event,) = events
    original = (event.start_sec, event.end_sec)
    frame = np.zeros((100, 1000, 3), np.uint8)
    frame[47:54, 450:550] = 255

    def pull(start_sec, end_sec, **kwargs):
        return [(t, frame) for t in np.arange(start_sec, end_sec, 0.04)]

    monkeypatch.setattr(event_windows, "extract_window_frames", pull)
    # A high confidence stroke match at both extremes of each search window.
    monkeypatch.setattr(
        event_windows,
        "score_gradients_against_template",
        lambda gradients, _: np.ones(len(gradients), dtype=np.float32),
    )
    meta = VideoMeta(tmp_path / "v.mp4", 1000, 100, 25.0, 3.2)
    _, pending = event_windows.measure_events(
        tmp_path / "ffmpeg",
        meta.path,
        meta,
        {role: (0, 0, 1000, 100)},
        {role: events},
        OcrSettings(filter_background_text=False),
        0,
        3.2,
        None,
        None,
        None,
    )
    assert (event.start_sec, event.end_sec) == original
    assert {a.mode for a in pending} == {"appear", "disappear"}
    assert all(a.old_margin == 0 and a.crops_per_frame for a in pending)


@pytest.mark.parametrize("rate", [10, 20])
def test_seek_matches_sequential_at_nonzero_origin(tmp_path, rate):
    from subtitle_ocr.core.adaptive import ScanStats, _supplement

    ff = find_ffmpeg()
    assert ff
    video = tmp_path / "ticks.mp4"
    subprocess.run(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=24000/1001:d=7",
            "-c:v",
            "libx264",
            str(video),
        ],
        check=True,
    )
    rects = {RoiRole.MAIN: (17, 81, 260, 80), RoiRole.TOP_NOTE: (6, 0, 180, 60)}
    start, end = 0.371, 6.29

    def stream(hz, lo, hi, ordered, shards=2):
        return stream_roi_frames_sharded(
            video,
            rects,
            hz,
            ff,
            lo,
            hi,
            min_shard_span_sec=1.0,
            max_shards=shards,
            use_hwaccel=False,
            ordered=ordered,
        )

    full = list(stream(rate, start, end, True, 1))
    shards = list(stream(rate, start, end, True))
    targets = {RoiRole.MAIN: {4, rate * 4 + 3, rate * 5 + 5}, RoiRole.TOP_NOTE: {4, rate * 5 + 5}}
    stats = ScanStats()
    extra = list(_supplement(stream, targets, rate, start, end, stats))
    assert stats.supplemental == 5 and len(extra) == 3
    assert len(shards) == len(full)
    for i, t, images in extra + shards:
        assert t == pytest.approx(full[i][1])
        for role, im in images.items():
            np.testing.assert_array_equal(im, full[i][2][role], err_msg=f"tick {i}")


@pytest.mark.parametrize("pixel_format", ["nv12", "p010le", "yuv420p", "yuv420p10le"])
def test_roi_conversion_is_explicit_and_matches_full_frame(pixel_format):
    """Disallow implicit full-frame auto_scale and check chroma at ROI boundaries."""
    ff = find_ffmpeg()
    assert ff

    def render(filters, width, height):
        raw = subprocess.check_output(
            [
                str(ff), "-v", "error", "-noauto_conversion_filters",
                "-f", "lavfi", "-i", f"testsrc2=s=640x360:r=25:d=0.2,format={pixel_format}",
                "-vf", f"fps=10,{filters}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
            ]
        )
        return np.frombuffer(raw, np.uint8).reshape(2, height, width, 3)

    # A single-thread full-frame reference avoids threaded NV12 slice artifacts.
    ref_filter = (
        "scale=iw:ih:threads=1,noformat=nv12,scale=iw:ih:threads=1,format=bgr24"
        if pixel_format == "nv12"
        else "scale=iw:ih:threads=1,format=bgr24"
    )
    full = render(ref_filter, 640, 360)
    for x, y, w, h in [(21, 33, 398, 198), (0, 0, 123, 73), (511, 253, 129, 107)]:
        filters = _crop_bgr(x, y, w, h)
        assert "threads=" not in filters
        actual = render(filters, w, h)
        np.testing.assert_array_equal(actual, full[:, y : y + h, x : x + w])


def test_ten_bit_odd_origin_matches_aligned_parent(tmp_path):
    ff = find_ffmpeg()
    assert ff
    video = tmp_path / "color.mkv"
    subprocess.run(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=25:d=0.4",
            "-pix_fmt",
            "yuv420p10le",
            "-c:v",
            "ffv1",
            str(video),
        ],
        check=True,
    )
    rects = {RoiRole.MAIN: (21, 33, 399, 199), RoiRole.TOP_NOTE: (20, 32, 400, 200)}
    frames = list(stream_roi_frames_sharded(video, rects, 10, ff, use_hwaccel=False))
    assert len(frames) == 4
    for _, _, images in frames:
        np.testing.assert_array_equal(images[RoiRole.MAIN], images[RoiRole.TOP_NOTE][1:, 1:])


def test_companion_requires_visible_strokes_and_cannot_vote_twice():
    from subtitle_ocr.core.timeline import complete_rows, infer_events

    a, b = reading("A", 0.5, 0.3), reading("B", 0.5, 0.8)
    b.edges = np.arange(40000, 40060, dtype=np.uint16)
    mask = np.zeros(768 * 72, np.uint8)
    mask[b.edges] = 1
    raw = [[a, b], [a], [a]]
    samples = [
        Sample(i, i / 5, row, np.packbits(mask if i < 2 else mask * 0)) for i, row in enumerate(raw)
    ]
    obs = complete_rows(samples, raw)
    assert obs[0].key == obs[1].key != obs[2].key
    events = infer_events(
        RoiRole.MAIN, samples, raw, 5, 0, 0.6, observations=obs, path=[o.key for o in obs]
    )
    assert [len(e.readings) for e in events] == [1, 1]


def test_bursts_cannot_outvote_a_verified_margin():
    for count in (3, 15, 60):
        assert transcript([("am here", 0.99)] * count, "I am here", 0.98, True)[0] == "I am here"


def test_alternating_layouts_and_unequal_columns():
    samples = []
    for i in range(12):
        a = reading(str(i // 2) + " hello there", 0.5 if i < 6 else 0.72, 0.5, 0.23)
        samples.append(
            Sample(i, i / 5, [reading("tag", 0.25, 0.5), a, reading("bug", 0.95, 0.5, 0.04)])
        )
    rows = dialogue_rows(samples, RoiRole.MAIN, 5, True, 3)
    assert rows == [[s.readings[1]] for s in samples]


def test_recovery_of_contaminated_crop_requires_persistent_core():
    from subtitle_ocr.core.candidates import Layout, _recover_expansions

    samples = []
    for i in range(3):
        word = reading("noisy", 0.44, 0.4, 0.22) if i == 1 else reading("X", 0.5, 0.4)
        word.edges = np.arange(i * 5, i * 5 + 40)
        samples.append(Sample(i, 0.2 * i, [word, reading("companion", 0.5, 0.8)]))
    fixed = {s.readings[1] for s in samples}
    bad = samples[1].readings[0]

    def recover():
        return _recover_expansions(samples, Layout("cx", 0.5, 0.1, 200), fixed, set())

    assert recover()[bad].inferred and recover()[bad].text == "X"
    bad.edges += 100
    assert not recover()
    bad.edges -= 100
    samples[1].readings[1].text = "changed"
    assert not recover()


def test_mixed_time_axis_and_single_row_switch():
    from subtitle_ocr.core.timeline import solve

    a, b = evidence("10:00", "Start"), evidence("10:00", "Stop")
    times = [0.1, 0.3, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.1]
    obs = [a if t < 0.6 else b for t in times]
    path = solve(obs, times, 0, 1.2, [a.key] * len(times))
    assert path.states == [o.key for o in obs]
    assert all(m >= 0 for m in path.margins)
    assert all(alt != state for alt, state in zip(path.alternatives, path.states))


@pytest.mark.parametrize("hz", [5, 10])
def test_low_rate_source_does_not_multiply_exposures(monkeypatch, tmp_path, hz):
    from subtitle_ocr.core import adaptive
    from subtitle_ocr.models import VideoMeta

    role = RoiRole.MAIN
    meta = VideoMeta(tmp_path / "video.mp4", 200, 100, 3.0, 2.0)

    def frames(path, rects, rate, *args, **kwargs):
        assert rate == meta.fps
        for i in range(6):
            yield i, i / rate, {role: None}

    def detect(*args, frames, stats, reuse):
        assert not reuse
        return {role: [Sample(i, t, []) for i, t, _ in frames(None)]}

    monkeypatch.setattr(adaptive, "stream_roi_frames_sharded", frames)
    monkeypatch.setattr(adaptive.scan, "detect_samples", detect)
    stats = adaptive.ScanStats()
    result = adaptive.scan_video(
        None,
        tmp_path,
        meta.path,
        meta,
        {role: (0, 0, 200, 100)},
        OcrSettings(sample_fps=hz),
        0,
        2,
        None,
        None,
        None,
        stats,
    )
    assert stats.primary == 6 and stats.supplemental == 0
    assert [s.timestamp_sec for s in result[role].samples] == [i / 3 for i in range(6)]


def test_refinement_adds_only_missing_ticks_without_diluting_short_cue():
    from subtitle_ocr.core import adaptive

    role = RoiRole.MAIN
    samples = [
        Sample(i, 2.3 + i / 10, [reading("Yes", 0.5, 0.5)] if i == 3 else [])
        for i in [0, 1, 3, 5, 7, 9]
    ]
    settings = OcrSettings()
    primary = adaptive.estimate(samples, role, settings, 12, 2.3, 3.3)
    targets = adaptive.requests(primary, 2.3, 3.3, 10, adaptive.ScanStats())
    assert {2, 4} <= targets <= {2, 4, 6, 8}
    new = [Sample(i, 2.3 + i / 10, []) for i in targets]
    all_samples = sorted(samples + new, key=lambda s: s.timestamp_sec)
    refined = adaptive.estimate(all_samples, role, settings, 12, 2.3, 3.3, primary)
    assert [s.frame_idx for s, state in zip(all_samples, refined.path.states) if state] == [3]


def test_trace_replays_primary_detection_and_probe_without_video(tmp_path, monkeypatch):
    import gzip
    from pathlib import Path
    from types import SimpleNamespace

    from subtitle_ocr.core import adaptive

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from replay_ocr import Trace, replay, review_counts

    role = RoiRole.MAIN
    path = tmp_path / "sample.gz"
    settings = OcrSettings(sample_fps=10, end_sec=1.0)
    samples = [
        Sample(i * 2, i / 10, [reading("Go", 0.5, 0.5)] if i == 4 else []) for i in range(10)
    ]
    base = adaptive.estimate(samples, role, settings, 1.0, 0, 1.0)
    with gzip.open(path, "wt", encoding="utf8") as stream:
        trace = Trace(
            stream, settings, SimpleNamespace(duration_sec=1, fps=24), NormalizedRect(0, 0, 1, 1)
        )
        trace("initial", role=role, estimate=base, triggers=[0, 4], target=20, ticks=[9])
        trace("resolved", role=role, estimate=base)
    stats = review_counts(path, ["test", 0, 1, 10, [[4, 5, "Go"]]])
    assert stats["resolved_correct"] == 1 and stats["reviewed"] == [0]
    report = replay(path)
    assert not report["common"]["events"]
    assert report["probes"]["samples"] == 7
    assert report["adaptive"]["events"] == report["full"]["events"]
    assert len(report["full"]["events"]) == 1


def test_selective_sampling_cannot_change_the_global_alignment(monkeypatch, tmp_path):
    from subtitle_ocr.core import adaptive
    from subtitle_ocr.models import VideoMeta

    role = RoiRole.MAIN
    meta = VideoMeta(tmp_path / "video.mp4", 200, 100, 30, 3.0)
    # Three centered lines of varying widths. Everything unusual selected
    # for another look contains a right-anchored overlay in the middle.
    initial = [
        Sample(2 * i, i / 10, [reading(str(i // 10), 0.5, 0.5, (0.18, 0.40, 0.60)[i // 10])])
        for i in range(30)
    ]
    extras = [
        Sample(2 * i + 1, i / 10 + 0.05, [reading(f"overlay number {i // 2}", 0.73, 0.5, 0.48)])
        for i in range(10, 20)
    ]
    passes = iter([initial, extras])
    monkeypatch.setattr(
        adaptive.scan, "detect_samples", lambda *args, **kwargs: {role: next(passes)}
    )
    monkeypatch.setattr(adaptive, "requests", lambda *args: {s.frame_idx for s in extras})
    result = adaptive.scan_video(
        None,
        tmp_path,
        meta.path,
        meta,
        {role: (0, 0, 200, 100)},
        OcrSettings(sample_fps=10),
        0,
        3,
        None,
        None,
        None,
        adaptive.ScanStats(),
    )
    assert result[role].profiles[0].axis == "cx"
    assert result[role].path.states[0] == ("0",)
    assert result[role].path.states[-1] == ("2",)


@pytest.mark.parametrize("hz", [5, 10])
def test_supplement_progress_uses_requested_rate_and_counts_actual_frames(monkeypatch, tmp_path, hz):
    from subtitle_ocr.core import adaptive
    from subtitle_ocr.models import VideoMeta

    role = RoiRole.MAIN
    meta = VideoMeta(tmp_path / "video.mp4", 200, 100, 30, 2.0)
    updates = []
    stats = adaptive.ScanStats()

    def stream(_path, _rects, rate, _ff, start, end, _duration, **kwargs):
        for i in range(round((end - start) * rate)):
            yield i, start + i / rate, {role: np.zeros((100, 200, 3), np.uint8)}

    def detect(*args, frames, **kwargs):
        samples = [Sample(k, t, []) for k, t, _ in frames(None)]
        # A fast decode may finish before the first progress poll.
        if not stats.requested:
            args[-1](0.0, "")
        return {role: samples}

    monkeypatch.setattr(adaptive.exposures, "index_video", lambda *args, **kwargs: None)
    monkeypatch.setattr(adaptive, "stream_roi_frames_sharded", stream)
    monkeypatch.setattr(adaptive.scan, "detect_samples", detect)
    monkeypatch.setattr(adaptive, "requests", lambda *args: {3, 5} if hz == 10 else {4, 6})
    adaptive.scan_video(
        None, tmp_path, meta.path, meta, {role: (0, 0, 200, 100)}, OcrSettings(sample_fps=hz),
        0, 2, None, None, lambda p, m: updates.append((p, m)), stats,
    )
    assert updates[0][1] == f"阶段 1/3：扫描字幕并初步识别文字（{hz} fps · 00:00:02 / 00:00:02）"
    assert updates[-2:] == [
        (0.55, f"阶段 1/3：复查疑难片段（{2 * hz} fps · 0/2 个采样点）"),
        (0.59, f"阶段 1/3：复查疑难片段（{2 * hz} fps · 2/2 个采样点）"),
    ]


def test_phase_difference_alone_requests_new_source_frames():
    from subtitle_ocr.core import adaptive

    role = RoiRole.MAIN
    dense = [
        Sample(2 * i, i / 10, [reading("Hi", 0.5, 0.5)] if 4 <= i <= 9 else []) for i in range(16)
    ]
    settings = OcrSettings(sample_fps=10)
    previous = adaptive.estimate(dense[1::2], role, settings, 2, 0, 1.6)
    primary = adaptive.estimate(dense, role, settings, 2, 0, 1.6, previous)
    stats = adaptive.ScanStats()
    ticks = adaptive.requests(primary, 0, 1.6, 20, stats)
    assert stats.reasons.get("phase")
    assert ticks and all(k % 2 for k in ticks)


def test_interleaved_shards_trigger_the_same_probes_per_role():
    from subtitle_ocr.core.adaptive import ScanStats, probe_intervals

    blank = np.zeros((48, 384, 3), np.uint8)
    marked = blank.copy()
    marked[10:30, 100:140:3] = 255

    def selected(order):
        frames = (
            (
                i,
                i / 10,
                {
                    RoiRole.MAIN: marked if i == 6 else blank,
                    RoiRole.TOP_NOTE: marked if i == 2 else blank,
                },
            )
            for i in order
        )
        stats = ScanStats()
        result = sorted((i, tuple(images)) for i, _, images in probe_intervals(frames, stats))
        assert stats.primary == 10 and stats.probes == 12
        return result

    sequential = selected(range(11))
    assert selected([6, 7, 0, 8, 1, 9, 2, 3, 4, 10, 5]) == sequential
    assert (6, (RoiRole.MAIN,)) in sequential and (2, (RoiRole.TOP_NOTE,)) in sequential


def test_cancel_stops_queued_supplement_seeks():
    import threading
    from subtitle_ocr.core.adaptive import ScanStats, _supplement

    stop = threading.Event()
    stats = ScanStats()

    def stream(*args):
        stop.set()
        yield 0, 0.0, {RoiRole.MAIN: None}

    list(_supplement(stream, {RoiRole.MAIN: {0, 100, 200}}, 10, 0, 30, stats, stop))
    assert stats.windows == 1


def test_a_missed_row_and_an_ocr_error_are_not_a_complete_replacement():
    from subtitle_ocr.core.timeline import _line_distance

    original = ("platformnumberfive", "five")
    partial = ("platformnumberfve",)
    other = ("noconnection",)
    assert _line_distance(partial, original) < _line_distance(other, original)
    assert _line_distance(original[::-1], original) >= _line_distance(other, original)
    assert _line_distance(("five",), original) < _line_distance(partial, original)
    for fps in (5, 10, 20):
        obs = [evidence(*original)] * fps + [evidence(*partial)] + [evidence(*original)] * fps
        assert all(k == original for k in infer_path(obs, fps))


def test_path_costs_compare_both_hypotheses_on_the_same_evidence():
    from subtitle_ocr.core.timeline import solve

    a, b = evidence("A"), evidence("B")
    obs = [a, a, b, b, a, a]
    result = solve(obs, [0.1, 0.3, 0.4, 0.5, 0.6, 0.7], 0, 0.8, [a.key] * len(obs))
    assert result.prior_cost is not None and result.cost < result.prior_cost
    assert result.states == [o.key for o in obs]
    assert (
        solve(obs, [0.1, 0.3, 0.4, 0.5, 0.6, 0.7], 0, 0.8, [("unobserved",)] * len(obs)).prior_cost
        is None
    )
