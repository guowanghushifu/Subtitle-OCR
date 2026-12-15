"""Contracts for the observation, sequence, and readout layers of V3."""

import subprocess

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core import OcrEngine, SubtitleOcrPipeline, find_ffmpeg
from subtitle_ocr.core.candidates import dialogue_rows
from subtitle_ocr.core.ffmpeg import stream_roi_frames_sharded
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
    assert not pipe.run(video, roi, OcrSettings(sample_fps=5))
    (entry,) = pipe.run(video, roi, OcrSettings(sample_fps=10))
    assert entry.text == "GO"
    assert entry.start_sec == pytest.approx(0.16, abs=0.041)
    assert entry.end_sec == pytest.approx(0.28, abs=0.041)


def reading(text, center, y, width=0.1):
    from subtitle_ocr.core.box_filter import build_det_box, extract_box_visual_stats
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
