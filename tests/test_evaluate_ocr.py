"""A gain elsewhere must not hide a lost cue or duplicate detection."""

from pathlib import Path

import pytest


def test_score_short_cues_exactly_and_report_each_preset_change(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.evaluate_ocr import compare_presets, evaluate

    truth = [[0, 3, "走"], [3, 33, "I'll go."], [33, 60, "Here."]]
    five = [[3, 33, "I'll go."], [33, 60, "Here."]]
    ten = [[0, 3, "走"], [3, 33, "Ill go."], [33, 48, "Here."], [48, 60, "Here."]]
    report = []
    for hz, rows in ((5, five), (10, ten)):
        matches, errors = evaluate(truth, rows, 30)
        report.append({"clip": 4, "hz": hz, "matches": matches, "errors": errors})
    assert report[0]["errors"] == [["missing", 0, "走"]]
    assert report[1]["matches"][0]["short"]
    assert report[1]["errors"] == [["text", 1, "I'll go.", "Ill go."], ["extra", ten[-1]]]
    assert compare_presets(report) == {
        "lost_exact": [(4, 1)],
        "gained_exact": [(4, 0)],
        "additional_extras": [(4, 1)],
    }
    with pytest.raises(ValueError):
        compare_presets(report[::-1])


def test_overlaps_separate_split_merge_and_background(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.evaluate_ocr import content_metrics, evaluate

    truth = [[0, 30, "A!\na"], [30, 60, "B"], [60, 90, "C"]]
    results = [[0, 20, "A"], [20, 30, "A"], [30, 90, "B"], [92, 100, "D"]]
    matches, _ = evaluate(truth, results, 30)
    assert content_metrics(truth, results, matches) == {
        "unique_exact": 0,
        "splits": 1,
        "merges": 1,
        "independent_extras": 1,
        "fewer_lines": 1,
        "punctuation_mismatch": 1,
    }


def test_unique_content_excludes_duplicates_and_keeps_real_repetitions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.evaluate_ocr import content_metrics, evaluate

    truth = [[0, 30, "A"], [40, 70, "A"], [70, 100, "B"]]
    results = [[1, 21, "A"], [21, 30, "A"], [39, 68, "A"], [72, 99, "B"]]
    matches, _ = evaluate(truth, results, 30)
    assert all(m["exact"] for m in matches)
    assert content_metrics(truth, results, matches)["unique_exact"] == 2


@pytest.mark.parametrize(
    "hz,source_fps,clock,expected",
    [
        (5, 25, "grid", [1, 3, 5, 7]),
        (10, 25, "grid", [2, 6]),
        (10, 8, "packet_pts:v0:1/1000:0", [2, 6]),
        (5, 8, "grid", list(range(8))),
    ],
)
def test_replay_refits_only_the_production_layout_samples(
    tmp_path, monkeypatch, hz, source_fps, clock, expected
):
    import gzip
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.replay_ocr import Trace, replay_layers
    from subtitle_ocr.core import candidates
    from subtitle_ocr.models import NormalizedRect, OcrSettings, RoiRole

    trace = tmp_path / "trace.jsonl.gz"
    with gzip.open(trace, "wt", encoding="utf8") as stream:
        writer = Trace(
            stream,
            OcrSettings(sample_fps=hz),
            SimpleNamespace(duration_sec=1, fps=source_fps),
            NormalizedRect(0, 0, 1, 1),
        )
        writer.write("initial", role=RoiRole.MAIN, time_source=clock)
        writer.write("resolved", role=RoiRole.MAIN, profiles=[])
        for i in range(8):
            writer.write(
                "sample",
                role=RoiRole.MAIN,
                pass_name="resolved",
                sample=dict(frame_idx=i, timestamp_sec=i / (2 * hz), readings=[], screen=None),
                observed="",
            )
    fitted = []

    def record_fit(samples):
        fitted.append([s.frame_idx for s in samples])
        return ()

    monkeypatch.setattr(candidates, "learn_profiles", record_fit)
    frozen = replay_layers(trace)
    assert not fitted
    assert frozen == replay_layers(trace, refit=True)
    assert frozen["samples"] == 8 and not frozen["changes"]
    assert fitted == [expected]
