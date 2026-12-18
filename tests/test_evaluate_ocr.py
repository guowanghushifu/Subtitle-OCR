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
        "splits": 1,
        "merges": 1,
        "independent_extras": 1,
        "fewer_lines": 1,
        "punctuation_mismatch": 1,
    }
