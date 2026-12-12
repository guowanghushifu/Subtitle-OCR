"""Unit tests for text similarity, consensus voting, segment merging, and SRT formatting."""

from __future__ import annotations

from pathlib import Path

from subtitle_ocr.core.srt import entries_to_srt, format_srt_timestamp, write_srt
from subtitle_ocr.core.text_merger import (
    FrameOcrSample,
    build_coarse_segments,
    merge_role_entries,
    pick_consensus_text,
    text_similarity,
)
from subtitle_ocr.models import RoiRole, SubtitleEntry


def test_srt_timestamp_carry_over_edge_cases() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(1.9999) == "00:00:02,000"
    assert format_srt_timestamp(3661.25) == "01:01:01,250"
    assert format_srt_timestamp(-1.5) == "00:00:00,000"


def test_similarity_and_consensus_voting() -> None:
    assert text_similarity("你好世界 Hello!", "你好世界Hello") == 1.0
    assert text_similarity("Subtitle OCR Test", "Subtitle 0CR Test") > 0.85
    assert text_similarity("完全不同", "Completely Different") < 0.2

    winner, conf = pick_consensus_text(
        [
            ("你好世界 Hello", 0.94),
            ("你好世界 Hello", 0.96),
            ("你好世果 Hello", 0.72),
            ("你好世界 Hello", 0.95),
        ]
    )
    assert winner == "你好世界 Hello"
    assert conf > 0.94


def test_coarse_segment_dropout_bridging_and_abutting() -> None:
    samples = [
        FrameOcrSample(0.0, "", 0.0),
        FrameOcrSample(0.33, "第一句台词", 0.95),
        FrameOcrSample(0.67, "", 0.0),  # 0.34s transient dropout -> bridged!
        FrameOcrSample(1.00, "第一句台词", 0.93),
        FrameOcrSample(1.33, "全新台词内容", 0.96),
        FrameOcrSample(1.67, "全新台词内容", 0.97),
        FrameOcrSample(2.00, "", 0.0),
    ]
    segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=samples,
        similarity_threshold=0.80,
        sample_fps=3.0,
        video_duration_sec=3.0,
    )
    assert len(segs) == 2
    assert segs[0].best_text_and_confidence()[0] == "第一句台词"
    assert segs[0].abut_next is True
    assert segs[1].best_text_and_confidence()[0] == "全新台词内容"
    assert segs[1].abut_prev is True


def test_merge_role_entries_and_utf8_srt_write(tmp_path: Path) -> None:
    main_entries = [
        SubtitleEntry(role=RoiRole.MAIN, start_sec=1.0, end_sec=3.0, text="主字幕一", confidence=0.95),
        SubtitleEntry(role=RoiRole.MAIN, start_sec=4.0, end_sec=6.0, text="Main Two", confidence=0.92),
    ]
    top_entries = [
        SubtitleEntry(role=RoiRole.TOP_NOTE, start_sec=1.0, end_sec=2.5, text="顶部注释", confidence=0.91),
    ]
    merged = merge_role_entries({RoiRole.MAIN: main_entries, RoiRole.TOP_NOTE: top_entries})
    assert [e.text for e in merged] == ["顶部注释", "主字幕一", "Main Two"]

    srt_text = entries_to_srt(merged)
    assert "00:00:01,000 --> 00:00:02,500\n顶部注释" in srt_text
    assert "00:00:01,000 --> 00:00:03,000\n主字幕一" in srt_text

    out_file = tmp_path / "out.srt"
    write_srt(merged, out_file)
    raw = out_file.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")  # UTF-8 without BOM
    assert raw.decode("utf-8") == srt_text


def test_pick_consensus_text_preserves_bilingual_multiline_and_rejects_single_frame_noise() -> None:
    bilingual_obs = [
        ("千万别吐\nWhatever you do, don't throw up.", 0.98),
        ("千万别吐\nWhatever you do, don't throw up.", 0.97),
        ("千万別吐\nWhatever you do, don't throw up.", 0.94),
        *[("Whatever you do, don't throw up.", 0.998) for _ in range(7)],
    ]
    winner, conf = pick_consensus_text(bilingual_obs)
    assert winner == "千万别吐\nWhatever you do, don't throw up."
    assert conf >= 0.97

    stray_single = [
        *[("都给我坚持住", 0.999) for _ in range(9)],
        ("中国消防救援\n都给我坚持住", 0.99),
    ]
    winner2, _ = pick_consensus_text(stray_single)
    assert winner2 == "都给我坚持住"

    disjoint_noise = [
        *[("第一句", 0.99) for _ in range(8)],
        ("杂字A\n第一句", 0.95),
        ("杂字B\n第一句", 0.95),
    ]
    winner3, _ = pick_consensus_text(disjoint_noise)
    assert winner3 == "第一句"
