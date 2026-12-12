"""Unit tests for text similarity, consensus voting, segment merging, and SRT formatting."""

from __future__ import annotations

from pathlib import Path

from subtitle_ocr.core.srt import entries_to_srt, format_srt_timestamp, write_srt
from subtitle_ocr.core.text_merger import (
    FrameOcrSample,
    build_coarse_segments,
    consolidate_final_entries,
    fold_cjk_variants_for_compare,
    is_cross_script_line_superset,
    is_strict_line_superset,
    matches_boundary_text,
    merge_role_entries,
    normalize_for_compare,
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
    assert "00:00:01,000 --> 00:00:02,500\n{\\an8}顶部注释" in srt_text
    assert "00:00:01,000 --> 00:00:03,000\n主字幕一" in srt_text
    assert "{\\an8}主字幕一" not in srt_text
    assert top_entries[0].text == "顶部注释"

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


def test_coarse_segments_merge_bilingual_line_dropouts_tail_head_mid_and_noise() -> None:
    bi = "不是这个词\nThat's not the line."
    cn = "不是这个词"

    # 1) Tail dropout: 4x bilingual -> 2x CN-only -> blank
    tail_samples = [
        FrameOcrSample(0.1, "", 0.0),
        FrameOcrSample(0.3, bi, 1.0),
        FrameOcrSample(0.5, bi, 1.0),
        FrameOcrSample(0.7, bi, 1.0),
        FrameOcrSample(0.9, bi, 1.0),
        FrameOcrSample(1.1, cn, 1.0),
        FrameOcrSample(1.3, cn, 1.0),
        FrameOcrSample(1.5, "", 0.0),
    ]
    tail_segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=tail_samples,
        similarity_threshold=0.90,
        sample_fps=5.0,
        video_duration_sec=2.0,
    )
    assert len(tail_segs) == 1
    assert tail_segs[0].best_text_and_confidence()[0] == bi
    assert abs(tail_segs[0].first_seen_t - 0.3) < 1e-6
    assert abs(tail_segs[0].last_seen_t - 1.3) < 1e-6
    assert tail_segs[0].abut_next is False

    # 2) Head dropout: 2x CN-only -> 4x bilingual
    head_samples = [
        FrameOcrSample(0.1, "", 0.0),
        FrameOcrSample(0.3, cn, 1.0),
        FrameOcrSample(0.5, cn, 1.0),
        FrameOcrSample(0.7, bi, 1.0),
        FrameOcrSample(0.9, bi, 1.0),
        FrameOcrSample(1.1, bi, 1.0),
        FrameOcrSample(1.3, bi, 1.0),
        FrameOcrSample(1.5, "", 0.0),
    ]
    head_segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=head_samples,
        similarity_threshold=0.90,
        sample_fps=5.0,
        video_duration_sec=2.0,
    )
    assert len(head_segs) == 1
    assert head_segs[0].best_text_and_confidence()[0] == bi
    assert abs(head_segs[0].first_seen_t - 0.3) < 1e-6
    assert abs(head_segs[0].last_seen_t - 1.3) < 1e-6

    # 3) Mid-cue long bilingual dropout sandwich: 2x bilingual -> 10x CN-only -> 2x bilingual
    mid_samples = [FrameOcrSample(0.1, "", 0.0)]
    t = 0.3
    for txt in ([bi] * 2 + [cn] * 10 + [bi] * 2):
        mid_samples.append(FrameOcrSample(round(t, 3), txt, 1.0))
        t += 0.2
    mid_samples.append(FrameOcrSample(round(t, 3), "", 0.0))
    mid_segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=mid_samples,
        similarity_threshold=0.90,
        sample_fps=5.0,
        video_duration_sec=4.0,
    )
    assert len(mid_segs) == 1
    assert mid_segs[0].best_text_and_confidence()[0] == bi

    # 4) Single-frame stray noise superset must NOT become the consensus text
    noise_samples = [
        FrameOcrSample(0.1, "", 0.0),
        *[FrameOcrSample(round(0.3 + 0.2 * k, 3), "都给我坚持住", 0.99) for k in range(4)],
        FrameOcrSample(1.1, "中国消防救援\n都给我坚持住", 0.99),
        *[FrameOcrSample(round(1.3 + 0.2 * k, 3), "都给我坚持住", 0.99) for k in range(4)],
        FrameOcrSample(2.1, "", 0.0),
    ]
    noise_segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=noise_samples,
        similarity_threshold=0.90,
        sample_fps=5.0,
        video_duration_sec=2.5,
    )
    assert len(noise_segs) == 1
    assert noise_segs[0].best_text_and_confidence()[0] == "都给我坚持住"


def test_line_superset_protections_and_boundary_matching() -> None:
    # 1) Long persistent single-line watermark/cue + brief subtitle must NOT merge
    wm_samples = [
        *[FrameOcrSample(round(0.1 + 0.2 * k, 3), "IQ", 0.99) for k in range(50)],
        *[FrameOcrSample(round(10.1 + 0.2 * k, 3), "IQ\n你好", 0.99) for k in range(10)],
    ]
    wm_segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=wm_samples,
        similarity_threshold=0.90,
        sample_fps=5.0,
        video_duration_sec=13.0,
    )
    assert len(wm_segs) == 2

    # 2) Long same-script progressive dual-speaker cue (2.0s + 2.0s) must NOT merge
    prog_samples = [
        *[FrameOcrSample(round(0.1 + 0.2 * k, 3), "好了", 0.99) for k in range(10)],
        *[FrameOcrSample(round(2.1 + 0.2 * k, 3), "好了\n我们走吧", 0.99) for k in range(10)],
    ]
    prog_segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=prog_samples,
        similarity_threshold=0.90,
        sample_fps=5.0,
        video_duration_sec=5.0,
    )
    assert len(prog_segs) == 2

    # 3) Same-script cues separated by a brief blank gap must NOT merge
    gap_samples = [
        FrameOcrSample(0.1, "好的", 0.99),
        FrameOcrSample(0.3, "好的", 0.99),
        FrameOcrSample(0.5, "", 0.0),
        FrameOcrSample(0.7, "好的\n我们走吧", 0.99),
        FrameOcrSample(0.9, "好的\n我们走吧", 0.99),
    ]
    gap_segs = build_coarse_segments(
        role=RoiRole.MAIN,
        samples=gap_samples,
        similarity_threshold=0.90,
        sample_fps=5.0,
        video_duration_sec=1.5,
    )
    assert len(gap_segs) == 2

    # 4) Punctuation-only line must NOT qualify as strict line superset
    assert is_strict_line_superset("...\nHello", "...") is False
    assert is_cross_script_line_superset("不是这个词\nThat's not the line.", "不是这个词") is True
    assert is_cross_script_line_superset("他是CEO\nHe is the CEO.", "他是CEO") is True
    assert is_cross_script_line_superset("七十八\n78?", "七十八") is True
    assert is_cross_script_line_superset("好了\n我们走吧", "好了") is False

    # 5) Stage 2 boundary matcher
    assert matches_boundary_text("不是这个词", "不是这个词\nThat's not the line.", 0.90) is True
    assert matches_boundary_text("", "不是这个词\nThat's not the line.", 0.90) is False
    assert (
        matches_boundary_text(
            "不是这个词",
            "下一句\nNext.",
            0.90,
            neighbor_text="不是这个词\nThat's not the line.",
        )
        is False
    )
    assert (
        matches_boundary_text(
            "下一句",
            "下一句\nNext.",
            0.90,
            neighbor_text="不是这个词\nThat's not the line.",
        )
        is True
    )
    assert (
        matches_boundary_text(
            "天意",
            "天意\nTianyi!",
            0.90,
            neighbor_text="天意\nFate.",
        )
        is False
    )
    assert (
        matches_boundary_text(
            "天意\nTianyi!",
            "天意\nTianyi!",
            0.90,
            neighbor_text="天意\nFate.",
        )
        is True
    )
    assert (
        matches_boundary_text(
            "好的",
            "好的\n我们走吧",
            0.90,
            neighbor_text="好的",
        )
        is False
    )
    assert (
        matches_boundary_text(
            "好的\n我们走吧",
            "好的\n我们走吧",
            0.90,
            neighbor_text="好的",
        )
        is True
    )


def test_cjk_variant_folding_for_compare_only() -> None:
    # Required Traditional + Japanese Shinjitai variants fold cleanly for comparison
    src_trad = "減別麼這說國學體氣"
    src_shinjitai = "駅塩黒変読楽対実"
    assert fold_cjk_variants_for_compare(src_trad) == "减别么这说国学体气"
    assert fold_cjk_variants_for_compare(src_shinjitai) == "驿盐黑变读乐对实"

    # Default text_similarity remains strict (backward compatible)
    assert text_similarity("哪个是减盐的酱油啊", "哪个是減盐的酱油啊") < 0.90
    assert text_similarity("哪个是减盐的酱油啊", "哪个是減盐的酱油啊", fold_cjk_variants=True) == 1.0
    assert normalize_for_compare("駅で黒の電車！", fold_cjk_variants=False) == "駅で黒の電車"
    assert normalize_for_compare("駅で黒の電車！", fold_cjk_variants=True) == "驿で黑の电车"


def test_consolidate_final_entries_bridges_gaps_and_preserves_distinct_cues() -> None:
    entries = [
        # 1) 160ms post-filter gap with 1-char variant jitter -> merges & keeps higher-conf text
        SubtitleEntry(RoiRole.MAIN, 1.00, 2.00, "哪个是减盐的酱油啊", 0.97),
        SubtitleEntry(RoiRole.TOP_NOTE, 1.10, 2.80, "TOP", 0.95),
        SubtitleEntry(RoiRole.MAIN, 2.16, 2.80, "哪个是減盐的酱油啊", 0.91),
        # 2) Genuine separated repetition (gap = 0.60 > 0.35) -> must NOT merge
        SubtitleEntry(RoiRole.MAIN, 3.40, 4.00, "哪个是减盐的酱油啊", 0.96),
        # 3) Distinct adjacent cue -> must NOT merge
        SubtitleEntry(RoiRole.MAIN, 4.10, 5.20, "完全不同的下一句台词", 0.98),
        # 4) Japanese Shinjitai preserved unmutated when higher confidence
        SubtitleEntry(RoiRole.MAIN, 6.00, 7.00, "これは黒の電車です", 0.96),
        SubtitleEntry(RoiRole.MAIN, 7.12, 8.00, "これは黑の電車です", 0.89),
        # 5) Cross-script bilingual superset across 200ms occlusion -> merges
        SubtitleEntry(RoiRole.MAIN, 9.00, 10.50, "千万别吐\nWhatever you do", 0.94),
        SubtitleEntry(RoiRole.MAIN, 10.70, 11.40, "Whatever you do", 0.98),
        # 6) Long sustained same-script progressive dual-speaker cue (2.0s + 2.0s) -> must NOT merge
        SubtitleEntry(RoiRole.MAIN, 12.00, 14.00, "好了", 0.98),
        SubtitleEntry(RoiRole.MAIN, 14.00, 16.00, "好了\n我们走吧", 0.97),
    ]

    out = consolidate_final_entries(entries, similarity_threshold=0.90, max_gap_sec=0.35)
    main_out = [e for e in out if e.role == RoiRole.MAIN]
    top_out = [e for e in out if e.role == RoiRole.TOP_NOTE]

    assert len(top_out) == 1
    assert top_out[0].text == "TOP"

    assert len(main_out) == 7
    assert (main_out[0].start_sec, main_out[0].end_sec, main_out[0].text) == (
        1.00,
        2.80,
        "哪个是减盐的酱油啊",
    )
    assert main_out[1].start_sec == 3.40 and main_out[1].text == "哪个是减盐的酱油啊"
    assert main_out[2].text == "完全不同的下一句台词"
    assert (main_out[3].start_sec, main_out[3].end_sec, main_out[3].text) == (
        6.00,
        8.00,
        "これは黒の電車です",
    )
    assert (main_out[4].start_sec, main_out[4].end_sec, main_out[4].text) == (
        9.00,
        11.40,
        "千万别吐\nWhatever you do",
    )
    assert main_out[5].text == "好了"
    assert main_out[6].text == "好了\n我们走吧"

    # 7) Longer text wins over truncated variant across brief gap; brief same-script tail occlusion merges
    longer_entries = [
        SubtitleEntry(RoiRole.MAIN, 1.00, 2.00, "哪个是减盐的酱油", 0.98),
        SubtitleEntry(RoiRole.MAIN, 2.15, 2.90, "哪个是减盐的酱油啊", 0.95),
        SubtitleEntry(RoiRole.MAIN, 4.00, 5.50, "第一行\n第二行", 0.96),
        SubtitleEntry(RoiRole.MAIN, 5.65, 6.05, "第一行", 0.94),
    ]
    longer_out = consolidate_final_entries(longer_entries, similarity_threshold=0.85, max_gap_sec=0.35)
    assert len(longer_out) == 2
    assert (longer_out[0].start_sec, longer_out[0].end_sec, longer_out[0].text) == (
        1.00,
        2.90,
        "哪个是减盐的酱油啊",
    )
    assert (longer_out[1].start_sec, longer_out[1].end_sec, longer_out[1].text) == (
        4.00,
        6.05,
        "第一行\n第二行",
    )

    # 8) High-confidence sustained cues differing by a numeral must NOT re-merge; low-conf/short noise still merges
    numeric_entries = [
        SubtitleEntry(RoiRole.MAIN, 1.00, 2.00, "第1次警告，不要再让我看到你", 0.99),
        SubtitleEntry(RoiRole.MAIN, 2.00, 3.00, "第2次警告，不要再让我看到你", 0.99),
        SubtitleEntry(RoiRole.MAIN, 4.00, 5.00, "我七十一\nI'm 71.", 0.99),
        SubtitleEntry(RoiRole.MAIN, 5.10, 6.20, "我七十五\nI'm 75.", 0.99),
    ]
    numeric_out = consolidate_final_entries(numeric_entries, similarity_threshold=0.90, max_gap_sec=0.35)
    assert [e.text for e in numeric_out] == [
        "第1次警告，不要再让我看到你",
        "第2次警告，不要再让我看到你",
        "我七十一\nI'm 71.",
        "我七十五\nI'm 75.",
    ]

    low_conf_jitter = [
        SubtitleEntry(RoiRole.MAIN, 1.00, 2.00, "第1次警告，不要再让我看到你", 0.99),
        SubtitleEntry(RoiRole.MAIN, 2.05, 2.35, "第2次警告，不要再让我看到你", 0.88),
    ]
    jitter_out = consolidate_final_entries(low_conf_jitter, similarity_threshold=0.90, max_gap_sec=0.35)
    assert len(jitter_out) == 1
    assert jitter_out[0].text == "第1次警告，不要再让我看到你"


def test_srt_top_note_an8_tag_edge_cases() -> None:
    entries = [
        SubtitleEntry(RoiRole.TOP_NOTE, 1.0, 2.0, "注释第一行\n注释第二行", 0.95),
        SubtitleEntry(RoiRole.TOP_NOTE, 3.0, 4.0, "{\\an8}已有位置标记", 0.94),
        SubtitleEntry(RoiRole.MAIN, 1.2, 2.5, "主字幕中文\nMain English", 0.98),
    ]
    srt_text = entries_to_srt(entries)
    assert "00:00:01,000 --> 00:00:02,000\n{\\an8}注释第一行\n注释第二行" in srt_text
    assert "00:00:03,000 --> 00:00:04,000\n{\\an8}已有位置标记" in srt_text
    assert "{\\an8}{\\an8}" not in srt_text
    assert "00:00:01,200 --> 00:00:02,500\n主字幕中文\nMain English" in srt_text
    assert "{\\an8}主字幕中文" not in srt_text
    # Original entry text objects stay unmutated for UI display/editing.
    assert entries[0].text == "注释第一行\n注释第二行"
