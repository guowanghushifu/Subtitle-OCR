"""Unit tests for text similarity, boundary matching, and SRT formatting."""

from __future__ import annotations

from pathlib import Path

import pytest

from subtitle_ocr.core.srt import (
    entries_to_srt,
    format_srt_timestamp,
    parse_srt,
    parse_srt_timestamp,
    read_srt,
    write_srt,
)
from subtitle_ocr.core.text_merger import (
    fold_cjk_variants_for_compare,
    is_strict_line_superset,
    matches_boundary_text,
    merge_role_entries,
    normalize_for_compare,
    text_similarity,
)
from subtitle_ocr.models import RoiRole, SubtitleEntry


def test_srt_timestamp_carry_over_edge_cases() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(1.9999) == "00:00:02,000"
    assert format_srt_timestamp(3661.25) == "01:01:01,250"
    assert format_srt_timestamp(-1.5) == "00:00:00,000"


def test_text_similarity() -> None:
    assert text_similarity("你好世界 Hello!", "你好世界Hello") == 1.0
    assert text_similarity("Subtitle OCR Test", "Subtitle 0CR Test") > 0.85
    assert text_similarity("完全不同", "Completely Different") < 0.2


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


def test_line_superset_protections_and_boundary_matching() -> None:
    assert is_strict_line_superset("...\nHello", "...") is False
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


def test_parse_srt_timestamp_valid_and_invalid() -> None:
    assert parse_srt_timestamp("00:00:00,000") == 0.0
    assert parse_srt_timestamp("01:02:03,450") == 3723.45
    assert parse_srt_timestamp("00:01:02.5") == 62.5
    assert parse_srt_timestamp("00:01:02.05") == 62.05
    assert parse_srt_timestamp("120:59:59,999") == 120 * 3600 + 59 * 60 + 59.999

    for bad in ("00:60:00,000", "00:00:60,000", "invalid", "01:02:03", "-00:00:01,000"):
        with pytest.raises(ValueError):
            parse_srt_timestamp(bad)


def test_parse_srt_roles_an8_stripping_and_roundtrip() -> None:
    srt_text = (
        "1\n"
        "00:00:01,000 --> 00:00:03,000\n"
        "普通主字幕\n"
        "Main subtitle\n\n"
        "2\n"
        "00:00:01,500 --> 00:00:02,800\n"
        "{\\an8}顶部注释第一行\n"
        "顶部注释第二行\n\n"
        "3\n"
        "00:00:04,000 --> 00:00:05,500\n"
        "{\\an8}第一行带标记\n"
        "{\\an8}第二行带标记\n\n"
        "4\n"
        "00:00:06,000 --> 00:00:07,000\n"
        "{\\an8}\n"
        "独立标记后的注释\n\n"
        "5\n"
        "00:00:08,000 --> 00:00:09,000\n"
        "{\\AN8}大小写兼容\n\n"
        "6\n"
        "00:00:10,000 --> 00:00:11,000\n"
        "{\\an8}   \n\n"
        "7\n"
        "00:00:12,000 --> 00:00:13,000\n"
        "{\\an2}其他位置标记仍为主字幕\n"
    )
    parsed = parse_srt(srt_text)
    assert len(parsed) == 6
    assert all(entry.confidence is None for entry in parsed)

    assert parsed[0].role == RoiRole.MAIN
    assert parsed[0].text == "普通主字幕\nMain subtitle"
    assert parsed[1].role == RoiRole.TOP_NOTE
    assert parsed[1].text == "顶部注释第一行\n顶部注释第二行"
    assert parsed[2].role == RoiRole.TOP_NOTE
    assert parsed[2].text == "第一行带标记\n第二行带标记"
    assert parsed[3].role == RoiRole.TOP_NOTE
    assert parsed[3].text == "独立标记后的注释"
    assert parsed[4].role == RoiRole.TOP_NOTE
    assert parsed[4].text == "大小写兼容"
    assert parsed[5].role == RoiRole.MAIN
    assert parsed[5].text == "{\\an2}其他位置标记仍为主字幕"

    canonical_entries = [
        SubtitleEntry(RoiRole.MAIN, 1.0, 3.0, "普通主字幕\nMain subtitle", 0.98),
        SubtitleEntry(RoiRole.TOP_NOTE, 1.0, 2.5, "注释第一行\n注释第二行", 0.95),
        SubtitleEntry(RoiRole.TOP_NOTE, 4.0, 6.0, "同起止注释在主字幕后", 0.96),
        SubtitleEntry(RoiRole.MAIN, 4.0, 6.0, "下一句主字幕", 0.97),
    ]
    exported_once = entries_to_srt(canonical_entries)
    reparsed = parse_srt(exported_once)
    assert [(e.role, e.start_sec, e.end_sec, e.text) for e in reparsed] == [
        (RoiRole.TOP_NOTE, 1.0, 2.5, "注释第一行\n注释第二行"),
        (RoiRole.MAIN, 1.0, 3.0, "普通主字幕\nMain subtitle"),
        (RoiRole.MAIN, 4.0, 6.0, "下一句主字幕"),
        (RoiRole.TOP_NOTE, 4.0, 6.0, "同起止注释在主字幕后"),
    ]
    assert entries_to_srt(reparsed) == exported_once


def test_parse_srt_malformed_edge_cases_and_sorting() -> None:
    malformed = (
        "\ufeff"
        "1\r\n"
        "00:00:05,000 --> 00:00:06,000\r\n"
        "{\\an8}晚出现但排在后面\r\n"
        "\r\n"
        "00:00:01.5 --> 00:00:02.50 X1:10 Y1:20\r\n"
        "2\r\n"
        "\r\n"
        "2\r\n"
        "00:00:03,000 --> 00:00:04,000\r\n"
        "缺少空行分隔第一句\r\n"
        "3\r\n"
        "00:00:04,000 --> 00:00:04,500\r\n"
        "缺少空行分隔第二句\r\n"
        "\r\n"
        "4\r\n"
        "00:00:02,000 --> 00:00:02,000\r\n"
        "零时长应忽略\r\n"
        "\r\n"
        "5\r\n"
        "00:65:00,000 --> 00:65:02,000\r\n"
        "非法分钟应忽略\r\n"
        "\r\n"
        "6\r\n"
        "00:00:01,500 --> 00:00:02,500\r\n"
        "{\\an8}同时间轴注释在主字幕之后\r\n"
    )
    parsed = parse_srt(malformed)
    assert [(e.role, e.start_sec, e.end_sec, e.text) for e in parsed] == [
        (RoiRole.MAIN, 1.5, 2.5, "2"),
        (RoiRole.TOP_NOTE, 1.5, 2.5, "同时间轴注释在主字幕之后"),
        (RoiRole.MAIN, 3.0, 4.0, "缺少空行分隔第一句"),
        (RoiRole.MAIN, 4.0, 4.5, "缺少空行分隔第二句"),
        (RoiRole.TOP_NOTE, 5.0, 6.0, "晚出现但排在后面"),
    ]
    assert parse_srt("   \n\n  ") == []


def test_read_srt_encodings_and_invalid_bytes(tmp_path: Path) -> None:
    sample = "1\n00:00:01,000 --> 00:00:02,500\n中文字幕测试\n\n2\n00:00:03,000 --> 00:00:04,000\n{\\an8}顶部注释\n"

    p_utf8 = tmp_path / "utf8.srt"
    p_utf8.write_bytes(sample.encode("utf-8"))
    assert len(read_srt(p_utf8)) == 2

    p_bom = tmp_path / "utf8_bom.srt"
    p_bom.write_bytes(sample.encode("utf-8-sig"))
    assert len(read_srt(p_bom)) == 2

    p_utf16_le = tmp_path / "utf16le.srt"
    p_utf16_le.write_bytes(sample.encode("utf-16"))
    assert [e.role for e in read_srt(p_utf16_le)] == [RoiRole.MAIN, RoiRole.TOP_NOTE]

    p_utf16_be = tmp_path / "utf16be.srt"
    p_utf16_be.write_bytes(b"\xfe\xff" + sample.encode("utf-16-be"))
    assert [e.text for e in read_srt(p_utf16_be)] == ["中文字幕测试", "顶部注释"]

    p_gb = tmp_path / "gb18030.srt"
    p_gb.write_bytes(sample.encode("gb18030"))
    assert [e.text for e in read_srt(p_gb)] == ["中文字幕测试", "顶部注释"]

    p_bad = tmp_path / "corrupt.srt"
    p_bad.write_bytes(b"\xff\xfe\x00\xd8")
    with pytest.raises(ValueError, match="编码"):
        read_srt(p_bad)
