"""UTF-8 SRT timestamp formatting, parsing, and atomic file I/O."""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import count
from pathlib import Path

from ..file_io import write_text_atomic
from ..models import RoiRole, SubtitleEntry

TOP_NOTE_SRT_POSITION_TAG = r"{\an8}"

_ROLE_SORT_ORDER: dict[RoiRole, int] = {
    RoiRole.MAIN: 0,
    RoiRole.TOP_NOTE: 1,
}

_SRT_TIMESTAMP_RE = re.compile(
    r"^\s*(?P<h>\d+):(?P<m>\d{1,2}):(?P<s>\d{1,2})[,\.](?P<ms>\d{1,3})\s*$"
)
_SRT_TIME_RANGE_RE = re.compile(
    r"^\s*(?P<start>\d+:\d{1,2}:\d{1,2}[,\.]\d{1,3})\s*-->\s*"
    r"(?P<end>\d+:\d{1,2}:\d{1,2}[,\.]\d{1,3})(?:\s+.*)?$"
)
_AN8_TAG_RE = re.compile(r"\{\\an8\}", re.IGNORECASE)


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS,mmm`` with safe millisecond rounding carry-over."""
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def parse_srt_timestamp(timestamp: str) -> float:
    """Parse an SRT timestamp (``HH:MM:SS,mmm`` or ``HH:MM:SS.mmm``) into seconds."""
    match = _SRT_TIMESTAMP_RE.match(timestamp)
    if match is None:
        raise ValueError(f"无效的 SRT 时间戳: {timestamp!r}")
    hour = int(match.group("h"))
    minute = int(match.group("m"))
    sec = int(match.group("s"))
    if minute >= 60 or sec >= 60:
        raise ValueError(f"SRT 时间戳分钟或秒超出范围: {timestamp!r}")
    ms = int(match.group("ms").ljust(3, "0"))
    return (((hour * 60 + minute) * 60 + sec) * 1000 + ms) / 1000.0


def _clean_srt_cue_text(raw_text: str) -> tuple[RoiRole, str]:
    """Classify cue role from ``{\\an8}`` tag and strip position tags for display."""
    if _AN8_TAG_RE.search(raw_text):
        cleaned_lines: list[str] = []
        for line in raw_text.split("\n"):
            if _AN8_TAG_RE.search(line):
                stripped = _AN8_TAG_RE.sub("", line).strip()
                if stripped:
                    cleaned_lines.append(stripped)
            else:
                cleaned_lines.append(line)
        return RoiRole.TOP_NOTE, "\n".join(cleaned_lines).strip()
    return RoiRole.MAIN, raw_text.strip()


def parse_srt(content: str) -> list[SubtitleEntry]:
    """Parse SRT text into sorted :class:`SubtitleEntry` items.

    Cues containing ``{\\an8}`` are imported as :attr:`RoiRole.TOP_NOTE` with the tag
    removed from display text; all other cues are imported as :attr:`RoiRole.MAIN`.
    """
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return []

    entries: list[SubtitleEntry] = []
    blocks = re.split(r"\n[ \t]*\n+", normalized.strip())
    for block in blocks:
        lines = block.split("\n")
        time_matches: list[tuple[int, re.Match[str]]] = []
        for idx, line in enumerate(lines):
            m = _SRT_TIME_RANGE_RE.match(line)
            if m is not None:
                time_matches.append((idx, m))
        if not time_matches:
            continue

        multi_cue_block = len(time_matches) > 1
        for cue_pos, (line_idx, match) in enumerate(time_matches):
            next_time_idx = (
                time_matches[cue_pos + 1][0] if cue_pos + 1 < len(time_matches) else len(lines)
            )
            cue_lines = lines[line_idx + 1 : next_time_idx]
            if (
                multi_cue_block
                and cue_pos + 1 < len(time_matches)
                and len(cue_lines) >= 2
                and re.fullmatch(r"\d+", cue_lines[-1].strip()) is not None
            ):
                cue_lines = cue_lines[:-1]

            try:
                start_sec = parse_srt_timestamp(match.group("start"))
                end_sec = parse_srt_timestamp(match.group("end"))
            except ValueError:
                continue
            if end_sec <= start_sec:
                continue

            role, text = _clean_srt_cue_text("\n".join(cue_lines))
            if not text:
                continue

            entries.append(
                SubtitleEntry(
                    role=role,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text=text,
                    confidence=None,
                )
            )

    entries.sort(
        key=lambda e: (round(e.start_sec, 3), round(e.end_sec, 3), _ROLE_SORT_ORDER[e.role])
    )
    return entries


def _decode_srt_bytes(raw: bytes) -> str:
    """Decode SRT bytes supporting UTF-16 BOM, UTF-8 (with/without BOM), and GB18030."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别 SRT 文件编码，请使用 UTF-8、UTF-16 或 GB18030/GBK 编码。")


def read_srt(input_path: Path) -> list[SubtitleEntry]:
    """Read and parse an SRT file into :class:`SubtitleEntry` items."""
    raw = input_path.read_bytes()
    content = _decode_srt_bytes(raw)
    return parse_srt(content)


def entries_to_srt(entries: Sequence[SubtitleEntry]) -> str:
    """Serialize subtitle entries chronologically into standard UTF-8 SRT text."""
    valid = [e for e in entries if e.text and e.text.strip() and e.end_sec > e.start_sec]
    valid.sort(
        key=lambda e: (round(e.start_sec, 3), round(e.end_sec, 3), _ROLE_SORT_ORDER[e.role])
    )

    blocks: list[str] = []
    for index, entry in enumerate(valid, start=1):
        start_tc = format_srt_timestamp(entry.start_sec)
        end_tc = format_srt_timestamp(entry.end_sec)
        text = entry.text.strip()
        if entry.role == RoiRole.TOP_NOTE and not text.startswith(TOP_NOTE_SRT_POSITION_TAG):
            text = f"{TOP_NOTE_SRT_POSITION_TAG}{text}"
        blocks.append(f"{index}\n{start_tc} --> {end_tc}\n{text}")

    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def write_srt(entries: Sequence[SubtitleEntry], output_path: Path) -> Path:
    """Write standard UTF-8 SRT (without BOM) atomically."""
    return write_text_atomic(output_path, entries_to_srt(entries))


def write_batch_srt(entries: Sequence[SubtitleEntry], output_path: Path) -> Path:
    """Leave existing subtitles untouched, including concurrent batch exports."""
    content = entries_to_srt(entries)
    for index in count():
        extra = "" if index == 0 else ".ocr" if index == 1 else f".ocr.{index}"
        target = output_path.with_name(f"{output_path.stem}{extra}{output_path.suffix}")
        try:
            return write_text_atomic(target, content, overwrite=False)
        except FileExistsError as exc:
            # A non-directory parent or temporary-file failure is not a collision.
            if not exc.filename or Path(exc.filename2 or exc.filename) != target:
                raise
