"""UTF-8 SRT timestamp formatting and atomic file export."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..models import RoiRole, SubtitleEntry

TOP_NOTE_SRT_POSITION_TAG = r"{\an8}"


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


def entries_to_srt(entries: Sequence[SubtitleEntry]) -> str:
    """Serialize subtitle entries chronologically into standard UTF-8 SRT text."""
    role_order = {RoiRole.MAIN: 0, RoiRole.TOP_NOTE: 1}
    valid = [e for e in entries if e.text and e.text.strip() and e.end_sec > e.start_sec]
    valid.sort(key=lambda e: (round(e.start_sec, 3), round(e.end_sec, 3), role_order[e.role]))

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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = entries_to_srt(entries)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(output_path)
    return output_path
