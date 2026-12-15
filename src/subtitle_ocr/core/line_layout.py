"""Recover line order and spacing from detected fragments in one coordinate system."""

from __future__ import annotations

from typing import TypeVar

_T = TypeVar("_T")


def is_cjk_char(ch: str) -> bool:
    """Return True when ``ch`` falls in common CJK / Kana / fullwidth Unicode blocks."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def join_same_line_segments(
    segments: list[tuple[float, float, float, str]] | list[tuple[float, float, str]],
) -> str:
    """Join horizontally sorted text boxes within one visual line."""
    if not segments:
        return ""

    norm_segments: list[tuple[float, float, float, str]] = []
    for seg in segments:
        if len(seg) == 3:
            x1, x2, text = seg
            norm_segments.append((float(x1), float(x2), 32.0, text))
        else:
            x1, x2, h, text = seg
            norm_segments.append((float(x1), float(x2), max(1.0, float(h)), text))

    # A fully contained fragment is redundant only if the parent actually
    # spells it. Disjoint copies, including repeated letters and words, survive.
    visible = []
    for seg in sorted(norm_segments, key=lambda x: (x[0], -x[1], -len(x[3]))):
        left, right, height, raw = seg
        token = raw.strip()
        if not token:
            continue
        if any(right <= end and token in text for _, end, _, text in visible):
            continue
        visible.append((left, right, height, token))
    if not visible:
        return ""
    _, prev_x2, prev_h, out = visible[0]
    for x1, x2, h, part in visible[1:]:
        last_ch = out[-1]
        first_ch = part[0]
        gap = x1 - prev_x2
        avg_h = max(8.0, 0.5 * (prev_h + h))

        # A narrow mark may have its own detection. Determine spacing
        # from the adjacent glyphs and the physical gap on either side.
        if first_ch in ",.!?:;)]}」』）】》、。，！？：；" or last_ch in "([{「『（【《":
            space = False
        elif first_ch in "'’" or last_ch in "'’":
            space = gap > 0.20 * avg_h
        elif is_cjk_char(last_ch) and is_cjk_char(first_ch):
            space = gap >= 0.22 * avg_h
        elif last_ch.isascii() and first_ch.isascii():
            space = True
        else:
            space = gap >= 0.12 * avg_h
        out += (" " if space else "") + part
        prev_x2 = max(prev_x2, x2)
        prev_h = h

    return out


def group_items_into_lines(
    items: list[tuple[float, float, float, float, _T]],
) -> list[list[tuple[float, float, float, float, _T]]]:
    """Group ``(x1, y1, x2, y2, payload)`` boxes into top-to-bottom visual lines."""
    if not items:
        return []

    ordered = sorted(items, key=lambda it: ((it[1] + it[3]) * 0.5, it[0]))
    lines: list[list[tuple[float, float, float, float, _T]]] = []
    for item in ordered:
        _, iy1, _, iy2, _ = item
        ih = max(1e-6, iy2 - iy1)
        choices = []
        for index, line in enumerate(lines):
            ly1 = sum(x[1] for x in line) / len(line)
            ly2 = sum(x[3] for x in line) / len(line)
            lh = max(1e-6, ly2 - ly1)
            overlap = min(iy2, ly2) - max(iy1, ly1)
            if overlap < 0.5 * min(ih, lh):
                continue
            distance = abs((iy1 + iy2 - ly1 - ly2) / 2)
            # Neighbouring baselines may overlap when a background texture
            # expands one box. Only use vertical containment for side-by-side
            # fragments (including punctuation), not for stacked text.
            stacked = any(
                min(item[2], x[2]) - max(item[0], x[0]) > 0.5 * min(item[2] - item[0], x[2] - x[0])
                for x in line
            )
            if stacked and distance >= 0.45 * min(ih, lh):
                continue
            choices.append((distance / max(ih, lh), index))
        if choices:
            lines[min(choices)[1]].append(item)
        else:
            lines.append([item])

    lines.sort(key=lambda line: sum((x[1] + x[3]) * 0.5 for x in line) / len(line))
    for line in lines:
        line.sort(key=lambda x: x[0])
    return lines


def render_lines(
    items: list[tuple[float, float, float, float, tuple[str, float]]],
) -> tuple[str, float]:
    """One pixel-coordinate renderer for preview, fused reads and boundary checks."""
    lines = []
    scores = []
    for row in group_items_into_lines(items):
        text = join_same_line_segments(
            [(x1, x2, y2 - y1, text) for x1, y1, x2, y2, (text, _) in row]
        )
        if text:
            lines.append(text)
            scores.extend(item[-1][1] for item in row)
    return ("\n".join(lines), sum(scores) / len(scores)) if scores else ("", 0.0)


def connected_fragments(items: list[tuple[float, float, float, float, _T]]) -> list[list[_T]]:
    """Group touching words in pixel space without bridging distant columns."""
    groups = []
    for line in group_items_into_lines(items):
        right = float("-inf")
        previous_height = 0.0
        for x1, y1, x2, y2, payload in line:
            height = y2 - y1
            if x1 - right > 0.75 * max(previous_height, height):
                groups.append([])
            groups[-1].append(payload)
            previous_height = height
            right = max(right, x2)
    return groups
