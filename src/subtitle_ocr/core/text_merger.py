"""Text normalization, fuzzy similarity matching, consensus voting, and merging."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from ..models import RoiRole, SubtitleEntry

_PUNCT_STRIP_RE = re.compile(r"[\s\u3000.,!?;:'\"`~·•，。！？；：、‘’“”（）()【】\[\]<>《》—\-_]+")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


@dataclass(slots=True)
class FrameOcrSample:
    """Single OCR sample at timestamp ``timestamp_sec`` for one ROI."""

    timestamp_sec: float
    text: str
    confidence: float


@dataclass(slots=True)
class CoarseSegment:
    """Coarse subtitle segment before and after Stage 2 boundary refinement."""

    role: RoiRole
    start_sec: float
    end_sec: float
    observations: list[tuple[str, float]] = field(default_factory=list)
    prev_diff_t: float | None = None
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    next_diff_t: float | None = None
    abut_prev: bool = False
    abut_next: bool = False

    def best_text_and_confidence(self) -> tuple[str, float]:
        return pick_consensus_text(self.observations)


def normalize_for_compare(text: str) -> str:
    """Normalize text for similarity matching across adjacent frames."""
    stripped = _PUNCT_STRIP_RE.sub("", text or "")
    return stripped.lower()


def text_similarity(a: str, b: str) -> float:
    """Return similarity ratio in [0.0, 1.0] between two recognized strings."""
    na = normalize_for_compare(a)
    nb = normalize_for_compare(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _vote_exact_buckets(observations: list[tuple[str, float]]) -> tuple[str, float]:
    """Select exact text with highest ``count * (0.5 + mean_confidence)``."""
    buckets: dict[str, list[float]] = {}
    for text, conf in observations:
        buckets.setdefault(text, []).append(conf)

    best_text = ""
    best_score = -1.0
    best_conf = 0.0
    for candidate, confs in buckets.items():
        mean_conf = sum(confs) / len(confs)
        rank = len(confs) * (0.5 + mean_conf)
        if rank > best_score:
            best_score = rank
            best_text = candidate
            best_conf = mean_conf
    return best_text, best_conf


def _match_superset_line_indices(
    cand_lines: list[str], base_lines: list[str]
) -> set[int] | None:
    """Match each non-empty base line to a distinct candidate line; return matched indices."""
    used: set[int] = set()
    for bl in base_lines:
        if not normalize_for_compare(bl):
            return None
        best_idx = -1
        best_sim = 0.0
        for ci, cl in enumerate(cand_lines):
            if ci in used or not normalize_for_compare(cl):
                continue
            sim = text_similarity(cl, bl)
            if sim >= 0.85 and sim > best_sim:
                best_sim = sim
                best_idx = ci
        if best_idx < 0:
            return None
        used.add(best_idx)
    return used


def is_strict_line_superset(candidate: str, base: str) -> bool:
    """Return True when ``candidate`` has strictly more lines and preserves every line in ``base``."""
    cand_lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
    base_lines = [ln.strip() for ln in base.splitlines() if ln.strip()]
    if not (len(cand_lines) > len(base_lines) >= 1):
        return False
    return _match_superset_line_indices(cand_lines, base_lines) is not None


_is_strict_line_superset = is_strict_line_superset


def is_cross_script_line_superset(candidate: str, base: str) -> bool:
    """Return True when ``candidate`` adds a complementary script line (e.g. CJK + Latin) to ``base``."""
    cand_lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
    base_lines = [ln.strip() for ln in base.splitlines() if ln.strip()]
    if not (len(cand_lines) > len(base_lines) >= 1):
        return False
    used = _match_superset_line_indices(cand_lines, base_lines)
    if used is None:
        return False

    base_joined = "\n".join(base_lines)
    extra_joined = "\n".join(cl for idx, cl in enumerate(cand_lines) if idx not in used)

    base_cjk = bool(_CJK_CHAR_RE.search(base_joined))
    base_ascii = bool(_ASCII_ALNUM_RE.search(base_joined))
    extra_cjk = bool(_CJK_CHAR_RE.search(extra_joined))
    extra_ascii = bool(_ASCII_ALNUM_RE.search(extra_joined))

    return (base_cjk and not extra_cjk and extra_ascii) or (
        extra_cjk and not base_cjk and base_ascii
    )


def matches_boundary_text(
    frame_text: str,
    rep_text: str,
    similarity_threshold: float,
    neighbor_text: str = "",
) -> bool:
    """Return True when Stage 2 boundary frame text matches ``rep_text`` (or its non-ambiguous line subset)."""
    clean = (frame_text or "").strip()
    if not clean or not rep_text:
        return False
    if text_similarity(clean, rep_text) >= similarity_threshold:
        return True
    if not (
        is_strict_line_superset(rep_text, clean)
        or is_strict_line_superset(clean, rep_text)
    ):
        return False
    if neighbor_text:
        if (
            text_similarity(clean, neighbor_text) >= similarity_threshold
            or is_strict_line_superset(neighbor_text, clean)
            or is_strict_line_superset(clean, neighbor_text)
        ):
            return False
    return True


def pick_consensus_text(observations: list[tuple[str, float]]) -> tuple[str, float]:
    """Select the canonical subtitle text from multiple frame observations."""
    non_empty = [(t.strip(), float(c)) for t, c in observations if t and t.strip()]
    if not non_empty:
        return "", 0.0

    best_text, best_conf = _vote_exact_buckets(non_empty)

    # Preserve complete bilingual/multiline cues when supported by a coherent superset cluster
    superset_obs = [(t, c) for t, c in non_empty if is_strict_line_superset(t, best_text)]
    if superset_obs:
        clusters: list[tuple[str, list[tuple[str, float]]]] = []
        for t, c in superset_obs:
            match_idx = -1
            match_sim = 0.0
            for idx, (rep, _) in enumerate(clusters):
                sim = text_similarity(t, rep)
                if sim >= 0.85 and sim > match_sim:
                    match_sim = sim
                    match_idx = idx
            if match_idx >= 0:
                clusters[match_idx][1].append((t, c))
            else:
                clusters.append((t, [(t, c)]))

        best_cluster = max(
            (items for _, items in clusters),
            key=lambda items: (len(items), sum(c for _, c in items)),
        )
        total_n = len(non_empty)
        min_sup = 2 if total_n >= 3 else 1
        if len(best_cluster) >= min_sup and (len(best_cluster) / float(total_n)) >= 0.20:
            sup_text, sup_conf = _vote_exact_buckets(best_cluster)
            if sup_conf >= min(0.85, best_conf - 0.08):
                return sup_text, sup_conf

    return best_text, best_conf


def build_coarse_segments(
    role: RoiRole,
    samples: list[FrameOcrSample],
    similarity_threshold: float,
    sample_fps: float,
    video_duration_sec: float = 0.0,
) -> list[CoarseSegment]:
    """Group consecutive matching OCR samples into coarse segments with transition brackets."""
    if not samples:
        return []

    half_step = 0.5 / max(0.2, sample_fps)
    raw_segments: list[CoarseSegment] = []
    current: CoarseSegment | None = None
    last_non_matching_t: float | None = None

    for idx, sample in enumerate(samples):
        text = sample.text.strip()
        if not text:
            if current is not None:
                current.next_diff_t = sample.timestamp_sec
                current.abut_next = False
                raw_segments.append(current)
                current = None
            last_non_matching_t = sample.timestamp_sec
            continue

        if current is None:
            current = CoarseSegment(
                role=role,
                start_sec=max(0.0, sample.timestamp_sec - half_step),
                end_sec=sample.timestamp_sec + half_step,
                observations=[(text, sample.confidence)],
                prev_diff_t=last_non_matching_t,
                first_seen_t=sample.timestamp_sec,
                last_seen_t=sample.timestamp_sec,
                abut_prev=(
                    idx > 0
                    and bool(samples[idx - 1].text.strip())
                ),
            )
            continue

        rep_text, _ = current.best_text_and_confidence()
        if text_similarity(rep_text, text) >= similarity_threshold:
            current.observations.append((text, sample.confidence))
            current.last_seen_t = sample.timestamp_sec
            current.end_sec = sample.timestamp_sec + half_step
        else:
            # Direct transition from one subtitle text to a different subtitle text
            current.next_diff_t = sample.timestamp_sec
            current.abut_next = True
            raw_segments.append(current)

            current = CoarseSegment(
                role=role,
                start_sec=max(0.0, sample.timestamp_sec - half_step),
                end_sec=sample.timestamp_sec + half_step,
                observations=[(text, sample.confidence)],
                prev_diff_t=samples[idx - 1].timestamp_sec,
                first_seen_t=sample.timestamp_sec,
                last_seen_t=sample.timestamp_sec,
                abut_prev=True,
            )

    if current is not None:
        if video_duration_sec > 0.0:
            current.end_sec = min(video_duration_sec, current.end_sec)
        raw_segments.append(current)

    # Bridge brief 1-frame OCR dropouts (<= 0.4s) and transient single-line dropouts
    if len(raw_segments) <= 1:
        return raw_segments

    max_gap = min(1.2, max(0.40, 2.1 / max(0.2, sample_fps)))
    segments = list(raw_segments)
    changed = True
    while changed:
        changed = False
        merged: list[CoarseSegment] = []
        i = 0
        while i < len(segments):
            if merged and i + 1 < len(segments):
                prev = merged[-1]
                mid = segments[i]
                nxt = segments[i + 1]
                if (
                    _segments_adjacent(prev, mid, max_gap)[0]
                    and _segments_adjacent(mid, nxt, max_gap)[0]
                ):
                    prev_txt, _ = prev.best_text_and_confidence()
                    mid_txt, _ = mid.best_text_and_confidence()
                    nxt_txt, _ = nxt.best_text_and_confidence()
                    if (
                        text_similarity(prev_txt, nxt_txt) >= similarity_threshold
                        and is_strict_line_superset(prev_txt, mid_txt)
                    ):
                        combined_txt, _ = pick_consensus_text(
                            prev.observations + mid.observations + nxt.observations
                        )
                        if text_similarity(combined_txt, prev_txt) >= similarity_threshold:
                            _absorb_segment(prev, mid)
                            _absorb_segment(prev, nxt)
                            changed = True
                            i += 2
                            continue

            if merged and _should_merge_adjacent_segments(
                merged[-1], segments[i], similarity_threshold, max_gap
            ):
                _absorb_segment(merged[-1], segments[i])
                changed = True
                i += 1
            else:
                merged.append(segments[i])
                i += 1
        segments = merged

    return segments


def _absorb_segment(target: CoarseSegment, nxt: CoarseSegment) -> None:
    """Merge ``nxt`` into ``target`` in place."""
    target.observations.extend(nxt.observations)
    target.last_seen_t = nxt.last_seen_t
    target.end_sec = nxt.end_sec
    target.next_diff_t = nxt.next_diff_t
    target.abut_next = nxt.abut_next


def _segments_adjacent(
    prev: CoarseSegment, seg: CoarseSegment, max_gap: float
) -> tuple[bool, bool]:
    """Return ``(within_gap, abutting)`` for two consecutive segments."""
    abutting = bool(prev.abut_next and seg.abut_prev)
    within_gap = abutting or ((seg.first_seen_t - prev.last_seen_t) <= max_gap)
    return within_gap, abutting


def _should_merge_adjacent_segments(
    prev: CoarseSegment,
    seg: CoarseSegment,
    similarity_threshold: float,
    max_gap: float,
) -> bool:
    """Decide whether two adjacent coarse segments belong to the same subtitle cue."""
    within_gap, abutting = _segments_adjacent(prev, seg, max_gap)
    if not within_gap:
        return False

    prev_txt, _ = prev.best_text_and_confidence()
    cur_txt, _ = seg.best_text_and_confidence()
    if text_similarity(prev_txt, cur_txt) >= similarity_threshold:
        return True

    if is_strict_line_superset(prev_txt, cur_txt):
        sup_seg, sub_seg, sup_txt, sub_txt, direction = prev, seg, prev_txt, cur_txt, "tail"
    elif is_strict_line_superset(cur_txt, prev_txt):
        sup_seg, sub_seg, sup_txt, sub_txt, direction = seg, prev, cur_txt, prev_txt, "head"
    else:
        return False

    cross_script = is_cross_script_line_superset(sup_txt, sub_txt)
    sub_dur = max(0.0, sub_seg.end_sec - sub_seg.start_sec)

    if not abutting:
        if not (cross_script or (direction == "tail" and sub_dur <= 1.0)):
            return False
    elif direction == "head" and not cross_script:
        if not (sub_dur <= 1.0 and len(sub_seg.observations) <= len(sup_seg.observations)):
            return False

    combined_txt, _ = pick_consensus_text(prev.observations + seg.observations)
    if text_similarity(combined_txt, sup_txt) >= similarity_threshold:
        return True
    if (
        len(sup_seg.observations) == 1
        and len(sub_seg.observations) >= 2
        and text_similarity(combined_txt, sub_txt) >= similarity_threshold
    ):
        return True
    return False


def merge_role_entries(entries_by_role: dict[RoiRole, list[SubtitleEntry]]) -> list[SubtitleEntry]:
    """Combine MAIN and TOP_NOTE entries sorted chronologically."""
    combined: list[SubtitleEntry] = []
    for role_entries in entries_by_role.values():
        combined.extend(role_entries)

    role_order = {RoiRole.MAIN: 0, RoiRole.TOP_NOTE: 1}
    combined.sort(key=lambda e: (round(e.start_sec, 3), round(e.end_sec, 3), role_order[e.role]))
    return combined
