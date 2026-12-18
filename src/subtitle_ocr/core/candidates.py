"""Infer a dialogue layout from repeated, screen-fixed, changing text."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from math import sqrt
from statistics import median

import numpy as np

from ..models import RoiRole
from .experiment import v4_enabled
from .line_layout import connected_fragments
from .measurements import box_angle_limit
from .observations import Reading, Sample
from .text_merger import normalize_for_compare


@dataclass(frozen=True, slots=True)
class Layout:
    axis: str
    anchor: float
    height: float
    contrast: float
    # Cells along y with several stable transcripts, including companion rows.
    bands: frozenset[int] = frozenset()
    peripheral: bool = False

    def distance(self, reading: Reading) -> float:
        return abs(getattr(reading.box, self.axis) - self.anchor)

    def in_band(self, reading: Reading) -> bool:
        return round(reading.box.cy / (0.25 * self.height)) in self.bands


def _translation(a: float, b: float) -> float:
    """Lower bound on translation when either side of the box can expand."""
    return min(abs(a), abs(b)) if a * b > 0 else 0.0


def _tracks(samples: list[Sample]):
    """Associate equal strings one-to-one, nearest screen location first."""
    active: dict[str, list[list[tuple[float, Reading]]]] = defaultdict(list)
    for sample in samples:
        groups: dict[str, list[Reading]] = defaultdict(list)
        for r in sample.readings:
            if r.text:
                groups[r.text].append(r)
        t = sample.timestamp_sec
        for key, rows in groups.items():
            tracks = []
            for track in active[key]:
                if 0 < t - track[-1][0] <= 0.41:
                    tracks.append(track)
                else:
                    yield track
            pairs = []
            for i, track in enumerate(tracks):
                a = track[-1][1].box
                for j, r in enumerate(rows):
                    dx = abs(a.cx - r.box.cx)
                    dy = abs(a.cy - r.box.cy) / max(a.bh, r.box.bh)
                    if dx < 0.25 and dy < 2:
                        pairs.append((dx + dy / 10, i, j))
            used = set()
            for _, i, j in sorted(pairs):
                if j not in used and tracks[i][-1][0] != t:
                    tracks[i].append((t, rows[j]))
                    used.add(j)
            tracks.extend([[(t, r)] for j, r in enumerate(rows) if j not in used])
            active[key] = tracks
    for tracks in active.values():
        yield from tracks


def _motion(samples: list[Sample]) -> tuple[set[Reading], set[Reading]]:
    """Separate box growth from translation in screen coordinates."""
    moving, fixed = set(), set()
    for track in _tracks(samples):
        if len(track) < 2:
            continue
        first_t, first = track[0]
        last_t = track[-1][0]
        run = [r for _, r in track]
        h = median(r.box.bh for r in run)
        # Include a sustained excursion even when the text returns home.
        # A single outlier inside a long track should not erase the line.
        a = first.box
        rank = int(0.8 * len(run))
        dx = sorted(_translation(a.x1 - r.box.x1, a.x2 - r.box.x2) for r in run)[rank]
        dy = sorted(_translation(a.y1 - r.box.y1, a.y2 - r.box.y2) for r in run)[rank] / h
        if last_t - first_t >= 20 or dx > 0.022 or dy > 0.28:
            moving.update(run)
        elif dx <= 0.012 and dy <= 0.12:
            fixed.update(run)
    return moving, fixed


def _learn(readings: list[Reading]) -> Layout | None:
    """Each distinct transcript votes once per anchor, regardless of dwell time."""
    votes: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for r in readings:
        key = normalize_for_compare(r.text, fold_cjk_variants=True)
        if not key:
            continue
        # Require support in both independent symbols and horizontal
        # extent. A narrow nameplate and nearby small product labels can
        # share an edge without occupying as much space as full sentences.
        weight = r.confidence**2 * sqrt(min(len(key), 16) * min(r.box.bw, 0.6))
        for axis in ("cx", "x1", "x2"):
            cell = round(getattr(r.box, axis) * 50)
            for k in (cell - 1, cell, cell + 1):
                slot = votes[axis, k]
                slot[key] = max(slot.get(key, 0.0), weight)
    if not votes:
        return None

    def rank(key):
        axis, k = key
        # Count distinct information rather than changes of a short
        # speaker label or logo. Cap the influence of any single long line.
        support = sum(votes[key].values())
        return (len(votes[key]) >= 3, support, axis == "cx", -abs(k - 25))

    axis, k = max(votes, key=rank)
    if len(votes[axis, k]) < 3:
        return None
    aligned = [r for r in readings if abs(getattr(r.box, axis) - k / 50) <= 0.035]
    near = [r.box for r in aligned]
    height = median(b.bh for b in near)
    vertical: dict[int, set[str]] = defaultdict(set)
    for r in aligned:
        key = normalize_for_compare(r.text, fold_cjk_variants=True)
        if key:
            cell = round(r.box.cy / (0.25 * height))
            for y in (cell - 1, cell, cell + 1):
                vertical[y].add(key)
    return Layout(
        axis,
        median(getattr(b, axis) for b in near),
        height,
        median(b.visual.contrast for b in near),
        frozenset(y for y, texts in vertical.items() if len(texts) >= 3),
        # A single anomalously wide detection must not promote a column
        # of corner labels. Count distinct captions, as for the axis fit.
        len({normalize_for_compare(r.text) for r in aligned if not _peripheral(r.box.cx, r.box.bw)})
        < 3,
    )


def _word_groups(rows: list[Reading]) -> list[list[Reading]]:
    items = []
    for r in rows:
        points = r.box.box
        items.append((*points.min(axis=0), *points.max(axis=0), r))
    return connected_fragments(items)


def _credit_fields(rows: list[Reading]) -> set[Reading]:
    """Find a table by matching baselines and column centers, without reading names."""
    fields: set[Reading] = set()
    if len(rows) < 2:
        return fields
    # A single three-word line may cause three detections. Count columns
    # across physical gaps, never between adjacent parts of the same word.
    column = {r: i for i, group in enumerate(_word_groups(rows)) for r in group}
    pairs = []
    for r in rows:
        b = r.box
        peers = [p for p in rows if abs(p.box.cy - b.cy) < 0.45 * min(b.bh, p.box.bh)]
        # Three separated fields on one baseline, or two recurring columns.
        right = [p for p in peers if p.box.cx - b.cx > 0.11 and column[p] != column[r]]
        if not right:
            continue
        last = max(right, key=lambda p: p.box.cx)
        # One row alone needs a regular grid. A dialogue flanked by a
        # speaker label and an unrelated logo is not evidence of a table.
        for mid in right:
            if column[mid] == column[last] or last.box.cx - mid.box.cx <= 0.11:
                continue
            spacing = (last.box.cx - b.cx) / 2
            if abs(mid.box.cx - b.cx - spacing) <= 0.15 * spacing:
                fields.update((r, mid, last))
        for x1, x2, y, group in pairs:
            if (
                abs(x1 - b.cx) < 0.04
                and abs(x2 - last.box.cx) < 0.04
                and abs(y - b.cy) > 0.6 * b.bh
            ):
                fields.update(group)
                fields.update(peers)
                # Secondary text (e.g. transliterations) may only be
                # detected in one cell. Bound the fill to the table itself.
                fields.update(
                    p
                    for p in rows
                    if min(y, b.cy) < p.box.cy < max(y, b.cy)
                    and b.x1 <= p.box.cx <= last.box.x2
                    and p.box.bh < b.bh
                )
        pairs.append((b.cx, last.box.cx, b.cy, peers))
    return fields


def _credits(samples: list[Sample]) -> set[Reading]:
    """Carry table evidence across partial detections of the same card."""
    marked = set()
    near = []
    for s in samples:
        if not s.readings:
            continue
        fields = _credit_fields(s.readings)
        marked.update(fields)
        near.append((s, fields))
    for i, (s, _) in enumerate(near):
        adjacent = [
            q
            for other, labels in near[max(0, i - 6) : i + 7]
            if abs(other.timestamp_sec - s.timestamp_sec) <= 0.31
            for q in labels
        ]
        for r in s.readings:
            if any(
                abs(r.box.cx - q.box.cx) < 0.04 and abs(r.box.cy - q.box.cy) < 0.6 * q.box.bh
                for q in adjacent
            ):
                marked.add(r)
    return marked


def _persistent_core(
    sample: Sample,
    neighbours: list[Sample],
    ref: Reading,
    fixed: set[Reading],
    layout: Layout,
    excluded: set[Reading],
) -> np.ndarray | None:
    """Separate glyphs from clutter by intersecting two clean views.

    If even the letters disagree, require the same companion on both
    occasions. A common companion alone cannot prove the row was static.
    """
    companions = {
        r.text
        for r in sample.readings
        if r in fixed and abs(r.box.cy - ref.box.cy) > 0.5 * ref.box.bh
    }
    if not companions:
        return None
    matches = []
    for other in neighbours:
        if other is sample or not any(r in fixed and r.text in companions for r in other.readings):
            continue
        for r in other.readings:
            if (
                r not in excluded
                and r.text == ref.text
                and r.confidence >= 0.85
                and layout.distance(r) < 0.03
                and r.edges is not None
                and abs(r.box.cy - ref.box.cy) < 0.25 * ref.box.bh
            ):
                matches.append((other.timestamp_sec, r.edges))
    if len(matches) < 2 or matches[-1][0] - matches[0][0] < 0.15:
        return None
    return np.intersect1d(matches[0][1], matches[-1][1], assume_unique=True)


def _recover_expansions(
    samples: list[Sample], layout: Layout, fixed: set[Reading], excluded: set[Reading]
) -> dict[Reading, Reading]:
    """Recover geometry inside one-sided expansions. Never cast a synthetic vote."""
    recovered = {}
    left = right = 0
    for sample in samples:
        t = sample.timestamp_sec
        while samples[left].timestamp_sec < t - 0.8:
            left += 1
        while right < len(samples) and samples[right].timestamp_sec <= t + 0.8:
            right += 1
        for r in sample.readings:
            if r in excluded or r.edges is None or layout.distance(r) < 0.03:
                continue
            b = r.box
            raw = normalize_for_compare(r.text)
            if not raw:
                continue
            best = 0.55
            neighbours = samples[left:right]
            cores = {}
            for nearby in neighbours:
                for ref in nearby.readings:
                    if ref in excluded or ref.confidence < 0.85 or layout.distance(ref) >= 0.03:
                        continue
                    q = ref.box
                    if (
                        b.bw < 1.3 * q.bw
                        or abs(b.cy - q.cy) > 0.4 * q.bh
                        or b.x1 > q.x1 + 0.015
                        or b.x2 < q.x2 - 0.015
                    ):
                        continue
                    key = normalize_for_compare(ref.text)
                    if not key or ref.edges is None:
                        continue
                    if key in raw and ref in fixed:
                        template = ref.edges
                    else:
                        if ref.text not in cores:
                            cores[ref.text] = _persistent_core(
                                sample, neighbours, ref, fixed, layout, excluded
                            )
                        template = cores[ref.text]
                    if template is None or len(template) < 12:
                        continue
                    shared = np.intersect1d(template, r.edges, assume_unique=True)
                    score = len(shared) / len(template)
                    if score > best:
                        best = score
                        recovered[r] = Reading(q, ref.text, r.confidence, shared, inferred=True)
    return recovered


def _peripheral(cx: float, width: float) -> bool:
    return abs(cx - 0.5) > 0.30 and width < 0.30


def _aligned_fragments(
    rows: list[Reading], layout: Layout, peripheral_filter: bool
) -> set[Reading]:
    """Test alignment of entire neighbouring fragments, including punctuation."""
    aligned = set()
    if len(rows) < 2:
        return aligned
    for neighbours in _word_groups(rows):
        if len(neighbours) < 2:
            continue
        core = max(neighbours, key=lambda r: r.box.bh)
        h = core.box.bh
        if h < 0.45 * layout.height:
            continue
        # Touching bounding boxes from different type sizes are common
        # over screenshots. Recompute connectivity after removing them.
        peers = [
            r
            for r in neighbours
            if (
                r.box.bh >= 0.70 * h
                and abs(r.box.cy - core.box.cy) <= 0.24 * h
                and r.box.visual.outline_score >= 0.5 * core.box.visual.outline_score
            )
            or (r.text and all(ch in "'’.,!?…。，！？" for ch in r.text))
        ]
        for group in _word_groups(peers):
            if len(group) < 2 or core not in group:
                continue
            left = min(r.box.x1 for r in group)
            right = max(r.box.x2 for r in group)
            if peripheral_filter and _peripheral((left + right) / 2, right - left):
                continue
            anchor = {"cx": (left + right) / 2, "x1": left, "x2": right}[layout.axis]
            if abs(anchor - layout.anchor) <= 0.065:
                aligned.update(group)
    return aligned


def _independent_crops(
    samples: list[Sample], layout: Layout, excluded: set[Reading]
) -> dict[Reading, Reading]:
    """Use a mixed-scale subregion only with independent support over time."""
    proposals = {}
    subframes = []
    for s in samples:
        rows = []
        for r in s.readings:
            alt = r.alternative
            if (
                alt is not None
                and r not in excluded
                and layout.distance(r) > 0.065
                and layout.distance(alt) <= 0.03
                and 0.7 * layout.height <= alt.box.bh <= 1.3 * layout.height
                and alt.box.visual.contrast >= 0.5 * layout.contrast
                and alt.confidence >= 0.9
                and alt.confidence > r.confidence
                and not any(
                    layout.distance(q) <= 0.03 and abs(q.box.cy - alt.box.cy) < alt.box.bh / 2
                    for q in s.readings
                    if q not in excluded
                )
            ):
                proposals[r] = alt
                rows.append(alt)
        if rows:
            subframes.append(Sample(s.frame_idx, s.timestamp_sec, rows))
    _, stable = _motion(subframes)
    return {r: alt for r, alt in proposals.items() if alt in stable}


def resolve_baselines(samples: list[Sample]) -> list[Sample]:
    """Competing crops share a frame. Select a segmentation before tracking."""
    result = []
    for sample in samples:
        rows = []
        for r in sample.readings:
            parts = r.stacked
            if (
                len(parts) == 2
                and all(p.text and p.confidence >= 0.85 for p in parts)
                and sum(p.confidence for p in parts) / len(parts) > r.confidence
                and not any(
                    q is not r
                    and abs(q.box.cy - p.box.cy) < 0.4 * p.box.bh
                    and min(q.box.x2, p.box.x2) > max(q.box.x1, p.box.x1)
                    for q in sample.readings
                    for p in parts
                )
            ):
                rows.extend(parts)
            else:
                rows.append(r)
        result.append(replace(sample, readings=rows))
    return result


def _layouts(samples: list[Sample], fixed: set[Reading]) -> list[Layout]:
    """Fit alternate alignments only on frames without the stronger layer.

    A speaker label displayed alongside a line cannot learn an independent
    dialogue profile from those same frames.
    """
    groups = [[r for r in s.readings if r in fixed and r.confidence >= 0.75] for s in samples]
    layouts = []
    while groups:
        profile = _learn([r for rows in groups for r in rows])
        if not profile:
            break
        layouts.append(profile)
        groups = [
            rows for rows in groups if rows and all(profile.distance(r) > 0.065 for r in rows)
        ]
    return layouts


def learn_profiles(samples: list[Sample]) -> tuple[Layout, ...]:
    """Only use the uniformly sampled population for the source prior."""
    if v4_enabled():
        from .layers import learn_layers

        return learn_layers(samples)
    resolved = resolve_baselines(samples)
    _, fixed = _motion(resolved)
    fixed.difference_update(_credits(resolved))
    return tuple(_layouts(resolved, fixed))


def dialogue_rows(
    samples: list[Sample],
    role: RoiRole,
    fps: float,
    enabled: bool,
    duration: float,
    *,
    details: list[dict] | None = None,
    disputed: set[int] | None = None,
    profiles: tuple[Layout, ...] | None = None,
) -> list[list[Reading]]:
    samples = resolve_baselines(samples)
    if not enabled:
        return [s.readings for s in samples]
    v4 = v4_enabled()
    if v4:
        from .layers import Layer, card_tracks

        if profiles is None:
            profiles = learn_profiles(samples)
        if profiles and isinstance(profiles[0], Layer):
            moving, fixed = _motion(samples)
            fields = card_tracks(samples) if role == RoiRole.MAIN else set()
            return _layer_rows(samples, profiles, moving, fixed, fields, details, disputed)
    moving, fixed = _motion(samples)
    fields = set()
    if role == RoiRole.MAIN:
        fields = card_tracks(samples) if v4 else _credits(samples)
        if v4 and profiles and fields:
            # Even on a short extract, an independently learned axis and
            # baseline can explain a foreground row against a card.
            fields = {
                r
                for r in fields
                if not any(
                    p.in_band(r) and p.distance(r) <= 0.035 and 0.65 <= r.box.bh / p.height <= 1.55
                    for p in profiles
                )
            }
    excluded = moving | fields
    fixed.difference_update(excluded)
    layouts = profiles if profiles is not None else _layouts(samples, fixed)
    if role != RoiRole.MAIN:
        layouts = ()
    primary = layouts[0] if layouts else None
    layout = primary
    compact = (
        _recover_expansions(samples, layout, fixed, excluded)
        if role == RoiRole.MAIN and layout
        else {}
    )
    if role == RoiRole.MAIN and layout:
        compact.update(_independent_crops(samples, layout, excluded))
    result = []
    for sample in samples:
        layout = primary
        for profile in layouts:
            if any(profile.distance(r) < 0.065 for r in sample.readings if r not in excluded):
                layout = profile
                break
        rejected = []
        if details is not None:
            details.append(
                {
                    "layout": (
                        {**asdict(layout), "bands": sorted(layout.bands)} if layout else None
                    ),
                    "rejected": rejected,
                }
            )

        def reject(r, reason, rejected=rejected):
            if details is not None:
                rejected.append((r.text, r.box.cx, r.box.cy, reason))

        peripheral_filter = layout is not None and layout.peripheral
        kept = []
        # A rejected detection must never extend another line's bounds.
        candidates = []
        for original in sample.readings:
            if original in excluded:
                reject(original, "table" if original in fields else "motion_or_static")
                continue
            r = compact.get(original, original)
            b = r.box
            if b.angle_deg > box_angle_limit(b, 12):
                reject(r, "angle")
                continue
            if r.confidence < 0.45 and b.visual.outline_score < 0.55:
                reject(r, "weak")
                continue
            if (
                role == RoiRole.MAIN
                and layout
                and original not in fixed
                and b.visual.contrast < 0.50 * layout.contrast
            ):
                reject(r, "contrast")
                continue
            candidates.append(r)
        aligned = (
            _aligned_fragments(candidates, layout, peripheral_filter)
            if role == RoiRole.MAIN and layout
            else set()
        )
        for r in candidates:
            b = r.box
            if (
                layout
                and r not in aligned
                and (layout.distance(r) > 0.065 or b.bh < 0.45 * layout.height)
            ):
                reject(r, "layout")
                continue
            if r not in aligned and peripheral_filter and _peripheral(b.cx, b.bw):
                reject(r, "peripheral")
                continue
            # A confident transcription alone doesn't establish text presence.
            # Stationary textures can recur too. Accumulate weak evidence
            # over elapsed time in the decoder instead of exempting repeats.
            if r.edges is not None and b.visual.outline_score < 0.40:
                r = replace(r, presence=b.visual.outline_score / 0.40)
            kept.append(r)
        if role == RoiRole.MAIN and layout and layout.bands and len(kept) > 1:
            # Suppress competing fine print only alongside an established
            # row. Never veto a standalone cue on vertical position alone.
            core = [r for r in kept if layout.in_band(r)]
            before = kept
            kept = [
                r
                for r in kept
                if layout.in_band(r)
                or not any(
                    r.box.bh < 0.7 * q.box.bh and abs(r.box.cy - q.box.cy) > 0.55 * q.box.bh
                    for q in core
                )
            ]
            if details is not None:
                for r in before:
                    if r not in kept:
                        reject(r, "fine_print")
        result.append(kept)
    return result


def _layer_rows(samples, layers, moving, fixed, fields, details, disputed):
    from .layers import ownership, screen_motion

    motion = screen_motion(samples, fields | moving)
    # Construct competing crops before scoring. Neither table nor motion is
    # a hard veto here; inferred crops cannot create additional OCR votes.
    compact = {}
    for layer in layers:
        crops = _recover_expansions(samples, layer, fixed, set())
        crops.update(_independent_crops(samples, layer, set()))
        for original, crop in crops.items():
            compact.setdefault(original, crop)
    result = []
    for sample in samples:
        rows = [compact.get(r, r) for r in sample.readings]
        fragments = set()
        for layer in layers:
            fragments.update(_aligned_fragments(rows, layer, False))
        kept = []
        rejected = []
        scores = []
        for original, row in zip(sample.readings, rows):
            index, margin, strength = ownership(
                row,
                layers,
                fragment=row in fragments,
                card=original in fields,
                moving=original in moving,
                motion=motion.get(original, 0.0),
            )
            if details is not None:
                scores.append((index, margin, original in fields, original in moving))
            if (
                disputed is not None
                and -2 < margin < 1
                and original in fixed
                and row.confidence >= 0.85
            ):
                disputed.add(len(result))
            if margin <= 0 or row.box.angle_deg > box_angle_limit(row.box, 12):
                rejected.append((row.text, row.box.cx, row.box.cy, "layer"))
                continue
            kept.append(replace(row, presence=strength))
        if details is not None:
            details.append({"rejected": rejected, "scores": scores})
        result.append(kept)
    return result
