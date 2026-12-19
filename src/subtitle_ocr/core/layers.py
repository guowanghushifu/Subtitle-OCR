"""Cross-validated subtitle layers. A track, not a frame, is one training case."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import exp, log, pi

import cv2
import numpy as np

from .candidates import (
    Layout,
    _credit_fields,
    _learn,
    _motion,
    _tracks,
    resolve_baselines,
)
from .observations import Reading, Sample
from .text_merger import normalize_for_compare


@dataclass(frozen=True, slots=True)
class Layer(Layout):
    location: tuple[float, ...] = ()
    scale: tuple[float, ...] = ()
    support: int = 0
    groups: int = 0
    gain: float = 0.0

    def residual(self, row: Reading, fragment=False) -> float:
        values = features(row, self.axis)
        # An aligned fragment has no independent horizontal alignment.
        return sum(
            min(25.0, ((value - center) / sigma) ** 2)
            for j, (value, center, sigma) in enumerate(zip(values, self.location, self.scale))
            if not (j == 0 and fragment)
        )


def features(row, axis):
    b = row.box
    return getattr(b, axis), b.cy, b.bh, b.visual.outline_score, b.visual.contrast / 255


def card_tracks(samples):
    """Never propagate a card between tracks just because positions overlap."""
    fields = set()
    for sample in samples:
        fields.update(_credit_fields(sample.readings))
    result = set()
    for track in _tracks(samples):
        if any(row in fields for _, row in track):
            result.update(row for _, row in track)
    return result


def _fit(seed, rows, groups):
    features_by_row = np.array([features(r, seed.axis) for r in rows])
    loc = np.median(features_by_row, axis=0)
    mad = np.median(np.abs(features_by_row - loc), axis=0)
    h = float(loc[2])
    # Lower bounds account for DB polygon jitter and HDR/scene variation.
    scale = np.maximum(1.4826 * mad, [0.009, 0.045 * h, 0.085 * h, 0.14, 0.20])
    return Layer(
        seed.axis,
        float(loc[0]),
        h,
        float(loc[4] * 255),
        seed.bands,
        seed.peripheral,
        tuple(map(float, loc)),
        tuple(map(float, scale)),
        len(rows),
        len(set(groups)),
    )


def _proposals(cases):
    remaining = list(cases)
    layers = []
    while remaining:
        seed = _learn([r for _, r in remaining])
        if not seed:
            break
        aligned = [(g, r) for g, r in remaining if seed.distance(r) <= 0.035]
        # Estimate distinct baselines, including companion rows with the same axis.
        bins = defaultdict(list)
        for group, row in aligned:
            cell = round(row.box.cy / (seed.height * 0.18))
            for i in range(cell - 1, cell + 2):
                bins[i].append((group, row))
        if not bins:
            break
        cluster = max(bins.values(), key=len)
        used = {r for _, r in cluster}
        remaining = [(g, r) for g, r in remaining if r not in used]
        if len({r.text for r in used}) < 3:
            continue
        layer = _fit(seed, list(used), [g for g, _ in cluster])
        layers.append(layer)
    return layers


def _predict(layers, test, n):
    # Broad uniform component over normalized measurements. The remaining
    # mixture mass scales with the fraction of tracks explained in training.
    mass = sum(layer.support for layer in layers)
    weight = 1 / max(n, mass * 1.25)
    density = np.full(len(test), 1 - mass * weight)
    for layer in layers:
        norm = (2 * pi) ** 2.5 * np.prod(layer.scale)
        d = np.array([layer.residual(r) for _, r in test])
        density += weight * layer.support * np.exp(-0.5 * d) / norm
    return np.log(density)


def learn_layers(samples: list[Sample]) -> tuple[Layout, ...]:
    samples = resolve_baselines(samples)
    moving, fixed = _motion(samples)
    excluded = card_tracks(samples)
    tracks = []
    for track in _tracks(samples):
        reliable = [
            (t, r) for t, r in track if r in fixed and r not in excluded and r.confidence >= 0.75
        ]
        if reliable:
            tracks.append(reliable[len(reliable) // 2])
    if not tracks:
        return ()
    # Do not train on one occurrence of a persistent logo and validate on another.
    tracks.sort(key=lambda item: item[0])
    span = max(1, tracks[-1][0] - tracks[0][0])
    block = max(2, span / 36)
    cases = []
    seen = set()
    for time, row in tracks:
        identity = (normalize_for_compare(row.text), round(row.box.cx * 20), round(row.box.cy * 10))
        if identity not in seen:
            seen.add(identity)
            cases.append((int((time - tracks[0][0]) / block), row))
    # A short extract cannot validate a complex model. Keep its loose geometry
    # prior independent of confidence in a style fitted on a single scene.
    # Even a single fitted component needs two parameters per feature
    # and one mixture weight in each training fold.
    parameters = 2 * len(features(cases[0][1], "cx")) + 1
    if len({g for g, _ in cases}) < 3 or any(
        sum(g % 3 != fold for g, _ in cases) <= parameters for fold in range(3)
    ):
        return tuple(_sparse_layouts(samples, fixed - excluded))
    layers = _proposals(cases)
    # Match by geometry, not by rank. The two rows of a bilingual layer
    # can exchange frequency rank in a different fold.
    improvements = defaultdict(list)
    for fold in range(3):
        train = [(g, r) for g, r in cases if g % 3 != fold]
        test = [(g, r) for g, r in cases if g % 3 == fold]
        if not test or not train:
            continue
        models = _proposals(train)
        matched = []
        previous = np.zeros(len(test))
        for rank, target in enumerate(layers):

            def distance(m, target=target):
                return (
                    abs(m.anchor - target.anchor) / 0.035
                    + abs(m.location[1] - target.location[1]) / (0.3 * target.height)
                    + abs(m.height - target.height) / (0.35 * target.height)
                )

            compatible = [m for m in models if m.axis == target.axis and distance(m) < 1.5]
            if not compatible:
                continue
            model = min(compatible, key=distance)
            models.remove(model)
            matched.append(model)
            score = _predict(matched, test, len(train))
            by_group = defaultdict(list)
            for (group, _), delta in zip(test, score - previous):
                by_group[group].append(delta)
            # BIC penalty for five locations, five scales and a mixture weight.
            penalty = 0.5 * parameters * log(len(train)) / len(train)
            gain = sum(sum(v) / len(v) for v in by_group.values()) / len(by_group)
            improvements[rank].append(float(gain - penalty))
            previous = score
    chosen = []
    for rank, layer in enumerate(layers):
        gains = improvements[rank]
        if layer.groups < 3 or len(gains) < 2 or sum(g > 0 for g in gains) < 2 or sum(gains) <= 0:
            continue
        chosen.append(replace(layer, gain=sum(gains) / len(gains)))
    overlays = independent_overlays(samples, chosen, moving, excluded)
    return tuple(p for i, p in enumerate(chosen) if i not in overlays)


def independent_overlays(samples, layers, moving, fields):
    """Look for a locally confined style embedded in a separate moving layout.

    Learn on public exposures only. A second dialogue position or a companion
    baseline should survive even when some of its frames contain credits.
    """
    if len(layers) < 2 or layers[0].groups < 3:
        return set()
    primary = layers[0]
    excluded = set()
    for index, model in enumerate(layers[1:], 1):
        if model.groups * 3 >= primary.groups:
            continue
        # A same-style position change is not evidence of an unrelated layer.
        if abs(model.height - primary.height) <= 3 * primary.scale[2]:
            continue
        support, context, paired = set(), set(), set()
        for sample in samples:
            for row in sample.readings:
                if model.distance(row) > 3 * model.scale[0] or model.residual(row) > 15:
                    continue
                # Correlated copies of a label may not outweigh distinct lines.
                key = normalize_for_compare(row.text)
                if not key:
                    continue
                support.add(key)
                other = [r for r in sample.readings if r is not row]
                if any(primary.residual(r) < 10 for r in other):
                    paired.add(key)
                if sum(r in moving or r in fields for r in other) >= 2:
                    context.add(key)
        if len(support) >= 3 and len(context) * 2 > len(support) and len(paired) * 2 < len(support):
            excluded.add(index)
    return excluded


def _sparse_layouts(samples, fixed):
    from .candidates import _layouts

    return _layouts(samples, fixed)


def screen_motion(samples, candidates):
    """Test whether disputed strokes follow the surrounding scene.

    Estimate translation from the two flanks outside a track, then test
    screen-registered edge support against the displaced support. Flat
    flanks, cuts and ambiguous matches have no effect.
    """
    screens = {s.timestamp_sec: s.screen for s in samples}
    result = {}
    for track in _tracks(samples):
        if len(track) < 2 or not any(r in candidates for _, r in track):
            continue
        first_t, ref = track[0]
        last_t, _ = track[min(3, len(track) - 1)]
        a, b = screens[first_t], screens[last_t]
        if a is None or b is None or ref.edges is None or len(ref.edges) < 24:
            continue
        if a.size != 6912 or b.size != 6912:
            continue
        a, b = (np.unpackbits(m).reshape(72, 768) for m in (a, b))
        x1, x2 = round(ref.box.x1 * 768), round(ref.box.x2 * 768)
        y1, y2 = round(ref.box.y1 * 72), round(ref.box.y2 * 72)
        offsets = []
        for x, y in ((max(0, x1 - 48), x1), (x2, min(768, x2 + 48))):
            strip = a[y1:y2, x:y]
            if strip.shape[1] < 12 or np.count_nonzero(strip) < 32:
                continue
            left, top = max(0, x - 16), max(0, y1 - 8)
            scores = cv2.matchTemplate(b[top : y2 + 8, left : y + 16], strip, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (u, v) = cv2.minMaxLoc(scores)
            if peak > 0.55:
                offsets.append((u + left - x, v + top - y1))
        if not offsets or len(set(offsets)) != 1:
            continue
        dx, dy = offsets[0]
        if abs(dx) + abs(dy) < 2:
            continue
        yy, xx = np.divmod(ref.edges.astype(np.int32), 768)
        valid = (xx + dx >= 0) & (xx + dx < 768) & (yy + dy >= 0) & (yy + dy < 72)
        if valid.mean() < 0.75:
            continue
        yy, xx = yy[valid], xx[valid]
        advantage = float(b[yy, xx].mean() - b[yy + dy, xx + dx].mean())
        if abs(advantage) > 0.25:
            result.update({r: advantage for _, r in track})
    return result


def ownership(row, layers, *, fragment, card, moving, motion=0.0):
    """Competing costs on the same pixels, in units of robust squared deviation."""
    scores = []
    for layer in layers:
        d = layer.residual(row, fragment)
        if not fragment and layer.axis == "cx" and row.box.x1 < layer.anchor < row.box.x2:
            # Censor one-sided detection errors. The fine pass will check
            # both possible symmetric extents against the actual strokes.
            d = min(d, layer.residual(row, True) + 8.0)
        # Rejecting a strong stylistic match needs corroborating evidence.
        # A multi-column arrangement alone cannot veto a foreground caption.
        opposition = 6.0 * card + 12.0 * moving - 12.0 * motion
        penalty = max(0.0, 2 * log(layers[0].support / layer.support))
        scores.append(0.5 * (15 - d - opposition - penalty))
    best = max(range(len(scores)), key=scores.__getitem__)
    return best, scores[best], 1 / (1 + exp(-scores[best]))
