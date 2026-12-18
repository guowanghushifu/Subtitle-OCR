"""Literal subtitle comparison on intervals annotated from the source video."""

from __future__ import annotations

from bisect import bisect_left

import numpy as np


def ordered_matches(truth, results, threshold=0.5):
    """Ordered one-to-one alignment. Maximize count, then summed IoU.

    Only overlapping pairs can be chosen. The prefix tree stores the best
    path ending before output j; updates for one reference are simultaneous.
    """
    tree = [(0, 0.0, -1)] * (len(results) + 1)
    links = []

    def prefix(j):
        best = (0, 0.0, -1)
        while j:
            best = max(best, tree[j])
            j -= j & -j
        return best

    starts = [x for x, _, _ in results]
    ends = [y for _, y, _ in results]
    if starts != sorted(starts) or ends != sorted(ends):
        raise ValueError("Outputs must be in timeline order")
    for i, (a, b, _) in enumerate(truth):
        pending = []
        for j in range(bisect_left(ends, a), bisect_left(starts, b)):
            x, y, _ = results[j]
            overlap = min(b, y) - max(a, x)
            if overlap <= 0:
                continue
            iou = overlap / (max(b, y) - min(a, x))
            if iou + 1e-9 < threshold:
                continue
            count, total, prev = prefix(j)
            links.append((i, j, prev))
            pending.append((j + 1, (count + 1, total + iou, len(links) - 1)))
        for pos, score in pending:
            while pos < len(tree):
                tree[pos] = max(score, tree[pos])
                pos += pos & -pos
    _, _, link = prefix(len(results))
    path = []
    while link >= 0:
        i, j, link = links[link]
        path.append((i, j))
    return list(reversed(path))


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def union(intervals):
    result = []
    for x, y in sorted(intervals):
        if result and x <= result[-1][1]:
            result[-1] = (result[-1][0], max(y, result[-1][1]))
        elif y > x:
            result.append((x, y))
    return result


def summary(truth, results, fps, duration):
    pairs = ordered_matches(truth, results)
    chosen = {i: j for i, j in pairs}
    used = set(chosen.values())
    chars = sum(len(t) for _, _, t in truth)
    edits = sum(
        edit_distance(t, results[chosen[i]][2] if i in chosen else "")
        for i, (_, _, t) in enumerate(truth)
    )
    edits += sum(len(t) for j, (_, _, t) in enumerate(results) if j not in used)
    false = union(
        (x, y)
        for x, y, _ in results
        if not any(2 * (min(b, y) - max(a, x)) >= min(b - a, y - x) for a, b, _ in truth)
    )
    false_sec = sum(y - x for x, y in false) / fps
    lengths = [y - x for x, y in union((a, b) for a, b, _ in truth)]
    blank = max(0.0, duration - sum(lengths) / fps)
    predicted = union((a, b) for a, b, _ in results)
    covered = union((a, b) for a, b, _ in truth)
    leaked = sum(b - a for a, b in predicted) - sum(
        max(0.0, min(b, y) - max(a, x)) for a, b in predicted for x, y in covered
    )
    # An annotated interval touching a window limit may be clipped.
    natural = [
        abs(truth[i][k] - results[j][k]) * 1000 / fps
        for i, j in pairs
        for k in (0, 1)
        if 0 < truth[i][k] < duration * fps - 1e-6
    ]
    return {
        "pairs": pairs,
        "exact": sum(truth[i][2] == results[j][2] for i, j in pairs),
        "missing": len(truth) - len(pairs),
        "edits": edits,
        "characters": chars,
        "cer": edits / chars if chars else None,
        "false_seconds": false_sec,
        "false_seconds_per_hour": false_sec * 3600 / duration,
        "longest_false_seconds": max((y - x for x, y in false), default=0.0) / fps,
        "blank_fraction": max(0.0, leaked) / (fps * blank) if blank > 1e-6 else None,
        "natural_ms_p50_p95": np.percentile(natural, [50, 95]).tolist() if natural else None,
    }
