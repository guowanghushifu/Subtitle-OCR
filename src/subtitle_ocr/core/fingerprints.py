"""Sample visually distinct text shapes for automatic region estimation."""

from __future__ import annotations

from typing import TypeVar

import numpy as np

from .measurements import DetBox

_T = TypeVar("_T")
_EDGE_HASH_DISTINCT_DIST = 10
_MAX_PER_TEXT_SAMPLES = 2
_POPCOUNT8 = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _sample_bucket_items(items: list[_T], max_per_bucket: int) -> list[_T]:
    """Uniformly subsample at most ``max_per_bucket`` items from one cluster bucket."""
    if max_per_bucket <= 0 or not items:
        return []
    if len(items) <= max_per_bucket:
        return list(items)
    if max_per_bucket == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / float(max_per_bucket - 1)
    out: list[_T] = []
    seen_idx: set[int] = set()
    for k in range(max_per_bucket):
        idx = min(len(items) - 1, int(round(k * step)))
        if idx not in seen_idx:
            seen_idx.add(idx)
            out.append(items[idx])
    return out


def edge_hash_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two 64-bit unsigned perceptual edge hashes."""
    return ((int(h1) ^ int(h2)) & 0xFFFFFFFFFFFFFFFF).bit_count()


_MAX_CLUSTER_UNIQUE_INPUTS = 256


def _collect_distinct_hash_samples(
    boxes: list[DetBox],
    max_per_hash: int = 2,
    max_unique: int = _MAX_CLUSTER_UNIQUE_INPUTS,
    min_repeat_hits: int = 2,
) -> list[DetBox]:
    """Prioritize multi-frame repeated visual hashes so brief flashes cannot swamp cues."""
    req_hits = max(2, int(min_repeat_hits))
    buckets: dict[int, list[DetBox]] = {}
    hit_counts: dict[int, int] = {}

    for b in boxes:
        h = int(b.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF
        hit_counts[h] = hit_counts.get(h, 0) + 1
        bucket = buckets.get(h)
        if bucket is None:
            buckets[h] = [b]
        elif len(bucket) < max_per_hash:
            bucket.append(b)

    repeated_hashes = [h for h, cnt in hit_counts.items() if cnt >= req_hits]
    repeated: list[DetBox] = []
    for h in repeated_hashes:
        repeated.extend(buckets[h])

    if len(repeated_hashes) >= 64:
        return _sample_bucket_items(repeated, max_unique * max_per_hash)

    rem = max(0, max_unique - len(repeated_hashes))
    non_repeated: list[DetBox] = []
    for h, cnt in hit_counts.items():
        if cnt < req_hits:
            non_repeated.extend(buckets[h])
    if len(non_repeated) > rem:
        non_repeated = _sample_bucket_items(non_repeated, rem)
    return repeated + non_repeated


def _cluster_by_edge_hash(
    boxes: list[DetBox],
    max_hamming: int = _EDGE_HASH_DISTINCT_DIST,
    max_clusters: int | None = None,
    max_unique_inputs: int | None = _MAX_CLUSTER_UNIQUE_INPUTS,
    min_repeat_hits: int = 2,
) -> list[list[DetBox]]:
    """Group DetBoxes into visual clusters using a capacity-doubling uint64 rep buffer."""
    if not boxes:
        return []

    sampled = (
        _collect_distinct_hash_samples(
            boxes,
            max_per_hash=_MAX_PER_TEXT_SAMPLES,
            max_unique=max_unique_inputs,
            min_repeat_hits=min_repeat_hits,
        )
        if max_unique_inputs is not None and len(boxes) > max_unique_inputs
        else boxes
    )

    exact_buckets: dict[int, list[DetBox]] = {}
    for b in sampled:
        exact_buckets.setdefault(int(b.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF, []).append(b)

    clusters: list[list[DetBox]] = []
    cap = 64
    rep_buf = np.empty(cap, dtype=np.uint64)
    n_reps = 0

    for h, bucket in exact_buckets.items():
        matched = -1
        if n_reps <= 16:
            for idx in range(n_reps):
                if (h ^ int(rep_buf[idx])).bit_count() <= max_hamming:
                    matched = idx
                    break
        else:
            active = rep_buf[:n_reps]
            xored = np.bitwise_xor(active, np.uint64(h)).view(np.uint8).reshape(n_reps, 8)
            dists = _POPCOUNT8[xored].sum(axis=1)
            hits = np.flatnonzero(dists <= max_hamming)
            if hits.size > 0:
                matched = int(hits[0])

        if matched >= 0:
            clusters[matched].extend(bucket)
        else:
            if n_reps == cap:
                cap *= 2
                new_buf = np.empty(cap, dtype=np.uint64)
                new_buf[:n_reps] = rep_buf
                rep_buf = new_buf
            rep_buf[n_reps] = np.uint64(h)
            n_reps += 1
            clusters.append(list(bucket))
            if max_clusters is not None and n_reps >= max_clusters:
                break
    return clusters


def count_distinct_visual_clusters(
    boxes: list[DetBox],
    cap: int = 17,
    max_hamming: int = _EDGE_HASH_DISTINCT_DIST,
) -> int:
    """Count distinct visual edge_hash clusters with O(cap) early exit."""
    if not boxes:
        return 0
    seen_exact: set[int] = set()
    rep_hashes: list[int] = []
    for b in boxes:
        h = int(b.visual.edge_hash) & 0xFFFFFFFFFFFFFFFF
        if h in seen_exact:
            continue
        seen_exact.add(h)
        if any((h ^ rep_h).bit_count() <= max_hamming for rep_h in rep_hashes):
            continue
        rep_hashes.append(h)
        if len(rep_hashes) >= cap:
            return cap
    return len(rep_hashes)


def dedup_boxes_by_visual(
    boxes: list[DetBox],
    max_per_cluster: int = _MAX_PER_TEXT_SAMPLES,
    max_hamming: int = _EDGE_HASH_DISTINCT_DIST,
    min_repeat_hits: int = 2,
) -> list[DetBox]:
    """Cap samples per visual edge_hash cluster so static watermarks cannot dominate."""
    if max_per_cluster <= 0 or not boxes:
        return []
    out: list[DetBox] = []
    for cluster in _cluster_by_edge_hash(
        boxes, max_hamming=max_hamming, min_repeat_hits=min_repeat_hits
    ):
        out.extend(_sample_bucket_items(cluster, max_per_cluster))
    return out
