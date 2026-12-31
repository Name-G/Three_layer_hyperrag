"""Structural features for the path scorer.

This module implements the DDE structural encoder used by the path scorer:
topic indicators are propagated forward and backward along the candidate
triplets for three hops, and the concatenated per-hop averages form the
per-entity structural feature.
"""
from __future__ import annotations

import numpy as np

HID = 3


def dde_features(triplets, topics, hops=HID):
    """Encode each entity by propagating topic indicators along triplets.

    Args:
        triplets: iterable of ``(head, hyperedge, tail)`` triples.
        topics: entity names treated as topic seeds.
        hops: number of propagation hops.

    Returns:
        Mapping ``{entity_name: np.ndarray}`` with ``2 ** (hops + 1) - 1``
        feature dimensions per entity.
    """
    ents = sorted({h for h, _, _ in triplets} | {t for _, _, t in triplets})
    idx = {e: i for i, e in enumerate(ents)}
    n = len(ents)
    x = np.zeros((n, 1), dtype=np.float32)
    for e in topics:
        if e in idx:
            x[idx[e], 0] = 1.0
    feats, cur = [x], x
    for _ in range(hops):
        nf, nb = np.zeros_like(cur), np.zeros_like(cur)
        df, db = np.zeros((n, 1)), np.zeros((n, 1))
        for h, r, t in triplets:
            nf[idx[t]] += cur[idx[h]]
            df[idx[t]] += 1
            nb[idx[h]] += cur[idx[t]]
            db[idx[h]] += 1
        cur = np.concatenate([nf / np.clip(df, 1, None), nb / np.clip(db, 1, None)], axis=1)
        feats.append(cur)
    ef = np.concatenate(feats, axis=1)
    return {e: ef[i] for e, i in idx.items()}


def make_features(triplets, topics, mode="dde"):
    """Return DDE structural features for each entity in ``triplets``."""
    if mode != "dde":
        raise ValueError(f"unsupported structural feature mode: {mode}")
    return dde_features(triplets, topics)
