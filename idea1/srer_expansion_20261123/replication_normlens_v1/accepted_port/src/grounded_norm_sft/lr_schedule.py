"""Warmup (5%) then cosine learning-rate factor, indexed by 0-based optimizer update u.

Implementation-defined detail (frozen with Seal A): W = ceil(0.05 T); factor = (u+1)/W for u < W,
else 0.5 (1 + cos(pi (u - W) / (T - W))). The first update has a nonzero rate and no update is
spent at lr 0. Identical across arms for the same T.
"""

from __future__ import annotations

import math

from .constants import WARMUP_FRACTION


def warmup_steps(total: int) -> int:
    return max(1, math.ceil(WARMUP_FRACTION * total))


def lr_factor(update: int, total: int) -> float:
    if not 0 <= update < total:
        raise ValueError("update index out of range")
    w = warmup_steps(total)
    if update < w:
        return (update + 1) / w
    return 0.5 * (1.0 + math.cos(math.pi * (update - w) / max(1, total - w)))
