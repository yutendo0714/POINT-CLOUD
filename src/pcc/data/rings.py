"""Laser-ring recovery for KITTI / SemanticKITTI scans (no ring channel in the .bin files).

KITTI stores each scan ring by ring (ordered by decreasing elevation), each ring as one azimuth sweep.
A new ring starts where the normalised azimuth jumps forward by more than half a turn. Points straddling
the +-180 deg seam produce tiny spurious segments (3-5 points) between rings; segments shorter than
`min_size` are merged into the following ring.

Validated on 182 scans of sequence 00: always 65 segments (64 lasers + one partial ring at the start of the
scan), 88% with strictly decreasing median elevation. Good enough to synthesise sparser sensors by keeping
every k-th ring (sensor-sparsity experiments).
"""
from __future__ import annotations

import numpy as np


def recover_kitti_rings(xyz: np.ndarray, min_size: int = 64) -> np.ndarray:
    """Ring index (0 = top ring) per point, assuming KITTI's native point order."""
    px = 0.5 * (-np.arctan2(xyz[:, 1], xyz[:, 0]) / np.pi + 1.0)
    starts = np.concatenate([[0], np.nonzero(np.diff(px) > 0.5)[0] + 1])
    sizes = np.diff(np.concatenate([starts, [len(xyz)]]))
    # merge spurious short segments into the next segment: drop their start boundary
    keep = sizes >= min_size
    keep[0] = True
    # a short segment's points join the following segment -> remove the *next* boundary instead
    starts_kept = []
    pending = None
    for s, k in zip(starts, keep):
        if pending is not None:
            starts_kept.append(pending)
            pending = None
            continue
        if k:
            starts_kept.append(s)
        else:
            pending = s  # short segment: it starts the next ring
    if pending is not None:
        starts_kept.append(pending)
    starts_kept = np.unique(np.asarray(starts_kept, dtype=np.int64))
    ring = np.zeros(len(xyz), dtype=np.int64)
    ring[starts_kept[1:]] = 1
    return np.cumsum(ring)


def thin_rings(xyz: np.ndarray, keep_every: int, offset: int = 0, min_size: int = 64) -> np.ndarray:
    """Boolean mask keeping every `keep_every`-th recovered ring (e.g. 2 -> ~32 rings from 64)."""
    if keep_every <= 1:
        return np.ones(len(xyz), dtype=bool)
    ring = recover_kitti_rings(xyz, min_size)
    return (ring % keep_every) == offset
