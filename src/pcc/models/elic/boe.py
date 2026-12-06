"""Bag-of-Encoders centres (port of upstream BoE_cluster.py, minus the t-SNE plot).

For every training frame (no augmentation, posQ=4 -> 16-bit), the normalised 32-bin histogram of the two
4-bit occupancy symbols (Q1 = O & 0xF, Q2 = O >> 4) is collected at bit-depth levels 7..15 and clustered
with k-means (K clusters). Levels <= 6 always use the base network.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans

from .model import ELiC, occupancy_luts, split_occupancy


@torch.no_grad()
def level_histograms(bxyz: torch.Tensor, min_bitdepth: int = 7,
                     grouping: str = "nibble") -> list[tuple[int, torch.Tensor]]:
    lut = None if grouping == "nibble" else occupancy_luts(grouping)[0].to(bxyz.device)
    out = []
    for i, (_, x_O) in enumerate(ELiC.build_hierarchy(bxyz)):
        b = 2 + i
        if b < min_bitdepth:
            continue
        if grouping == "nibble":
            s0, s1 = x_O & 0xF, x_O >> 4
        else:   # the same Q1 / Q2 split as the coder (HB-48)
            s0, s1 = split_occupancy(x_O, grouping, lut)
        h0 = torch.bincount(s0.int().view(-1), minlength=16)
        h1 = torch.bincount(s1.int().view(-1), minlength=16)
        h = torch.cat([h0, h1]).float()
        out.append((b, h / h.sum()))
    return out


def fit_centers(hists: np.ndarray, K: int = 5, seed: int = 0) -> np.ndarray:
    km = KMeans(n_clusters=K, random_state=seed, n_init="auto")
    km.fit(hists.astype(np.float32))
    return km.cluster_centers_.astype(np.float32)
