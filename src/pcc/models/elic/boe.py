"""Bag-of-Encoders centres (port of upstream BoE_cluster.py, minus the t-SNE plot).

For every training frame (no augmentation, posQ=4 -> 16-bit), the normalised 32-bin histogram of the two
4-bit occupancy symbols (Q1 = O & 0xF, Q2 = O >> 4) is collected at bit-depth levels 7..15 and clustered
with k-means (K clusters). Levels <= 6 always use the base network.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans

from .model import ELiC


@torch.no_grad()
def level_histograms(bxyz: torch.Tensor, min_bitdepth: int = 7) -> list[tuple[int, torch.Tensor]]:
    out = []
    for i, (_, x_O) in enumerate(ELiC.build_hierarchy(bxyz)):
        b = 2 + i
        if b < min_bitdepth:
            continue
        h0 = torch.bincount((x_O & 0xF).int().view(-1), minlength=16)
        h1 = torch.bincount((x_O >> 4).int().view(-1), minlength=16)
        h = torch.cat([h0, h1]).float()
        out.append((b, h / h.sum()))
    return out


def fit_centers(hists: np.ndarray, K: int = 5, seed: int = 0) -> np.ndarray:
    km = KMeans(n_clusters=K, random_state=seed, n_init="auto")
    km.fit(hists.astype(np.float32))
    return km.cluster_centers_.astype(np.float32)
