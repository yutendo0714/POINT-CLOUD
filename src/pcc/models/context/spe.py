"""SphericalPE: absolute spherical positional encoding of each node (control for GFA-3D).

Why this control exists (docs/analysis/ANA-0003): at the finest levels a node has ~1 child, and LiDAR
noise is mostly radial while each laser's elevation is fixed. Knowing the node's precise elevation /
azimuth (as SPEM's spherical RoPE does for transformers) may already predict part of the child octant
without any graph. GFA-3D must beat this cheap, graph-free alternative to claim that *neighbours* help.

x <- x + MLP([sin/cos(f_k * el), sin/cos(f_k * az), log2(r)/16]), last layer zero-initialised.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pcc.graph.neighbors import spherical


class SphericalPE(nn.Module):
    def __init__(self, channels: int, n_freq: int = 10, hidden: int = 64):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freq).float(), persistent=False)
        in_dim = 4 * n_freq + 1
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def encode(self, level) -> torch.Tensor:
        key = ("spe", int(self.freqs.numel()))
        if key not in level.cache:
            origin = level.origin()
            if origin is None:
                raise ValueError("SphericalPE needs posq (sensor origin)")
            rng, az, el = spherical(level.coords, origin)
            r_mm = rng * level.voxel_mm  # physical range so that all levels share one encoding
            ang = torch.cat([el[:, None] * self.freqs, az[:, None] * self.freqs], dim=1)
            level.cache[key] = torch.cat([torch.sin(ang), torch.cos(ang),
                                          (torch.log2(r_mm.clamp_min(1.0)) / 16.0)[:, None]], dim=1)
        return level.cache[key]

    def forward(self, x: torch.Tensor, level) -> torch.Tensor:
        return x + self.mlp(self.encode(level).to(x.dtype)).to(x.dtype)

