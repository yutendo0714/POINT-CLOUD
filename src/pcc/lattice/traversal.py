"""Voxels along a ray, for coding the range symbol of the lattice coder as "the n-th voxel the predicted ray passes
through" (EXP-0136-0147, the real-codec plan; voxel_segment_rate.py measures its cost).

Voxel grid of the benchmark: voxel v covers [(v - 1/2) posQ, (v + 1/2) posQ) in (mm + 2^17) coordinates. A ray
x(s) = o + s d (metres, s >= 0, d unit). Along axis a, the voxel coordinate is g_a(s) = (1000 x_a(s) + 2^17) / posQ;
the ray leaves a voxel along a when floor(g_a + 1/2) changes. The voxel index along the ray from s = 0 is the number
of such changes, summed over the axes (crossings at the same s on two axes - an edge - count twice; it does not
matter for coding as long as encoder and decoder use the same function).
"""
from __future__ import annotations

import torch

OFF_MM = 131072.0


def _g(o, d, s, posq):
    return ((o + s[..., None] * d) * 1000.0 + OFF_MM) / posq + 0.5


def crossings(o: torch.Tensor, d: torch.Tensor, s: torch.Tensor, posq: float) -> torch.Tensor:
    """Number of voxel faces crossed by the ray between 0 and s (o, d: (N, 3); s: (N,) or (N, K) -> same shape)."""
    if s.dim() == 2:
        g0 = torch.floor(_g(o[:, None], d[:, None], torch.zeros_like(s[:, :1]), posq))   # (N, 1, 3)
        g = torch.floor(_g(o[:, None], d[:, None], s, posq))               # (N, K, 3)
        return (g - g0).abs().sum(-1)
    g0 = torch.floor(_g(o, d, torch.zeros_like(s), posq))
    return (torch.floor(_g(o, d, s, posq)) - g0).abs().sum(-1)


def voxel_at(o: torch.Tensor, d: torch.Tensor, s: torch.Tensor, posq: float) -> torch.Tensor:
    """Integer voxel coordinates of x(s)."""
    return torch.floor(_g(o, d, s, posq)).long()


def s_of_crossing(o: torch.Tensor, d: torch.Tensor, n: torch.Tensor, posq: float, s_max: float = 200.0,
                  iters: int = 48) -> torch.Tensor:
    """Smallest s with crossings(s) >= n (the ray parameter where the n-th voxel begins); bisection, vectorised.
    n: (N,) or (N, K)."""
    lo = torch.zeros_like(n, dtype=o.dtype)
    hi = torch.full_like(lo, s_max)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ge = crossings(o, d, mid, posq) >= n
        hi = torch.where(ge, mid, hi)
        lo = torch.where(ge, lo, mid)
    return hi
