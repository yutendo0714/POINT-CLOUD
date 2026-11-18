"""Per-node degree (number of graph neighbours) allocation — GLIC's "adaptive connectivity" for 3D.

GLIC: k_i = top_k * c_i / mean(c) with c = Sobel-gradient RMS of the features, range-compressed by
diff_scale (c <- mu + (c - mu) / s), clamped to [1, #candidates]. Here c_i can be:
  uniform      : 1 (plain kNN baseline)
  feature      : RMS feature difference to the local (Cartesian) neighbours  (GLIC's Sobel analogue)
  parent_bits  : bits spent on the node's parent occupancy code (compression-specific, decoder-known)
  range        : distance to the sensor (naive baseline that adaptive degree must beat)
  sparsity     : mean distance to the local neighbours (isolated voxels get more edges)
"""
from __future__ import annotations

import torch

POLICIES = ("uniform", "feature", "parent_bits", "range", "sparsity")


@torch.no_grad()
def complexity(policy: str, *, x: torch.Tensor, cand: torch.Tensor, local: torch.Tensor,
               coords: torch.Tensor, parent_bits: torch.Tensor | None, rng: torch.Tensor | None) -> torch.Tensor:
    N = cand.shape[0]
    if policy == "uniform":
        return torch.ones(N, device=cand.device)
    if policy in ("feature", "sparsity"):  # both are properties of the node's *local* neighbourhood
        cols = local.any(dim=0)
        cand, local = cand[:, cols], local[:, cols]
    if policy == "feature":
        m = local & (cand >= 0)
        msd = torch.empty(N, device=cand.device)
        # chunked: the (rows, M, C) difference tensor is the memory peak of graph building (~64 MB per chunk)
        step = max(1024, (1 << 24) // max(1, cand.shape[1] * x.shape[1]))
        for s in range(0, N, step):
            e = min(N, s + step)
            diff = x[cand[s:e].clamp_min(0)].float() - x[s:e, None, :].float()
            msd[s:e] = (diff.pow(2).mean(-1) * m[s:e]).sum(1) / m[s:e].sum(1).clamp_min(1)
        return msd.sqrt()
    if policy == "parent_bits":
        return torch.ones(N, device=cand.device) if parent_bits is None else parent_bits.float() + 0.1
    if policy == "range":
        if rng is None:
            raise ValueError("range policy needs the sensor origin (posq)")
        return rng.float()
    if policy == "sparsity":
        m = local & (cand >= 0)
        d = (coords[cand.clamp_min(0)].float() - coords[:, None, :].float()).norm(dim=-1)
        return (d * m).sum(1) / m.sum(1).clamp_min(1)
    raise ValueError(f"unknown degree policy {policy!r}; choose from {POLICIES}")


@torch.no_grad()
def allocate(c: torch.Tensor, k_mean: float, n_valid: torch.Tensor, diff_scale: float = 1.5,
             k_min: int = 1) -> torch.Tensor:
    """k_i = round(k_mean * c'_i / mean(c')), c' = mu + (c - mu) / diff_scale, clamped to [k_min, n_valid]."""
    c = c.float()
    mu = c.mean()
    c = (mu + (c - mu) / diff_scale).clamp_min(1e-6)
    k = torch.round(k_mean * c / c.mean()).long().clamp_min(k_min)
    return torch.minimum(k, n_valid.long())
