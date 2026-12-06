"""Per-node degree (number of graph neighbours) allocation — GLIC's "adaptive connectivity" for 3D.

GLIC: k_i = top_k * c_i / mean(c) with c = Sobel-gradient RMS of the features, range-compressed by
diff_scale (c <- mu + (c - mu) / s), clamped to [1, #candidates]. Here c_i can be:
  uniform      : 1 (plain kNN baseline)
  feature      : RMS feature difference to the local (Cartesian) neighbours  (GLIC's Sobel analogue)
  parent_bits  : bits spent on the node's parent occupancy code (compression-specific, decoder-known)
  range        : distance to the sensor (naive baseline that adaptive degree must beat)
  sparsity     : mean distance to the local neighbours (isolated voxels get more edges)
  entropy      : predictive entropy (bits) of the node's first occupancy group Q1, from the logits that the
                 core computed before this site (HB-10: more context where the coder is uncertain). Available at
                 the s1 site (after the Q1 prediction; the decoder has the same distribution before decoding Q2);
                 where no Q1 logits exist (s0) it falls back to uniform.
"""
from __future__ import annotations

import torch

POLICIES = ("uniform", "feature", "parent_bits", "range", "sparsity", "entropy")


@torch.no_grad()
def complexity(policy: str, *, x: torch.Tensor, cand: torch.Tensor, local: torch.Tensor,
               coords: torch.Tensor, parent_bits: torch.Tensor | None, rng: torch.Tensor | None,
               q1_logits: torch.Tensor | None = None) -> torch.Tensor:
    N = cand.shape[0]
    if policy == "uniform" or (policy == "entropy" and q1_logits is None):
        return torch.ones(N, device=cand.device)
    if policy == "entropy":
        logp = torch.log_softmax(q1_logits.float(), dim=-1)
        return -(logp.exp() * logp).sum(-1) / 0.6931471805599453 + 0.05   # bits (+ floor: no zero degree mass)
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
