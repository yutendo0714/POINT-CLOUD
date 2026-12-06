"""Decoder-reproducible candidate neighbourhoods for occupied voxels of one hierarchy level.

All candidates are computed from integer voxel coordinates (+ the known sensor origin) only, with
stable sorts, so encoder and decoder obtain identical graphs. Candidate generation follows the
"serialisation window" idea (PTv3; GLIC's local window): order the voxels along a 1-D curve and take
the +-W nearest positions in that order.

  * Cartesian (local) candidates: windows in Morton order (ELiC levels are already Morton-sorted) and
    in a shifted Morton order (reduces Z-curve boundary misses), re-ranked by Euclidean distance.
  * Scan (cross-ring) candidates: windows in a range-image *column-major* order (azimuth column, then
    elevation). Voxels adjacent in this order sit at the same azimuth on neighbouring laser rings,
    which is where the context missing from 3x3x3 / 8^3 neighbourhoods lives (docs/analysis/ANA-0001).
"""
from __future__ import annotations

import math

import torch

from pcc.models.elic.morton import morton3_code


def _window_from_order(order: torch.Tensor, W: int) -> torch.Tensor:
    """Given a permutation `order` (position -> node), return (N, 2W) node indices of the +-W neighbours
    of every node in that order (-1 where the window leaves the sequence)."""
    N = order.numel()
    pos = torch.empty_like(order)
    pos[order] = torch.arange(N, device=order.device)
    offs = torch.cat([torch.arange(-W, 0, device=order.device), torch.arange(1, W + 1, device=order.device)])
    p = pos[:, None] + offs[None, :]
    valid = (p >= 0) & (p < N)
    out = order[p.clamp(0, N - 1)]
    return torch.where(valid, out, torch.full_like(out, -1))


def morton_order(coords: torch.Tensor, shift: int = 0) -> torch.Tensor:
    code = morton3_code((coords.long() + shift))
    return torch.argsort(code, stable=True)


def spherical(coords: torch.Tensor, origin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Range (voxels), azimuth and elevation (rad) of voxel centres w.r.t. the sensor origin."""
    d = coords.float() + 0.5 - origin[None, :]
    rxy = torch.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
    rng = torch.sqrt(rxy ** 2 + d[:, 2] ** 2).clamp_min(1e-6)
    az = torch.atan2(d[:, 1], d[:, 0])
    el = torch.atan2(d[:, 2], rxy)
    return rng, az, el


def column_major_order(az: torch.Tensor, el: torch.Tensor, col_deg: float) -> torch.Tensor:
    """Sort by (azimuth column, elevation): neighbours in this order lie on adjacent rings."""
    col = torch.floor((az + math.pi) / math.radians(col_deg)).long()
    o1 = torch.argsort(el, stable=True)
    o2 = torch.argsort(col[o1], stable=True)
    return o1[o2]


def dedup_rows(idx: torch.Tensor) -> torch.Tensor:
    """Mark repeated indices within each row (and the row's own index) as -1."""
    N = idx.shape[0]
    s, perm = torch.sort(idx, dim=1, stable=True)
    dup = torch.zeros_like(s, dtype=torch.bool)
    dup[:, 1:] = s[:, 1:] == s[:, :-1]
    self_ = s == torch.arange(N, device=idx.device)[:, None]
    s = torch.where(dup | self_, torch.full_like(s, -1), s)
    out = torch.empty_like(idx)
    out.scatter_(1, perm, s)
    return out


def nearest_by_distance(coords: torch.Tensor, cand: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the k candidates closest in Euclidean distance (ties -> lower candidate slot).
    Returns (idx (N,k) with -1 padding, squared distance (N,k) with +inf padding)."""
    valid = cand >= 0
    c = coords.long()
    diff = c[cand.clamp_min(0)] - c[:, None, :]
    d2 = (diff * diff).sum(-1).float()
    d2 = torch.where(valid, d2, torch.full_like(d2, float("inf")))
    d2s, order = torch.sort(d2, dim=1, stable=True)
    k = min(k, cand.shape[1])
    idx = torch.gather(cand, 1, order[:, :k])
    d2s = d2s[:, :k]
    idx = torch.where(torch.isinf(d2s), torch.full_like(idx, -1), idx)
    return idx, d2s


def global_lattice(N: int, k: int, device) -> torch.Tensor:
    """GLIC's global (strided) sampling for sparse voxels: k nodes evenly spaced along the Morton order,
    i.e. spread over the whole scene. The same set serves every node, so it is returned once, shape (k,)."""
    return torch.unique(torch.linspace(0, N - 1, steps=min(k, N), device=device).round().long())


@torch.no_grad()
def build_candidates(coords: torch.Tensor, origin: torch.Tensor | None, *, k_local: int = 16,
                     morton_window: int = 16, morton_shift: int = 1, scan_window: int = 8,
                     col_deg: float = 0.4, use_local: bool = True, global_k: int = 0) -> dict:
    """Candidate set of one level.

    Returns dict with
      cand  : (N, M) int64 per-node candidates (-1 = padding)
              = [k_local Cartesian neighbours] + [2*scan_window scan neighbours]
      local : (N, M) bool, True for Cartesian-local candidates
      glob  : (G,) int64 global lattice shared by all nodes, or None (scored with one matmul downstream)
      rng, az, el : (N,) spherical coordinates (if origin is given)
    """
    N, dev = coords.shape[0], coords.device
    parts, local_n = [], 0
    if use_local:
        wins = [_window_from_order(torch.arange(N, device=dev), morton_window)]  # input is Morton-sorted
        if morton_shift:
            wins.append(_window_from_order(morton_order(coords, shift=morton_shift), morton_window))
        local_idx, _ = nearest_by_distance(coords, dedup_rows(torch.cat(wins, dim=1)), k_local)
        parts.append(local_idx)
        local_n = local_idx.shape[1]
    out = dict(glob=global_lattice(N, global_k, dev) if global_k > 0 else None)
    if origin is not None:
        rng, az, el = spherical(coords, origin)
        out.update(rng=rng, az=az, el=el)
        if scan_window > 0:
            parts.append(_window_from_order(column_major_order(az, el, col_deg), scan_window))
    if parts:
        cand = dedup_rows(torch.cat(parts, dim=1)) if len(parts) > 1 else parts[0]
    elif out["glob"] is not None:
        cand = torch.full((N, 0), -1, dtype=torch.long, device=dev)
    else:
        raise ValueError("empty candidate set (use_local=False, no scan window, global_k=0)")
    is_local = torch.zeros_like(cand, dtype=torch.bool)
    is_local[:, :local_n] = cand[:, :local_n] >= 0
    out.update(cand=cand, local=is_local)
    return out
