"""The previous scan rendered from this scan's sensor (HB-143, 2026-12-10): the temporal acquisition graph as a mesh.

The octree's previous-scan prior (prev.py, EXP-0178) counts the previous scan's voxels near each child: -0.6..-0.7% on A.
The samples move with the car - the previous rings meet the ground (and walls) at other places than this scan's rings -
so the previous voxel is rarely this scan's voxel. Here the decoded previous scan is its own acquisition graph: its cones
(the previous scan's side information) give each decoded point its laser, the azimuth its column (a range image, the
front-most point per cell), and each vertical edge (a cell to the nearest filled cell above it, no depth jump) is a piece
of the previous surface. Moved by the pose and cut by this scan's cones, each edge gives the points where this scan's
lasers meet that surface. Everything is on the decoder side (the decoded previous scan, the pose, both scans' cones).

First pass (scripts/analysis/render_prev_firstpass.py, 08, ground-truth poses): along this scan's rays the rendered range
is closer than the nearest raw previous point on the ground (median 36..62 vs 69..87 mm) and at 15-30 m (57..113 vs
91..136 mm); at posQ 32 a rendered point's voxel is occupied 2.5x as often as a raw previous voxel (0.15 vs 0.06).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from pcc.lattice.sensor import tproxy, undo_motion

OFF_MM = 131072.0


def render_prev(prev_dec: np.ndarray, pm: np.ndarray, pa: np.ndarray, pc: np.ndarray, T: np.ndarray, m: np.ndarray,
                a: np.ndarray, c: np.ndarray, nbins: int = 2048, rel_gap: float = 0.3, abs_gap: float = 0.6,
                max_dr: int = 3) -> np.ndarray:
    """Points where this scan's lasers meet the decoded previous scan's surface, in this scan's file frame (metres).
    prev_dec: the decoded previous scan (its own file frame); pm / pa / pc: its motion and cones; T: previous -> this
    file frame; m / a / c: this scan's motion and cones."""
    if len(prev_dec) < 2:
        return np.zeros((0, 3))
    tp = tproxy(np.arctan2(prev_dec[:, 1], prev_dec[:, 0]))
    qp = undo_motion(pm, prev_dec, tp)                                 # previous sensor frame
    okp = np.isfinite(pa) & np.isfinite(pc)
    ap, cp = pa[okp], pc[okp]
    K = len(ap)
    rho_p = np.hypot(qp[:, 0], qp[:, 1])
    lp = np.abs(qp[:, 2:3] - (ap[None] * rho_p[:, None] + cp[None])).argmin(1)
    rank = np.empty(K, dtype=np.int64)
    rank[np.argsort(ap)] = np.arange(K)                                # lasers ordered by elevation
    col = np.floor((np.arctan2(qp[:, 1], qp[:, 0]) + np.pi) / (2 * np.pi) * nbins).astype(np.int64) % nbins
    cell = rank[lp] * nbins + col
    o = np.lexsort((rho_p, cell))                                      # front-most point per cell
    keep = o[np.r_[True, np.diff(cell[o]) != 0]]
    grid = np.full(K * nbins, -1, dtype=np.int64)
    grid[cell[keep]] = keep
    # each filled cell to the nearest filled cell above it: rows r+1..r+max_dr, columns b, b-1, b+1 (coarse decodes
    # leave many cells empty: at posQ 64 a voxel holds several returns)
    r0, b0 = cell[keep] // nbins, cell[keep] % nbins
    i2 = np.full(len(keep), -1, dtype=np.int64)
    for dr in range(1, max_dr + 1):
        for db in (0, -1, 1):
            rr, bb = r0 + dr, (b0 + db) % nbins
            cand = np.where(rr < K, grid[np.minimum(rr, K - 1) * nbins + bb], -1)
            take = (i2 < 0) & (cand >= 0)
            i2[take] = cand[take]
    ok = i2 >= 0
    i1, i2 = keep[ok], i2[ok]
    r1, r2 = rho_p[i1], rho_p[i2]
    ok = np.abs(r1 - r2) <= np.maximum(abs_gap, rel_gap * np.minimum(r1, r2))   # no depth jump
    i1, i2 = i1[ok], i2[ok]
    x = prev_dec @ T[:3, :3].T + T[:3, 3]                              # this scan's file frame
    x1, x2 = x[i1], x[i2]
    okc = np.isfinite(a) & np.isfinite(c)
    a_, c_ = a[okc], c[okc]

    def height(y):
        qy = undo_motion(m, y, tproxy(np.arctan2(y[:, 1], y[:, 0])))
        return qy[:, 2:3] - (a_[None] * np.hypot(qy[:, 0], qy[:, 1])[:, None] + c_[None])

    g1, g2 = height(x1), height(x2)                                    # (E, K) heights above this scan's cones
    e, k = np.nonzero((g1 > 0) != (g2 > 0))
    lam = g1[e, k] / (g1[e, k] - g2[e, k])
    return x1[e] + lam[:, None] * (x2[e] - x1[e])


def _pack(c: torch.Tensor) -> torch.Tensor:
    c = c.long()
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def _unpack(k: torch.Tensor) -> torch.Tensor:
    m = (1 << 21) - 1
    return torch.stack([k >> 42, (k >> 21) & m, k & m], 1)


def cue_voxels(sensor: dict, posq: float, device, mode: str = "render") -> torch.Tensor:
    """The previous-scan cue on this scan's grid at posq, in the frame the model sees: (M, 3) int64 distinct voxels.
    The previous scan is decoded at sensor["prev_q"] (default posq: the test condition; training draws coarser decodes
    so that the features at coarse rates are seen). mode "raw": the decoded centres moved by T (EXP-0178's cue);
    "render": render_prev. Cached in the sensor dict."""
    q_prev = float(sensor.get("prev_q") or posq)
    cache = sensor.setdefault("_cue_vm", {})
    key = (mode, float(posq), q_prev, str(device))
    if key in cache:
        return cache[key]
    P = np.asarray(sensor["prev"], dtype=np.float64)
    v = np.unique(np.round((P * 1000.0 + OFF_MM) / q_prev).astype(np.int64), axis=0)
    dec = (v * q_prev - OFF_MM) / 1000.0                               # the decoded previous scan, its own frame
    T = np.asarray(sensor["T"], dtype=np.float64)
    if mode == "raw":
        x = dec @ T[:3, :3].T + T[:3, 3]
    elif mode == "render":
        if sensor.get("prev_m") is None:
            x = np.zeros((0, 3))
        else:
            x = render_prev(dec, sensor["prev_m"], sensor["prev_a"], sensor["prev_c"], T, sensor["m"], sensor["a"],
                            sensor["c"])
    else:
        raise ValueError(mode)
    rot = float(sensor.get("rot", 0.0))
    if rot != 0.0:                                                     # into the frame the model sees
        cr, sr = math.cos(rot), math.sin(rot)
        x = x @ np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]]).T
    vm = torch.as_tensor(np.round((x * 1000.0 + OFF_MM) / posq).astype(np.int64), device=device)
    vm = vm[(vm >= 0).all(1)] if len(vm) else vm.view(0, 3)
    vm = _unpack(torch.unique(_pack(vm))) if len(vm) else vm
    cache[key] = vm
    return vm


def render_prev_torch(prev_dec: torch.Tensor, pm: torch.Tensor, pa: torch.Tensor, pc: torch.Tensor, T: torch.Tensor,
                      m: torch.Tensor, a: torch.Tensor, c: torch.Tensor, nbins: int = 2048, rel_gap: float = 0.3,
                      abs_gap: float = 0.6, max_dr: int = 3) -> torch.Tensor:
    """render_prev on torch tensors (float64, any device; for the lattice's temporal slots inside build_context, where
    the previous scan is decoded at the step's posQ). Same points as render_prev (order may differ)."""
    from pcc.lattice.context import tproxy as tproxy_t, undo_motion as undo_motion_t
    dev = prev_dec.device
    if len(prev_dec) < 2:
        return torch.zeros(0, 3, dtype=torch.float64, device=dev)
    qp = undo_motion_t(pm[None].expand(len(prev_dec), -1), prev_dec)            # previous sensor frame
    okp = torch.isfinite(pa) & torch.isfinite(pc)
    ap, cp = pa[okp], pc[okp]
    K = len(ap)
    rho_p = torch.hypot(qp[:, 0], qp[:, 1])
    lp = (qp[:, 2:3] - (ap[None] * rho_p[:, None] + cp[None])).abs().argmin(1)
    rank = torch.empty(K, dtype=torch.int64, device=dev)
    rank[torch.argsort(ap)] = torch.arange(K, device=dev)
    col = torch.floor((torch.atan2(qp[:, 1], qp[:, 0]) + math.pi) / (2 * math.pi) * nbins).long() % nbins
    cell = rank[lp] * nbins + col
    o = torch.argsort(rho_p, stable=True)
    o = o[torch.argsort(cell[o], stable=True)]                                     # by cell, front-most first
    cs = cell[o]
    first = torch.ones(len(o), dtype=torch.bool, device=dev)
    first[1:] = cs[1:] != cs[:-1]
    keep = o[first]
    grid = torch.full((K * nbins,), -1, dtype=torch.int64, device=dev)
    grid[cell[keep]] = keep
    r0, b0 = cell[keep] // nbins, cell[keep] % nbins
    i2 = torch.full((len(keep),), -1, dtype=torch.int64, device=dev)
    for dr in range(1, max_dr + 1):
        for db in (0, -1, 1):
            rr, bb = r0 + dr, (b0 + db) % nbins
            cand = torch.where(rr < K, grid[rr.clamp(max=K - 1) * nbins + bb], torch.full_like(rr, -1))
            take = (i2 < 0) & (cand >= 0)
            i2 = torch.where(take, cand, i2)
    ok = i2 >= 0
    i1, i2 = keep[ok], i2[ok]
    r1, r2 = rho_p[i1], rho_p[i2]
    ok = (r1 - r2).abs() <= torch.clamp(rel_gap * torch.minimum(r1, r2), min=abs_gap)
    i1, i2 = i1[ok], i2[ok]
    x = prev_dec @ T[:3, :3].T + T[:3, 3]
    x1, x2 = x[i1], x[i2]
    okc = torch.isfinite(a) & torch.isfinite(c)
    a_, c_ = a[okc], c[okc]

    def height(y):
        qy = undo_motion_t(m[None].expand(len(y), -1), y)
        return qy[:, 2:3] - (a_[None] * torch.hypot(qy[:, 0], qy[:, 1])[:, None] + c_[None])

    g1, g2 = height(x1), height(x2)
    e, k = torch.nonzero((g1 > 0) != (g2 > 0), as_tuple=True)
    lam = g1[e, k] / (g1[e, k] - g2[e, k])
    return x1[e] + lam[:, None] * (x2[e] - x1[e])
