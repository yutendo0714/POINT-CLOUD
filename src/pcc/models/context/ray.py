"""Ray prior for the octree's fine levels (EXP-0147, ANA-0010 "ray-locked octree"): the acquisition graph tells each
node which ray its point is on.

Side information per scan: the motion compensation and the 64 laser cones (as cone_prior), plus the nominal firing
azimuths of every return (step classes; pcc.lattice.data.fire_keys: per laser, the sensor azimuth rounded to the
0.09-deg unit lattice, ~0.45 bpp - counted separately).
For each node of the level (all are known before their children are coded):
  1. laser: the cone passing closest to the node centre (sensor frame, motion undone);
  2. firing: the nominal firing of that laser nearest to the node centre's azimuth; offset = centre azimuth - nominal;
  3. the local phase of the laser's grid: median offset of the W nodes before and after on the same laser (the node
     itself excluded) -> re-associate the nearest nominal firing and predict the azimuth = nominal + local phase;
  4. the ray (the cone's generator at that azimuth, moved by the motion at the node's time, rotated by the training
     augmentation) crosses the node: which of the 8 children it passes through (9 samples on the segment), the child
     of the segment's midpoint, a hit flag, and the spread of the neighbours' offsets in node widths.
These 19 features and the cone features (cone_prior, 18) -> MLP -> added to the node features (last layer zero:
the starting function is unchanged).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .cone import OFF_MM, TWO_PI, _CHILD, _rot_apply, cone_features

UNIT = math.radians(0.09)
FIRE_SPACING = 20.0


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, TWO_PI) - math.pi


def ray_features(coords: torch.Tensor, scale: int, posq: float, sensor: dict, W: int = 8, lock: bool = True) -> torch.Tensor:
    """lock=False (EXP-0150, graph-free control): the ray goes through the node centre's own azimuth (no firing
    lattice, no neighbours), everything else identical."""
    dev = coords.device
    N = coords.shape[0]
    m = torch.as_tensor(sensor["m"], dtype=torch.float64, device=dev)
    a = torch.as_tensor(sensor["a"], dtype=torch.float64, device=dev)
    c = torch.as_tensor(sensor["c"], dtype=torch.float64, device=dev)
    fire = torch.as_tensor(sensor["fire"], dtype=torch.float64, device=dev)
    th0 = torch.as_tensor(sensor["th0"], dtype=torch.float64, device=dev)
    rot = float(sensor.get("rot", 0.0))
    size = scale * posq / 1000.0
    lo_m = (coords.double() * scale * posq - posq / 2 - OFF_MM) / 1000.0       # box min corner, model frame
    cen_m = lo_m + size / 2
    cr, sr = math.cos(rot), math.sin(rot)
    Rm = torch.tensor([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64, device=dev)  # R(+rot)
    cen = cen_m @ Rm                                                          # scan frame: p = p' R(+rot)
    t = (torch.remainder(torch.atan2(cen[:, 1], cen[:, 0]) - math.pi, TWO_PI) / TWO_PI - 0.5)[:, None]
    rv = t * m[3:6][None]
    qs = _rot_apply(rv, cen - t * m[0:3][None], inverse=True)                 # sensor frame
    rho = torch.hypot(qs[:, 0], qs[:, 1])
    ok_cone = torch.isfinite(a) & torch.isfinite(c)
    g = (qs[:, 2:3] - (a[None] * rho[:, None] + c[None])).abs()
    g = g.masked_fill(~ok_cone[None], float("inf"))
    k = g.argmin(1)                                                           # laser of the node
    thc = torch.remainder(torch.atan2(qs[:, 1], qs[:, 0]), TWO_PI)
    thb = th0[k] + torch.remainder(thc - th0[k], TWO_PI)                      # on the laser's branch

    def nearest_fire(theta):
        qk = k.double() * FIRE_SPACING + theta
        j = torch.searchsorted(fire, qk).clamp(1, len(fire) - 1)
        cand = torch.stack([fire[j - 1], fire[j]], 1)
        dist = (cand - qk[:, None]).abs()
        best = cand.gather(1, dist.argmin(1, keepdim=True))[:, 0]
        okf = dist.min(1).values < 2.0 * UNIT
        return best - k.double() * FIRE_SPACING, okf

    nom, okf = nearest_fire(thb)
    off = torch.where(okf, thb - nom, torch.full_like(thb, float("nan")))
    # local phase from the neighbours on the same laser (sorted by laser, azimuth), the node itself excluded
    order = torch.argsort(k.double() * FIRE_SPACING + thb)
    off_s, k_s = off[order], k[order]
    pad = torch.full((W,), float("nan"), dtype=off.dtype, device=dev)
    padk = torch.full((W,), -1, dtype=k.dtype, device=dev)
    win = torch.cat([pad, off_s, pad]).unfold(0, 2 * W + 1, 1).clone()       # (N, 2W+1)
    wk = torch.cat([padk, k_s, padk]).unfold(0, 2 * W + 1, 1)
    win[wk != k_s[:, None]] = float("nan")
    win[:, W] = float("nan")
    loc_s = torch.nanmedian(win, dim=1).values
    nvalid = (~torch.isnan(win)).sum(1)
    spread_s = torch.nanmedian((win - loc_s[:, None]).abs(), dim=1).values
    loc = torch.empty_like(loc_s)
    loc[order] = loc_s
    spread = torch.empty_like(spread_s)
    spread[order] = spread_s
    nv = torch.empty_like(nvalid)
    nv[order] = nvalid
    have = torch.isfinite(loc) & (nv > 0)
    loc = torch.where(have, loc, torch.zeros_like(loc))
    nom2, okf2 = nearest_fire(thb - loc)
    thp = nom2 + loc                                                          # predicted sensor azimuth
    valid = okf2 & have & ok_cone[k]
    if not lock:
        thp = thb
        valid = ok_cone[k]
        spread = torch.zeros_like(spread)
        nv = torch.full_like(nv, 2 * W)
        have = torch.ones_like(have)
    # the ray in the model frame
    ds = torch.stack([torch.cos(thp), torch.sin(thp), a[k]], 1)
    ds = ds / ds.norm(dim=1, keepdim=True)
    os_ = torch.zeros_like(ds)
    os_[:, 2] = c[k]
    o_f = _rot_apply(rv, os_) + t * m[0:3][None]
    d_f = _rot_apply(rv, ds)
    o = o_f @ Rm.T
    d = d_f @ Rm.T
    with torch.no_grad():
        dd = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
        t1 = (lo_m - o) / dd
        t2 = (lo_m + size - o) / dd
        tin = torch.minimum(t1, t2).max(1).values
        tout = torch.maximum(t1, t2).min(1).values
    hit = valid & (tout > tin)
    mask = torch.zeros(N, 8, dtype=torch.float64, device=dev)
    for f in torch.linspace(0.05, 0.95, 9, device=dev, dtype=torch.float64):
        x = o + (tin + f * (tout - tin))[:, None] * d
        rel = ((x - lo_m) / size >= 0.5).long().clamp(0, 1)
        idx = rel[:, 0] * 4 + rel[:, 1] * 2 + rel[:, 2]
        mask.scatter_(1, idx[:, None], 1.0)
    xm = o + (0.5 * (tin + tout))[:, None] * d
    relm = ((xm - lo_m) / size >= 0.5).long().clamp(0, 1)
    mid = torch.nn.functional.one_hot(relm[:, 0] * 4 + relm[:, 1] * 2 + relm[:, 2], 8).double()
    hitf = hit.double()[:, None]
    width = (size / rho.clamp_min(0.5))                                        # node angular width (rad)
    spr = torch.where(have, spread / width, torch.ones_like(spread))[:, None].clamp(0, 4)
    f = torch.cat([mask * hitf, mid * hitf, hitf, spr, (nv.double() / (2 * W))[:, None]], 1)
    return f.float()


class RayPrior(nn.Module):
    def __init__(self, channels: int, hidden: int = 64, W: int = 8, with_cone: bool = True, lock: bool = True):
        super().__init__()
        self.W = W
        self.with_cone = with_cone
        self.lock = lock
        d_in = 19 + (18 if with_cone else 0)
        # own RNG stream: building this module must not change the initialisation of the other modules (ADR-0005:
        # a from-scratch run with the prior starts every shared weight exactly as the run without it)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0x5EED + d_in)
            self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, level) -> torch.Tensor:
        sensor = level.cache.get("sensor")
        if sensor is None or not sensor.get("valid", True) or "fire" not in sensor or level.posq is None:
            return x
        key = f"ray_feats_{self.W}_{self.with_cone}_{self.lock}"
        f = level.cache.get(key)
        if f is None:
            with torch.no_grad():
                f = ray_features(level.coords, level.scale, float(level.posq), sensor, self.W, self.lock)
                if self.with_cone:
                    f = torch.cat([f, cone_features(level.coords, level.scale, float(level.posq), sensor)], 1)
            level.cache[key] = f
        return x + self.mlp(f.to(x.dtype)).to(x.dtype)
