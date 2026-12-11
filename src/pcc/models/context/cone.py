"""Laser-cone prior for the octree's fine levels (ANA-0010, EXP-0140): the acquisition graph tells the octree where
the points of a node can be.

Side information per scan (decodable, ~0.02 bpp): KITTI's motion compensation m (5 parameters, time proxy cut at
180 deg) and the 64 laser cones z = a_k rho + c_k in the sensor frame (pcc.lattice.sensor.fit_sensor). Every point of
laser k lies on its cone to ~0.03 mrad. For each node of a level, the module takes the node's 8 child centres to the
sensor frame (motion undone at the node's azimuth), and for the two cones passing closest to the node centre gives
the cone's height relative to each child centre, in child units (clipped to +-4), plus the slopes of the two cones:
18 features -> MLP -> added to the node features (zero-initialised last layer: the starting function is unchanged).

The scan's sensor parameters arrive in level.cache["sensor"] = dict(m (6,), a (K,), c (K,), rot (float),
valid (bool)) - set by ELiC.forward(sensor=...); rot is the training augmentation's rotation about z (the cloud the
model sees is the scan rotated by rot). Without them (or valid False) the features are zero.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

OFF_MM = 131072.0
TWO_PI = 2.0 * math.pi
_CHILD = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=torch.float64)


def _rot_apply(rv: torch.Tensor, v: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    th = rv.norm(dim=-1, keepdim=True)
    k = rv / th.clamp_min(1e-30)
    if inverse:
        k = -k
    c, s = torch.cos(th), torch.sin(th)
    return v * c + torch.cross(k.expand_as(v), v, dim=-1) * s + k * (k * v).sum(-1, keepdim=True) * (1 - c)


def cone_features(coords: torch.Tensor, scale: int, posq: float, sensor: dict, n_cones: int = 2) -> torch.Tensor:
    """(N, 8 * n_cones + n_cones) float32 features of the nodes with integer coords `coords` at `scale` finest voxels."""
    dev = coords.device
    m = torch.as_tensor(sensor["m"], dtype=torch.float64, device=dev)
    a = torch.as_tensor(sensor["a"], dtype=torch.float64, device=dev)
    c = torch.as_tensor(sensor["c"], dtype=torch.float64, device=dev)
    ok = torch.isfinite(a) & torch.isfinite(c)
    a, c = a[ok], c[ok]
    rot = float(sensor.get("rot", 0.0))
    size = scale * posq / 1000.0                                           # node edge (m)
    lo = (coords.double() * scale * posq - posq / 2 - OFF_MM) / 1000.0     # node min corner (m), model frame
    ch = lo[:, None, :] + (_CHILD.to(dev) + 0.5)[None] * (size / 2)        # (N, 8, 3) child centres
    cen = lo + size / 2
    if rot != 0.0:                                                         # back to the scan's own frame
        cr, sr = math.cos(rot), math.sin(rot)
        R = torch.tensor([[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64, device=dev)  # R(-rot)
        ch = ch @ R.T
        cen = cen @ R.T
    # the time of the node's returns within the sweep from its azimuth: KITTI (default) sweeps counter-clockwise from
    # azimuth pi with the reference in the middle (s = +1, t0 = -0.5); nuScenes (ADR-0016) clockwise from pi with the
    # reference at the end (s = -1, t0 = -1); sensor["time"] = (s, t0)
    s_dir, t0 = sensor.get("time", (1.0, -0.5))
    t = (torch.remainder(s_dir * (torch.atan2(cen[:, 1], cen[:, 0]) - math.pi), TWO_PI) / TWO_PI + t0)[:, None]
    rv = t * m[3:6][None]
    cen_s = _rot_apply(rv, cen - t * m[0:3][None], inverse=True)
    ch_s = _rot_apply(rv[:, None, :], ch - (t * m[0:3][None])[:, None, :], inverse=True)
    rho_c = torch.hypot(cen_s[:, 0], cen_s[:, 1])
    g = cen_s[:, 2:3] - (a[None] * rho_c[:, None] + c[None])               # (N, K) centre's height above each cone
    near = g.abs().topk(n_cones, dim=1, largest=False).indices             # (N, n_cones)
    ak, ck = a[near], c[near]
    rho_ch = torch.hypot(ch_s[..., 0], ch_s[..., 1])                        # (N, 8)
    # height of cone j above child centre i, in child units
    h = (ak[:, None, :] * rho_ch[..., None] + ck[:, None, :] - ch_s[..., 2:3]) / (size / 2)
    f = torch.cat([h.clamp(-4, 4).transpose(1, 2).reshape(len(coords), -1), ak * 3.0], 1)
    return f.float()


class ConePrior(nn.Module):
    def __init__(self, channels: int, hidden: int = 64, n_cones: int = 2):
        super().__init__()
        self.n_cones = n_cones
        d_in = 9 * n_cones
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
        if sensor is None or not sensor.get("valid", True) or level.posq is None:
            return x
        key = f"cone_feats_{self.n_cones}"
        f = level.cache.get(key)
        if f is None:
            with torch.no_grad():
                f = cone_features(level.coords, level.scale, float(level.posq), sensor, self.n_cones)
            level.cache[key] = f
        return x + self.mlp(f.to(x.dtype)).to(x.dtype)
