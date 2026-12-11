"""nuScenes scans for the lattice coder (ADR-0016, 2026-12-11), in the form of pcc.lattice.data.frame_inputs.

The lattice code assumes KITTI's conventions; nuScenes differs in three ways, handled here so that the coder itself is
unchanged:
  * rotation: HDL-32E sweeps clockwise (azimuth decreasing along the firings), the lattice wants it increasing - the
    scan is mirrored y -> -y (exact and invertible on the voxel grid: with the +2^17 mm offset, 2 * 2^17 / posQ is an
    even integer and both sides round half to even), the motion accordingly (v_y, w_x, w_z change sign);
  * laser order: ring 0 is the lowest (-30.7 deg), the lattice's laser 0 the highest - laser = 31 - ring;
  * time: points are compensated to the sweep end (KITTI: the middle). The time of each return comes from the side
    information ("tt" = sweep_time(th0, u), pcc.lattice.context uses it instead of the file azimuth).
Points: the scene points (ego roof box excluded), each laser's in firing order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pcc.data import nuscenes
from pcc.lattice.context import UNIT
from pcc.lattice.sensor import tproxy, undo_motion

N_RINGS = nuscenes.N_RINGS
DT = -0.5


def mirrored_sensor(path: str):
    """(m, a, c) of the mirrored scan in laser order (laser 0 = the highest ring), or None if not cached."""
    s = nuscenes.sensor_for(path)
    if s is None:
        return None
    m = np.asarray(s["m"], dtype=np.float64).copy()
    m[1], m[3], m[5] = -m[1], -m[3], -m[5]                       # v_y, w_x, w_z under y -> -y
    a = np.asarray(s["a"], dtype=np.float64)[::-1].copy()
    c = np.asarray(s["c"], dtype=np.float64)[::-1].copy()
    return m, a, c


def frame_inputs(path: str) -> dict:
    xyz, ring, firing = nuscenes.read_scan(path)
    nf = nuscenes.firings_per_ring(path)
    xyz = xyz.copy()
    xyz[:, 1] = -xyz[:, 1]
    laser = (N_RINGS - 1 - ring).astype(np.int64)
    o = np.lexsort((firing, laser))
    xyz, laser, firing = xyz[o], laser[o], firing[o]
    m, a, c = mirrored_sensor(path)
    q = undo_motion(m, xyz, firing / nf - 1.0)                       # the exact firing times (encoder side)
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    # u: the firing index relative to the laser's first scene return - the unit is one firing (360 deg / nf): the steps
    # are 1 except across missing returns (KITTI's 0.09-deg units would make a 3 / 4 beat of 0.333-deg firings, and the
    # KITTI step contexts paid 0.79 bpp for it on 31 val frames)
    u = np.zeros(len(xyz))
    th0 = np.zeros(len(xyz))
    first = np.zeros(len(xyz), dtype=np.int64)           # the laser's first scene return's firing (the file order)
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(xyz)]
    slopes = []
    for s_, e_ in zip(starts, ends):
        u[s_:e_] = firing[s_:e_] - firing[s_]
        th0[s_:e_] = th[s_]
        first[s_:e_] = firing[s_]
        if e_ - s_ > 100:
            tk = np.unwrap(th[s_:e_])
            slopes.append(np.polyfit(u[s_:e_], tk, 1)[0])
    th0 = np.angle(np.exp(1j * th0))
    # the azimuth per firing, measured (side information, float32): a sweep is not exactly 360 deg (360 / nf left the
    # nominal azimuth up to 0.25 deg off by the end of the sweep)
    unit = float(np.float32(np.median(slopes))) if slopes else 2 * np.pi / nf
    a_, c_ = np.nan_to_num(a[laser]), np.nan_to_num(c[laser])
    return dict(p=xyz, laser=laser, u=u, th0=th0, m=np.broadcast_to(m, (len(xyz), 6)).copy(), a=a_, c=c_,
                tt=sweep_time(th0, u, unit), unit=np.full(len(xyz), unit), first=first)


def sweep_time(th0, u, unit, guard: float = 0.05):
    """Time of each return within the sweep, from side information only (decodable: each laser's start azimuth and
    the step units): the mirrored sweep starts near azimuth pi and turns once counter-clockwise; points are compensated
    to the sweep end, so t runs from -1 to 0. From the file azimuth (KITTI's way) the close points near the cut got the
    wrong end of the sweep (0.4 m of motion: up to 180 deg off at 3 m, 0.7% of the points)."""
    lib = torch if torch.is_tensor(th0) else np
    start = lib.remainder(th0 - np.pi + guard, 2 * np.pi) - guard
    return (start + unit * u) / (2 * np.pi) - 1.0


class NuScenesLatticeFrames(torch.utils.data.Dataset):
    """As pcc.lattice.data.LatticeFrames (intra only) for nuScenes keyframes."""

    def __init__(self, files: list[str]):
        self.files = [f for f in files if nuscenes.sensor_for(f) is not None]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = frame_inputs(self.files[i])
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in d.items()}


def unmirror_voxels(v: np.ndarray, posq: float, off_mm: float = 131072.0) -> np.ndarray:
    """Voxels of the mirrored scan -> voxels of the original (y index k - v_y with k = 2 off / posQ, even)."""
    k = int(round(2 * off_mm / posq))
    out = np.asarray(v).copy()
    out[:, 1] = k - out[:, 1]
    return out
