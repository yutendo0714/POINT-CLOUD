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


def fit_mirrored_sensor(path: str):
    """2026-12-22 (the continuous stream, ANA-0029 4.1): the encoder's own fit of a sweep (keyframe or not; only
    keyframes are cached) - scripts/data/build_nuscenes_sensor.py's fit_sensor_times on the scene points with the
    firing times, mirrored as mirrored_sensor. On a keyframe it equals the cache (checked 2026-12-22: difference 0)."""
    from pcc.lattice.sensor import fit_sensor_times
    xyz, ring, firing = nuscenes.read_scan(path)
    nf = nuscenes.firings_per_ring(path)
    m, a, c = fit_sensor_times(xyz, ring, firing / nf - 1.0, N_RINGS)
    m = np.asarray(m, dtype=np.float64).copy()
    m[1], m[3], m[5] = -m[1], -m[3], -m[5]
    return m, np.asarray(a, dtype=np.float64)[::-1].copy(), np.asarray(c, dtype=np.float64)[::-1].copy()


def frame_inputs(path: str, sensor: tuple | None = None) -> dict:
    """sensor (2026-12-22): the mirrored (m, a, c) to use (fit_mirrored_sensor, e.g. a non-keyframe sweep); None: the
    cached keyframe fit (unchanged)."""
    xyz, ring, firing = nuscenes.read_scan(path)
    nf = nuscenes.firings_per_ring(path)
    xyz = xyz.copy()
    xyz[:, 1] = -xyz[:, 1]
    laser = (N_RINGS - 1 - ring).astype(np.int64)
    o = np.lexsort((firing, laser))
    xyz, laser, firing = xyz[o], laser[o], firing[o]
    m, a, c = mirrored_sensor(path) if sensor is None else sensor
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


def icp_pose(prev_path: str, path: str) -> np.ndarray:
    """2026-12-21 (the robustness of HB-154): the relative pose from the previous sweep's lidar frame into this scan's,
    estimated by the encoder with point-to-plane ICP on the scene points (scripts/data/estimate_relposes.icp, 2-80 m,
    voxel 1.0 / 0.5 / 0.25 m, identity start) instead of the dataset's ego poses (same convention as prev_sweep's T)."""
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "data"))
    import open3d as o3d
    from estimate_relposes import icp

    def pc(f):
        xyz = nuscenes.read_scan(f)[0]
        r = np.linalg.norm(xyz, axis=1)
        out = o3d.geometry.PointCloud()
        out.points = o3d.utility.Vector3dVector(xyz[(r > 2.0) & (r < 80.0)])
        return out
    T, _, _ = icp(pc(prev_path), pc(path), np.eye(4))
    return np.asarray(T, dtype=np.float64)


def previous_inputs(path: str, d: dict, back: str = "sweep", pose: str = "ego") -> dict:
    """HB-154 (2026-12-18): the previous LIDAR_TOP sweep (0.05 s earlier) for the temporal slots, in the form of
    pcc.lattice.data.LatticeFrames(temporal=True): its scene points mirrored as this scan ("pp", its own frame), the
    transform from its frame into this scan's ("T": ground-truth ego poses x the calibrated sensor, conjugated by the
    mirror y -> -y; the codec sends it as 6 float32), and this scan's motion, cones and laser start azimuths (to place
    the previous points on this scan's lasers). A scene's first scan: no previous points (T = identity). back: see
    nuscenes.prev_sweep ("keyframe": the previous keyframe, the 2 Hz analysis)."""
    pf, T = nuscenes.prev_sweep(path, back)
    if pf is None:
        pp, T = np.zeros((0, 3)), np.eye(4)
    else:
        if pose == "icp":                    # the encoder's ICP instead of the dataset's ego poses (robustness)
            T = icp_pose(pf, path)
        else:
            assert pose == "ego", pose
        pp, _, _ = nuscenes.read_scan(pf)
        pp = pp.copy()
        pp[:, 1] = -pp[:, 1]
        M = np.diag([1.0, -1.0, 1.0, 1.0])
        T = M @ T @ M
    m, a, c = mirrored_sensor(path)
    K = N_RINGS
    th0F = np.zeros(K)
    lz = d["laser"]
    for k in range(K):
        sel = np.where(lz == k)[0]
        if len(sel):
            th0F[k] = d["th0"][sel[0]]
    return dict(pp=pp, T=T, mF=np.asarray(m, dtype=np.float64), ca=np.nan_to_num(np.asarray(a[:K], dtype=np.float64)),
                cc=np.nan_to_num(np.asarray(c[:K], dtype=np.float64)), th0F=th0F)


def previous_masks(path: str, back: str = "sweep") -> dict | None:
    """HB-208 (2026-12-21): the previous LIDAR_TOP sweep's return masks as its own LATN coder sends them (the decoder
    of a 20 Hz stream keeps them; codec.encode / decode prev_masks): dict(f0, u) - per laser the firings of its scene
    returns relative to its first (u), and f0 from its start azimuths (quantised as in the header) and its azimuth per
    firing (frame_inputs' procedure). Only keyframes have the cached sensor (motion, cones), so this keyframe's motion
    stands in for the previous sweep's (0.05 s earlier) in its start azimuths. None at a scene's first sweep."""
    from pcc.lattice import codec
    pf, _ = nuscenes.prev_sweep(path, back)
    if pf is None:
        return None
    m = mirrored_sensor(path)[0]
    xyz, ring, firing = nuscenes.read_scan(pf)
    nf = nuscenes.firings_per_ring(pf)
    xyz = xyz.copy()
    xyz[:, 1] = -xyz[:, 1]
    laser = (N_RINGS - 1 - ring).astype(np.int64)
    o = np.lexsort((firing, laser))
    xyz, laser, firing = xyz[o], laser[o], firing[o]
    q = undo_motion(m, xyz, firing / nf - 1.0)
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    th0 = np.zeros(N_RINGS)
    us, slopes = [], []
    for k in range(N_RINGS):
        ix = np.where(laser == k)[0]
        if len(ix) == 0:
            us.append(np.zeros(0, dtype=np.int64))
            continue
        u = (firing[ix] - firing[ix[0]]).astype(np.int64)
        us.append(u)
        th0[k] = th[ix[0]]
        if len(ix) > 100:
            slopes.append(np.polyfit(u, np.unwrap(th[ix]), 1)[0])
    th0 = np.angle(np.exp(1j * th0))
    unit = float(np.float32(np.median(slopes))) if slopes else 2 * np.pi / nf
    th0q = codec.quant_side(th0, th0 * 0, th0 * 0)[0].astype(np.float64) * codec.Q_TH0
    return dict(f0=codec.mask_offsets(th0q, unit), u=us)


class NuScenesLatticeFrames(torch.utils.data.Dataset):
    """As pcc.lattice.data.LatticeFrames for nuScenes keyframes; temporal (HB-154): with the previous sweep."""

    def __init__(self, files: list[str], temporal: bool = False, prev_back: str = "sweep", prev_pose: str = "ego"):
        self.files = [f for f in files if nuscenes.sensor_for(f) is not None]
        self.temporal = temporal
        self.prev_back = prev_back                     # "keyframe": the previous keyframe (2 Hz analysis)
        self.prev_pose = prev_pose                     # "icp": the encoder's ICP instead of the ego poses

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = frame_inputs(self.files[i])
        if self.temporal:
            d.update(previous_inputs(self.files[i], d, self.prev_back, self.prev_pose))
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in d.items()}


def unmirror_voxels(v: np.ndarray, posq: float, off_mm: float = 131072.0) -> np.ndarray:
    """Voxels of the mirrored scan -> voxels of the original (y index k - v_y with k = 2 off / posQ, even)."""
    k = int(round(2 * off_mm / posq))
    out = np.asarray(v).copy()
    out[:, 1] = k - out[:, 1]
    return out
