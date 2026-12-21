"""Per-scan inputs of the lattice coder: points in firing order, laser, step units and the sensor model."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from pcc.lattice.context import UNIT
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion

CACHE = Path(__file__).resolve().parents[3] / "outputs" / "cache" / "kitti_sensor"
REPO = Path(__file__).resolve().parents[3]
FRAME_KEYS = ("T", "mF", "ca", "cc", "th0F", "pmF", "paF", "pcF", "caF", "ccF")   # per-frame entries (stacked)


def est_rel_pose(seq: str, i: int) -> np.ndarray | None:
    """The encoder's ICP estimate of the same transform (scripts/data/estimate_relposes.py; outputs/cache/est_relpose)."""
    if seq not in _EST_CACHE:
        f = REPO / "outputs" / "cache" / "est_relpose" / f"{seq}.npz"
        if f.exists():
            z = np.load(f)
            _EST_CACHE[seq] = {int(k): T for k, T in zip(z["idx"], z["T"])}
        else:
            _EST_CACHE[seq] = {}
    return _EST_CACHE[seq].get(i)


def rel_pose(path: str) -> np.ndarray | None:
    """4 x 4 transform from the previous scan's velodyne frame into this scan's (KITTI odometry ground-truth poses,
    a stand-in for the encoder's 6-number side information, EXP-0159); None for the first scan or without poses.
    Without ground truth (the test sequences 11-21), or with PCC_POSES=est, the encoder's ICP estimate is used (the
    real side information; 2026-12-09: 2.2 cm / 0.05 deg median error against the ground truth on 08)."""
    seq, i = Path(path).parts[-3], int(Path(path).stem)
    pf = REPO / "data" / "kitti_poses" / f"{seq}.txt"
    if i == 0:
        return None
    if os.environ.get("PCC_POSES", "gt") == "est" or not pf.exists():
        return est_rel_pose(seq, i)
    if seq not in _POSE_CACHE:
        P = np.loadtxt(pf).reshape(-1, 3, 4)
        P = np.concatenate([P, np.tile([[[0.0, 0.0, 0.0, 1.0]]], (len(P), 1, 1))], 1)
        Tr = None
        for line in (Path(path).parents[1] / "calib.txt").read_text().splitlines():
            if line.startswith("Tr:"):
                Tr = np.vstack([np.array([float(v) for v in line.split()[1:]]).reshape(3, 4), [0, 0, 0, 1]])
        _POSE_CACHE[seq] = (P, Tr)
    P, Tr = _POSE_CACHE[seq]
    if i >= len(P):
        return None
    return np.linalg.inv(Tr) @ np.linalg.inv(P[i]) @ P[i - 1] @ Tr


_POSE_CACHE: dict[str, tuple] = {}
_EST_CACHE: dict[str, dict] = {}


def h_offsets(laser: np.ndarray, h_off: float) -> np.ndarray:
    """HB-192: each laser's horizontal emitter offset (m) - KITTI's HDL-64E points carry the calibration's
    horizOffsetCorrection, +-2.6 cm alternating with the elevation order (odd lasers +, even -; laser 0 = the top one).
    The original laser index (before laser_keep / laser_flip renumbering)."""
    return np.where(np.asarray(laser) % 2 == 1, h_off, -h_off).astype(np.float64)


def firing_azimuth(q: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Sensor-frame azimuth of the beam's firing direction for points q (sensor frame) of lasers with horizontal
    offsets h: a beam from the emitter at h * (-sin phi, cos phi) in direction (cos phi, sin phi) reaches
    horizontal distance rho at the observed azimuth phi + atan2(h, sqrt(rho^2 - h^2))."""
    rho2 = q[:, 0] ** 2 + q[:, 1] ** 2
    return np.arctan2(q[:, 1], q[:, 0]) - np.arctan2(h, np.sqrt(np.maximum(rho2 - h * h, 1e-6)))


def frame_inputs(path: str, m: np.ndarray, a: np.ndarray, c: np.ndarray, h_off: float = 0.0) -> dict:
    """Numpy inputs of one scan. u: cumulative 0.09-deg units of each laser's returns (from the true sensor-frame
    azimuths: the step classes, side information); th0: start azimuth of the point's laser in (-pi, pi].
    h_off (HB-192, 2026-12-19): the lasers' horizontal emitter offset (m, KITTI 0.026); u and th0 then come from the
    beams' firing azimuths instead of the observed ones, and "h" (per point) is returned for the context's rays."""
    xyz, laser = read_lattice(path)
    K = len(a)
    laser = np.minimum(laser, K - 1)
    q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
    if h_off:
        h = h_offsets(laser, h_off)
        th = np.mod(firing_azimuth(q, h), 2 * np.pi)
    else:
        th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(xyz)]
    u = np.zeros(len(xyz))
    th0 = np.zeros(len(xyz))
    for s, e in zip(starts, ends):
        tk = np.unwrap(th[s:e])
        n = np.maximum(np.round(np.diff(tk) / UNIT), 1)
        u[s:e] = np.r_[0, np.cumsum(n)]
        th0[s:e] = np.angle(np.exp(1j * tk[0]))
    a_, c_ = np.nan_to_num(a[laser]), np.nan_to_num(c[laser])
    out = dict(p=xyz, laser=laser.astype(np.int64), u=u, th0=th0, m=np.broadcast_to(m, (len(xyz), 6)).copy(),
               a=a_, c=c_)
    if h_off:
        out["h"] = h
    return out


def full_lattice_only(files: list[str], n_lasers: int = 64) -> list[str]:
    """Drop scans whose laser split did not find all lasers (seq 01 at highway speed: ~350 of 1,101 scans; the
    motion compensation hides the azimuth wrap of some lasers, ANA-0010)."""
    keep = []
    counts: dict[str, np.ndarray] = {}
    for f in files:
        seq = Path(f).parts[-3]
        if seq not in counts:
            counts[seq] = np.load(CACHE / f"{seq}.npz")["n_lasers"]
        if counts[seq][int(Path(f).stem)] == n_lasers:
            keep.append(f)
    return keep


class LatticeFrames(torch.utils.data.Dataset):
    """temporal (EXP-0159, HB-119): also the previous scan's raw points ("pp", in its own frame; the decoder has it
    decoded at the same posQ) and the per-frame relative pose "T", this scan's motion "mF", cones "ca" / "cc" and the
    laser start azimuths "th0F" (to place the previous points on this scan's lasers)."""

    def __init__(self, files: list[str], temporal: bool = False, scans: int = 1, laser_keep: int = 1,
                 laser_flip: bool = False, h_off: float = 0.0):
        self.files = files
        # HB-192 (2026-12-19): the lasers' horizontal emitter offset (m; KITTI HDL-64E 0.026, 0 = off) - see
        # frame_inputs. Inter: the previous scan is placed with observed azimuths (prev_placement) and searched with the
        # target's observed key (build_context); th0F is this scan's firing-azimuth start (only the branch)
        self.h_off = float(h_off)
        self.temporal = temporal
        self.scans = int(scans)          # HB-168 (2026-12-17): 2 = also the scan before the previous one (pp2, T2)
        # HB-163 (2026-12-19): a sparser sensor from the same scans - only every laser_keep-th laser (by the cone
        # assignment, lasers sorted by elevation), renumbered 0, 1, ...; each kept laser's returns, units and side
        # information are unchanged. Inter (HB-209, 2026-12-21): the previous scan keeps the same lasers, and the
        # placement's cones are the kept lasers' (renumbered; the spare rows can never be chosen)
        self.laser_keep = int(laser_keep)
        assert self.laser_keep == 1 or self.scans == 1, "laser_keep: one previous scan"
        # HB-189 (2026-12-19): decode the lasers bottom-first - renumber laser -> (L - 1) - laser (L lasers in the
        # frame's table, after laser_keep) and reorder the points by the new number, each laser's firing order kept.
        # The raster order then starts at the lowest laser and the "rows above" are the lasers physically below.
        self.laser_flip = bool(laser_flip)
        assert not (self.laser_flip and temporal), "laser_flip: intra only"
        self._cache: dict[str, dict] = {}

    def sensor(self, path: str):
        seq = Path(path).parts[-3]
        if seq not in self._cache:
            z = np.load(CACHE / f"{seq}.npz")
            self._cache[seq] = dict(m=z["m"], a=z["a"], c=z["c"])
        i = int(Path(path).stem)
        cc = self._cache[seq]
        return cc["m"][i], cc["a"][i], cc["c"][i]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        m, a, c = self.sensor(f)
        d = frame_inputs(f, m, a, c, h_off=self.h_off)
        if self.laser_keep > 1:
            sel = d["laser"] % self.laser_keep == 0
            d = {k: v[sel] for k, v in d.items()}
            d["laser"] = d["laser"] // self.laser_keep
        if self.laser_flip:
            L = 64 // self.laser_keep                            # KITTI HDL-64E (the table has spare NaN rows)
            assert d["laser"].max() < L, "laser_flip: a laser beyond the 64"
            lf = (L - 1) - d["laser"]
            order = np.lexsort((np.arange(len(lf)), lf))          # by the new number; the firing order kept
            d = {k: v[order] for k, v in d.items()}
            d["laser"] = lf[order]
        if self.temporal:
            T = rel_pose(f)
            prev = Path(f).with_name(f"{int(Path(f).stem) - 1:06d}.bin")
            if T is not None and prev.exists():
                pxyz, plz = read_lattice(str(prev))
                d["pp"] = pxyz if self.laser_keep == 1 else pxyz[plz % self.laser_keep == 0]   # HB-209
            else:
                d["pp"], T = np.zeros((0, 3)), np.eye(4)
            K = 64
            if self.laser_keep > 1:                  # HB-209: the kept lasers' cones, renumbered; the rest far away
                kk = self.laser_keep
                a = np.r_[np.asarray(a, dtype=np.float64)[0:K:kk], np.full(K - len(range(0, K, kk)), np.nan)]
                c = np.r_[np.asarray(c, dtype=np.float64)[0:K:kk], np.full(K - len(range(0, K, kk)), np.nan)]
            th0F = np.zeros(K)
            lz = d["laser"]
            for k in range(K):
                sel = np.where(lz == k)[0]
                if len(sel):
                    th0F[k] = d["th0"][sel[0]]
            cc_ = np.asarray(c[:K], dtype=np.float64)
            if self.laser_keep > 1:                  # a spare row (NaN) must never be the nearest cone
                cc_ = np.where(np.isnan(cc_), 1e6, cc_)
            d.update(T=T, mF=np.asarray(m, dtype=np.float64), ca=np.nan_to_num(np.asarray(a[:K], dtype=np.float64)),
                     cc=np.nan_to_num(cc_), th0F=th0F)
            # the previous scan's own side information (sent with it): motion and cones, for the rendered temporal slots
            # (HB-143, build_context(temporal_render=True)); NaN cones = unusable (the slots fall back to the raw points)
            j = int(Path(f).stem) - 1
            if len(d["pp"]) and j >= 0:
                pm, pa, pc = self.sensor(str(prev))
                if self.laser_keep > 1:              # HB-209: the previous scan's kept lasers, renumbered
                    nk = len(range(0, K, self.laser_keep))
                    pa = np.r_[np.asarray(pa, dtype=np.float64)[0:K:self.laser_keep], np.full(K - nk, np.nan)]
                    pc = np.r_[np.asarray(pc, dtype=np.float64)[0:K:self.laser_keep], np.full(K - nk, np.nan)]
                pa = np.asarray(pa[:K], dtype=np.float64)
                pc = np.asarray(pc[:K], dtype=np.float64)
            else:
                pm, pa, pc = np.zeros(6), np.full(K, np.nan), np.full(K, np.nan)
            d.update(pmF=np.asarray(pm, dtype=np.float64), paF=pa, pcF=pc,
                     caF=np.asarray(a[:K], dtype=np.float64), ccF=np.asarray(c[:K], dtype=np.float64))
            if self.scans >= 2:          # scan i-2 in its own frame and its pose into scan i-1's (HB-168)
                prev2 = Path(f).with_name(f"{int(Path(f).stem) - 2:06d}.bin")
                T2 = rel_pose(str(prev)) if len(d["pp"]) and prev2.exists() else None
                if T2 is not None:
                    d["pp2"] = read_lattice(str(prev2))[0]
                else:
                    d["pp2"], T2 = np.zeros((0, 3)), np.eye(4)
                d["T2"] = T2
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in d.items()}


def collate(batch: list[dict]) -> dict:
    fkeys = FRAME_KEYS + ("T2",)
    out = {k: torch.cat([b[k] for b in batch]) for k in batch[0] if k not in fkeys and k not in ("pp", "pp2")}
    out["fid"] = torch.cat([torch.full((len(b["p"]),), i, dtype=torch.int64) for i, b in enumerate(batch)])
    for pk, fk in (("pp", "fid_pp"), ("pp2", "fid_pp2")):
        if pk in batch[0]:
            out[pk] = torch.cat([b[pk] for b in batch])
            out[fk] = torch.cat([torch.full((len(b[pk]),), i, dtype=torch.int64) for i, b in enumerate(batch)])
    if "pp" in batch[0]:
        for k in fkeys:
            if k in batch[0]:
                out[k] = torch.stack([b[k] for b in batch])
    return out


_SENSOR_CACHE: dict[str, dict] = {}
_FIRE_CACHE: dict[str, tuple] = {}
FIRE_SPACING = 20.0          # key = laser * 20 + nominal azimuth (the azimuths of one laser span < 4 pi)


def fire_keys(path: str, m: np.ndarray, n_lasers: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Nominal firing azimuths of every return (side information of the ray prior, EXP-0147): per laser, the sensor
    azimuth of each return rounded to the 0.09-deg unit lattice *absolutely* from the laser's start azimuth th0
    (so the nominal grid never drifts by more than half a unit). Returns (sorted keys laser * 20 + nominal azimuth on
    the laser's branch [th0, th0 + 2 pi), th0 per laser)."""
    xyz, laser = read_lattice(path)
    q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(xyz)]
    keys, th0s = [], np.zeros(n_lasers)
    for s, e in zip(starts, ends):
        k = int(laser[s])
        if k >= n_lasers:
            continue
        tk = np.unwrap(th[s:e])
        th0 = float(np.angle(np.exp(1j * tk[0])))
        tk = tk - tk[0] + th0
        nom = th0 + UNIT * np.round((tk - th0) / UNIT)
        th0s[k] = th0
        keys.append(k * FIRE_SPACING + np.unique(nom))
    return np.sort(np.concatenate(keys)), th0s


def sensor_for(path: str, rot: float = 0.0, with_fire: bool = False, with_prev: bool = False) -> dict | None:
    """Side information of a KITTI scan for the octree's cone / ray prior: dict(m, a, c, rot, valid[, fire, th0]);
    None if not cached. with_fire: also the nominal firing azimuths (fire_keys; cached per path). with_prev (HB-133,
    the octree's previous-scan prior): also "prev" (the previous scan, metres, its own frame) and "T" (rel_pose:
    ground truth on 00-10, the encoder's ICP estimate elsewhere); both None for the first scan or without a pose."""
    seq = Path(path).parts[-3]
    if seq not in _SENSOR_CACHE:
        f = CACHE / f"{seq}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        _SENSOR_CACHE[seq] = dict(m=z["m"], a=z["a"], c=z["c"], n=z["n_lasers"])
    cc = _SENSOR_CACHE[seq]
    i = int(Path(path).stem)
    out = dict(m=cc["m"][i], a=cc["a"][i], c=cc["c"][i], rot=float(rot), valid=bool(cc["n"][i] == 64))
    if with_fire and out["valid"]:
        if path not in _FIRE_CACHE:
            if len(_FIRE_CACHE) > 400:
                _FIRE_CACHE.clear()
            _FIRE_CACHE[path] = fire_keys(path, out["m"])
        out["fire"], out["th0"] = _FIRE_CACHE[path]
    if with_prev:
        T = rel_pose(path)
        prev = Path(path).with_name(f"{i - 1:06d}.bin")
        if T is not None and prev.exists():
            out["prev"] = np.fromfile(prev, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
            out["T"] = T
            # the previous scan's own side information (sent with it): its motion and cones, for the rendering
            # prior (HB-143, pcc.models.context.render); None if that scan's lattice was incomplete
            ok = bool(cc["n"][i - 1] == 64)
            out["prev_m"] = cc["m"][i - 1] if ok else None
            out["prev_a"] = cc["a"][i - 1] if ok else None
            out["prev_c"] = cc["c"][i - 1] if ok else None
        else:
            out["prev"], out["T"] = None, None
    return out
