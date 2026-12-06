"""Per-scan inputs of the lattice coder: points in firing order, laser, step units and the sensor model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pcc.lattice.context import UNIT
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion

CACHE = Path(__file__).resolve().parents[3] / "outputs" / "cache" / "kitti_sensor"


def frame_inputs(path: str, m: np.ndarray, a: np.ndarray, c: np.ndarray) -> dict:
    """Numpy inputs of one scan. u: cumulative 0.09-deg units of each laser's returns (from the true sensor-frame
    azimuths: the step classes, side information); th0: start azimuth of the point's laser in (-pi, pi]."""
    xyz, laser = read_lattice(path)
    K = len(a)
    laser = np.minimum(laser, K - 1)
    q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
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
    return dict(p=xyz, laser=laser.astype(np.int64), u=u, th0=th0, m=np.broadcast_to(m, (len(xyz), 6)).copy(),
                a=a_, c=c_)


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
    def __init__(self, files: list[str]):
        self.files = files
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
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in frame_inputs(f, *self.sensor(f)).items()}


def collate(batch: list[dict]) -> dict:
    out = {k: torch.cat([b[k] for b in batch]) for k in batch[0]}
    out["fid"] = torch.cat([torch.full((len(b["p"]),), i, dtype=torch.int64) for i, b in enumerate(batch)])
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


def sensor_for(path: str, rot: float = 0.0, with_fire: bool = False) -> dict | None:
    """Side information of a KITTI scan for the octree's cone / ray prior: dict(m, a, c, rot, valid[, fire, th0]);
    None if not cached. with_fire: also the nominal firing azimuths (fire_keys; cached per path)."""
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
    return out
