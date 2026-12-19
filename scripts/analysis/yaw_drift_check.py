"""HB-193 first look (2026-12-19): the motion model leaves the yaw rate at 0 (fit_sensor: elevations do not see it). Does the firing-azimuth offset
off = phi_fire - th0 - UNIT u drift linearly in the time proxy t (common slope over lasers, per-laser intercepts)?
Fit beta per frame on the true points (encoder side), set m[5] = beta (undo_motion removes t * wz from the azimuth),
recompute units and offsets, and compare the drift (deviation from the laser's own intercept) and the end drift."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar
from pcc.lattice.data import LatticeFrames, firing_azimuth, h_offsets
from pcc.lattice.context import UNIT
from pcc.lattice.sensor import read_lattice, undo_motion, tproxy

def offsets(m, xyz, laser, h):
    t = tproxy(np.arctan2(xyz[:, 1], xyz[:, 0]))
    q = undo_motion(m, xyz, t)
    th = np.mod(firing_azimuth(q, h), 2 * np.pi)
    out = []
    for k in range(64):
        ix = np.where(laser == k)[0]
        if len(ix) < 300:
            continue
        tk = np.unwrap(th[ix])
        n = np.maximum(np.round(np.diff(tk) / UNIT), 1)
        u = np.r_[0, np.cumsum(n)]
        off = tk - tk[0] - UNIT * u
        out.append((k, t[ix], off))
    return out

files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 400)][1:9]
for f in files:
    ds = LatticeFrames([f])
    m, a, c = ds.sensor(f)
    xyz, laser = read_lattice(f)
    h = h_offsets(laser, 0.026)
    res0 = offsets(m, xyz, laser, h)
    # pooled regression off = c_k + beta * t (per-laser intercepts: demean within laser)
    X = np.concatenate([tt - tt.mean() for _, tt, _ in res0]); Y = np.concatenate([o - o.mean() for _, _, o in res0])
    beta = float(np.sum(X * Y) / np.sum(X * X))
    m2 = np.array(m, dtype=np.float64).copy(); m2[5] = m2[5] - beta
    res1 = offsets(m2, xyz, laser, h)
    def drift(res):
        e = [np.abs(o - o[0])[-1] for _, _, o in res]
        dev = np.concatenate([np.abs(o - np.median(o)) for _, _, o in res])
        return np.median(e) * 1e3, np.median(dev) * 1e3, np.quantile(dev, .9) * 1e3
    d0, d1 = drift(res0), drift(res1)
    # check the sign: a second fit on the corrected data should give ~0
    X2 = np.concatenate([tt - tt.mean() for _, tt, _ in res1]); Y2 = np.concatenate([o - o.mean() for _, _, o in res1])
    beta2 = float(np.sum(X2 * Y2) / np.sum(X2 * X2))
    print(f"{Path(f).stem}: yaw fit beta {beta * 1e3:+7.2f} mrad/sweep (residual {beta2 * 1e3:+6.2f}); end drift median "
          f"{d0[0]:5.2f} -> {d1[0]:5.2f} mrad; |off - median| median {d0[1]:.3f} -> {d1[1]:.3f}, p90 {d0[2]:.3f} -> {d1[2]:.3f} mrad",
          flush=True)
