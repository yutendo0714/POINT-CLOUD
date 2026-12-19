"""HB-192 on nuScenes (2026-12-19): does the HDL-32E carry a horizontal emitter offset like KITTI's HDL-64E (+-2.6 cm)?

nuScenes gives each return's firing index (the file order), so the firing azimuth is known up to a line per laser:
th_fire = alpha_k + beta_k * firing. A horizontal offset h_k of the emitter from the rotation axis shows in the observed
azimuth (after the motion is undone) as th_obs = th_fire + atan2(h_k, rho) ~ th_fire + h_k / rho. Per laser: fit the line
and h_k jointly by least squares (th_obs on [1, firing, 1 / rho]) over the returns of each frame, then the median per
laser over frames. KITTI's offsets (HB-192) would show as +-0.026 m alternating with the laser index.

  python scripts/analysis/emitter_offset_nusc.py --frames 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import nuscenes  # noqa: E402
from pcc.lattice.sensor import undo_motion  # noqa: E402
from pcc.lattice import data_nuscenes as dn  # noqa: E402


def frame_offsets(path: str, rmin: float, rmax: float):
    xyz, ring, firing = nuscenes.read_scan(path)
    nf = nuscenes.firings_per_ring(path)
    xyz = xyz.copy()
    xyz[:, 1] = -xyz[:, 1]
    laser = (dn.N_RINGS - 1 - ring).astype(np.int64)
    sens = dn.mirrored_sensor(path)
    if sens is None:
        return None
    m, _, _ = sens
    q = undo_motion(m, xyz, firing / nf - 1.0)
    rho = np.hypot(q[:, 0], q[:, 1])
    th = np.arctan2(q[:, 1], q[:, 0])
    out = np.full(dn.N_RINGS, np.nan)
    resid_rms = np.full(dn.N_RINGS, np.nan)
    for k in range(dn.N_RINGS):
        s = np.where((laser == k) & (rho > rmin) & (rho < rmax))[0]
        if len(s) < 200:
            continue
        s = s[np.argsort(firing[s])]
        t = np.unwrap(th[s])
        A = np.stack([np.ones(len(s)), firing[s].astype(np.float64), 1.0 / rho[s]], 1)
        coef, *_ = np.linalg.lstsq(A, t, rcond=None)
        r = t - A @ coef
        # one robust pass: drop the 2% largest residuals (wrap-arounds, the sweep's seam)
        keep = np.abs(r) < np.quantile(np.abs(r), 0.98)
        coef, *_ = np.linalg.lstsq(A[keep], t[keep], rcond=None)
        out[k] = coef[2]
        resid_rms[k] = float(np.sqrt(np.mean((t[keep] - A[keep] @ coef) ** 2)))
    return out, resid_rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--rmin", type=float, default=1.5)
    ap.add_argument("--rmax", type=float, default=60.0)
    a = ap.parse_args()
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", stride=1)
    files = [f for f in files if nuscenes.sensor_for(f) is not None]
    pick = files[:: max(1, len(files) // a.frames)][: a.frames]
    H, R = [], []
    for f in pick:
        res = frame_offsets(f, a.rmin, a.rmax)
        if res is None:
            continue
        H.append(res[0])
        R.append(res[1])
    H, R = np.array(H), np.array(R)
    med = np.nanmedian(H, 0)
    iqr = np.nanpercentile(H, 75, 0) - np.nanpercentile(H, 25, 0)
    print(f"nuScenes val, {len(H)} frames: per laser (0 = highest) the fitted offset h_k in cm (median over frames, "
          f"IQR), residual rms in mrad")
    for k in range(dn.N_RINGS):
        print(f"  laser {k:2d}: h {100 * med[k]:+6.2f} cm (IQR {100 * iqr[k]:5.2f})  rms {1000 * np.nanmedian(R[:, k]):.3f}")
    ev, od = med[0::2], med[1::2]
    print(f"even lasers: median {100 * np.nanmedian(ev):+.2f} cm, odd lasers: {100 * np.nanmedian(od):+.2f} cm, "
          f"all: {100 * np.nanmedian(med):+.2f} cm, |h| median {100 * np.nanmedian(np.abs(med)):.2f} cm")


if __name__ == "__main__":
    main()
