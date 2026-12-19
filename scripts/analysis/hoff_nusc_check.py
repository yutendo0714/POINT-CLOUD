"""HB-192 (2026-12-19), nuScenes: does' HDL-32E carry a horizontal emitter offset? Residual of the observed azimuth (motion undone) against
the firing azimuth th0 + unit * u, regressed on 1/rho per laser (val keyframes, the selection split)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import nuscenes
from pcc.lattice.data_nuscenes import frame_inputs
from pcc.lattice.sensor import undo_motion
files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, 20)[:12]
X = {}; Y = {}
for f in files:
    d = frame_inputs(f)
    p, laser, u, th0, unit = d["p"], d["laser"], d["u"], d["th0"], d["unit"][0]
    tt = d["tt"]
    q = undo_motion(d["m"][0], p, tt)
    th = np.arctan2(q[:, 1], q[:, 0]); rho = np.hypot(q[:, 0], q[:, 1])
    for k in range(32):
        ix = np.where(laser == k)[0]
        if len(ix) < 200:
            continue
        nomk = th0[ix] + unit * u[ix]
        r = np.angle(np.exp(1j * (th[ix] - nomk)))
        r = r - np.median(r)
        sel = (np.abs(r) < 0.01) & (rho[ix] > 1.5)
        X.setdefault(k, []).append(1.0 / rho[ix][sel]); Y.setdefault(k, []).append(r[sel])
print("laser: h (cm) from r = c + h / rho | corr")
for k in sorted(X):
    x = np.concatenate(X[k]); y = np.concatenate(Y[k])
    A = np.c_[x, np.ones_like(x)]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    print(f"{k:2d}: h = {100 * coef[0]:+6.2f} cm  corr {np.corrcoef(x, y)[0, 1]:+.2f}  rms {1e3 * np.std(y):.3f} mrad  n {len(x)}")
