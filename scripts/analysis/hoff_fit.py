"""HB-192 (2026-12-19): per-laser horizontal ray offset h_k of KITTI's HDL-64E (the emitters sit off the axis; the
observed azimuth = firing azimuth + atan(h_k / rho)): d_theta = n_f * P + h * d(1/rho) + noise (consecutive returns of a laser,
n_f firings, P = 1.845 units). Alternate: n_f = round((d_theta - h d(1/rho)) / P); h = LS of (d_theta - n_f P) on
d(1/rho). Pooled over frames; also per frame for the spread. Units: radians, metres. Scene-biased per laser (the magnitudes vary by sequence); the codec uses one constant
chosen by the step cost (hoff_steps_lat3.py).

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/hoff_fit.py 08 400 6
"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar
from pcc.lattice.data import LatticeFrames
from pcc.lattice.context import UNIT
from pcc.lattice.sensor import read_lattice, undo_motion, tproxy

seqs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["08"]
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 400
nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 6
P = 1.845 * UNIT
files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", seqs, stride)][1:1 + nmax]
X = {k: [] for k in range(64)}; Y = {k: [] for k in range(64)}; FR = {k: [] for k in range(64)}
for fi, f in enumerate(files):
    ds = LatticeFrames([f])
    m, a, c = ds.sensor(f)
    xyz, laser = read_lattice(f)
    q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
    th = np.arctan2(q[:, 1], q[:, 0]); rho = np.hypot(q[:, 0], q[:, 1])
    for k in range(64):
        ix = np.where(laser == k)[0]
        if len(ix) < 50:
            continue
        t = np.unwrap(th[ix]); inv = 1.0 / np.maximum(rho[ix], 0.5)
        X[k].append(np.diff(inv)); Y[k].append(np.diff(t)); FR[k].append(np.full(len(ix) - 1, fi))
res = {}
for k in range(64):
    if not X[k]:
        continue
    x = np.concatenate(X[k]); y = np.concatenate(Y[k]); fr = np.concatenate(FR[k])
    h = 0.0
    for it in range(8):
        nf = np.maximum(1, np.round((y - h * x) / P))
        r = y - nf * P
        sel = (nf <= 8) & (np.abs(r - h * x) < 0.7 * UNIT)
        h = float(np.sum(x[sel] * r[sel]) / np.sum(x[sel] ** 2))
    rr = r[sel] - h * x[sel]
    per = []
    for fi in range(len(files)):
        s2 = sel & (fr == fi)
        if s2.sum() > 30 and np.sum(x[s2] ** 2) > 0:
            per.append(float(np.sum(x[s2] * r[s2]) / np.sum(x[s2] ** 2)))
    big = sel & (np.abs(x) > 0.02)
    res[k] = dict(h=h, per_frame=per, n=int(sel.sum()), n_edges=int(big.sum()),
                  rms_before=float(np.std(r[sel])), rms_after=float(np.std(rr)))
print("laser: h (cm) pooled | per frame | rms of step residual (mrad) before -> after | steps with |d(1/rho)| > 0.02")
for k, v in res.items():
    print(f"{k:2d}: {100 * v['h']:+6.2f} | " + " ".join(f"{100 * p:+5.1f}" for p in v["per_frame"]) +
          f" | {1e3 * v['rms_before']:.3f} -> {1e3 * v['rms_after']:.3f} | {v['n_edges']}")
out = ROOT / "outputs/runs/ANA-0024" / f"hoff_{'_'.join(seqs)}.json"
out.write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))
