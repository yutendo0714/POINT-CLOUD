"""HB-192 (2026-12-19): step classes (LAT2 / LAT3 code lengths, the codec's coders) with u from the observed azimuths
(today) vs from the firing azimuths, observed - atan(h_k / rho), h_k = -H (even lasers) / +H (odd), per block.
Also the step-fraction spread (d_theta / UNIT - round) raw vs corrected, overall and at range edges.

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/hoff_steps_lat3.py 00 450 8 2.6 2.6
  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/hoff_steps_lat3.py 08 400 10 2.6 2.6
"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.data import lidar
from pcc.lattice import codec
from pcc.lattice.data import LatticeFrames
from pcc.lattice.context import UNIT
from pcc.lattice.sensor import read_lattice, undo_motion, tproxy
from temporal_gaps_firstpass import lat3_extra

# argv: seq stride n Hupper Hlower (cm): h_k = sign_k * H (odd lasers +, even -), upper block 0..31, lower 32..63
seq, stride, nfr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
Hu, Hl = float(sys.argv[4]) / 100, float(sys.argv[5]) / 100
H = {k: (1 if k % 2 else -1) * (Hu if k < 32 else Hl) for k in range(64)}
hscale = 1.0
files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", [seq], stride)]
files = [f for f in files if int(Path(f).stem) > 0][:nfr]
acc = {"raw": [0.0, 0.0, 0.0], "cor": [0.0, 0.0, 0.0]}
fr = {"raw": [[], []], "cor": [[], []]}
N = 0
for f in files:
    ds = LatticeFrames([f]); m, a, c = ds.sensor(f)
    xyz, laser = read_lattice(f)
    q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi); rho = np.hypot(q[:, 0], q[:, 1])
    K = int(laser.max()) + 1
    for tag in ("raw", "cor"):
        ut, counts, th0k = [], [], []
        for k in range(K):
            ix = np.where(laser == k)[0]
            if len(ix) == 0:
                ut.append(np.zeros(0, dtype=np.int64)); counts.append(0); th0k.append(0.0); continue
            t = np.unwrap(th[ix])
            if tag == "cor":
                t = t - np.arctan(hscale * H.get(k, 0.0) / np.maximum(rho[ix], 0.5))
            dt = np.diff(t) / UNIT
            n = np.maximum(np.round(dt), 1)
            ut.append(np.r_[0, np.cumsum(n)].astype(np.int64)); counts.append(len(ix))
            th0k.append(float(np.angle(np.exp(1j * t[0]))))
            dinv = np.abs(np.diff(1.0 / np.maximum(rho[ix], 0.5)))
            fr[tag][0].append(np.abs(dt - np.round(dt))); fr[tag][1].append(dinv)
        th0k = np.array(th0k)
        a0 = codec.start_units(codec.quant_side(th0k, np.zeros(K), np.zeros(K))[0])
        b3, g3 = lat3_extra(ut, counts, a0)
        e2 = codec.Enc(); codec.code_steps(e2, ut, counts)
        acc[tag][0] += b3; acc[tag][1] += g3; acc[tag][2] += e2.bits["steps"]
    N += len(xyz)

for tag in ("raw", "cor"):
    x = np.concatenate(fr[tag][0]); e = np.concatenate(fr[tag][1]) > 0.02
    print(f"{tag}: step |fraction| median {np.median(x):.3f} (edges {np.median(x[e]):.3f}, {e.mean():.1%} of steps), "
          f"p90 {np.quantile(x, .9):.3f} (edges {np.quantile(x[e], .9):.3f})")
print(f"{seq} H {100*Hu:.1f}/{100*Hl:.1f} cm: LAT3 {acc['raw'][0] / N:.4f} -> {acc['cor'][0] / N:.4f} bpp "
      f"({100 * (acc['cor'][0] / acc['raw'][0] - 1):+.1f}%), gaps {acc['raw'][1] / N:.4f} -> {acc['cor'][1] / N:.4f}, "
      f"LAT2 {acc['raw'][2] / N:.4f} -> {acc['cor'][2] / N:.4f}")
