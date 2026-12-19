"""HB-195 (2026-12-19): would an encoder that picks the emitter offset H per frame (by the frame's LAT3 step cost) pick
the fixed 2.6 cm on KITTI? Per frame, LAT3 code length for H in a grid (h_k = -H even / +H odd lasers; negative H =
the opposite parity), the argmin and its cost against H = 2.6 cm. Dev / training frames only.

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/hoff_per_frame.py 08 100 41
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import UNIT  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion  # noqa: E402
from temporal_gaps_firstpass import lat3_extra  # noqa: E402

GRID = [-2.6, 0.0, 1.3, 2.0, 2.3, 2.6, 2.9, 3.2, 3.9]


def lat3_bits(th, rho, laser, H):
    K = int(laser.max()) + 1
    ut, counts, th0k = [], [], []
    for k in range(K):
        ix = np.where(laser == k)[0]
        if len(ix) == 0:
            ut.append(np.zeros(0, dtype=np.int64)); counts.append(0); th0k.append(0.0); continue
        hk = (1 if k % 2 else -1) * H / 100.0
        t = np.unwrap(th[ix]) - np.arctan2(hk, np.sqrt(np.maximum(rho[ix] ** 2 - hk * hk, 1e-6)))
        n = np.maximum(np.round(np.diff(t) / UNIT), 1)
        ut.append(np.r_[0, np.cumsum(n)].astype(np.int64)); counts.append(len(ix))
        th0k.append(float(np.angle(np.exp(1j * t[0]))))
    a0 = codec.start_units(codec.quant_side(np.array(th0k), np.zeros(K), np.zeros(K))[0])
    b3, _ = lat3_extra(ut, counts, a0)
    return b3


def main():
    seq, stride, nfr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", [seq], stride)]
    files = [f for f in files if int(Path(f).stem) > 0][:nfr]
    rows = []
    for f in files:
        ds = LatticeFrames([f]); m, a, c = ds.sensor(f)
        xyz, laser = read_lattice(f)
        q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
        th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
        rho = np.hypot(q[:, 0], q[:, 1])
        bits = {H: lat3_bits(th, rho, laser, H) for H in GRID}
        best = min(bits, key=bits.get)
        rows.append(dict(file=f, n=len(xyz), bits={str(k): v for k, v in bits.items()}, best=best))
        print(f"{Path(f).stem}: best H {best:+.1f} cm, LAT3 at 2.6 {bits[2.6] / len(xyz):.4f} bpp, best "
              f"{bits[best] / len(xyz):.4f} ({100 * (bits[best] / bits[2.6] - 1):+.2f}%), at 0 {bits[0.0] / len(xyz):.4f}",
              flush=True)
    bests = [r["best"] for r in rows]
    gain = np.mean([(r["bits"][str(r["best"])] - r["bits"]["2.6"]) / r["n"] for r in rows])
    print(f"{seq}: best H counts {dict(zip(*np.unique(bests, return_counts=True)))}; per-frame choice vs fixed 2.6: "
          f"{gain:+.4f} bpp (+1 byte of side information = {8 / np.mean([r['n'] for r in rows]):.5f} bpp)")
    out = ROOT / f"outputs/runs/ANA-HB192/hoff_per_frame_{seq}_s{stride}.json"
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
