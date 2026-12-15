"""Fit KITTI's motion compensation (5 parameters) and the 64 laser cones of every scan; cache per sequence.

  python scripts/lattice/fit_sensor_cache.py --seqs 00 01 02 03 04 05 06 07 08 09 10 --workers 8
  python scripts/lattice/fit_sensor_cache.py --root data/kitti360_seq --seqs k3_0003 k3_0007 k3_0010 --workers 4
  -> outputs/cache/kitti_sensor/<seq>.npz: m (F, 6), a (F, KMAX), c (F, KMAX), n_lasers (F,), elev_p50/p90 (F,) [mrad]
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.sensor import cone_residual, fit_sensor, lasers_from_order, tproxy, undo_motion  # noqa: E402

KMAX = 66


def one(path: str):
    p = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    laser = lasers_from_order(p)
    K = int(laser.max()) + 1
    m, a, c = fit_sensor(p, laser, sub=24)
    q = undo_motion(m, p[::8], tproxy(np.arctan2(p[::8, 1], p[::8, 0])))
    res = np.abs(cone_residual(q, laser[::8], a, c)) * 1e3
    A = np.full(KMAX, np.nan)
    C = np.full(KMAX, np.nan)
    A[:min(K, KMAX)], C[:min(K, KMAX)] = a[:KMAX], c[:KMAX]
    return m, A, C, K, np.median(res), np.percentile(res, 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=[f"{i:02d}" for i in range(11)])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--root", default="data/semantickitti",
                    help="dataset root with sequences/<seq>/velodyne (data/kitti360_seq: KITTI-360 in this layout)")
    args = ap.parse_args()
    out = ROOT / "outputs" / "cache" / "kitti_sensor"
    out.mkdir(parents=True, exist_ok=True)
    for s in args.seqs:
        files = sorted(str(f) for f in (ROOT / args.root / "sequences" / s / "velodyne").glob("*.bin"))
        with Pool(args.workers) as pool:
            res = pool.map(one, files, chunksize=16)
        m = np.stack([r[0] for r in res]); A = np.stack([r[1] for r in res]); C = np.stack([r[2] for r in res])
        K = np.array([r[3] for r in res]); e50 = np.array([r[4] for r in res]); e90 = np.array([r[5] for r in res])
        np.savez(out / f"{s}.npz", m=m, a=A, c=C, n_lasers=K, elev_p50=e50, elev_p90=e90,
                 files=np.array([Path(f).stem for f in files]))
        u, cnt = np.unique(K, return_counts=True)
        print(f"seq {s}: {len(files)} frames, lasers {dict(zip(u.tolist(), cnt.tolist()))}, elev residual p50 "
              f"median {np.median(e50):.4f} mrad (max {e50.max():.4f}), p90 median {np.median(e90):.4f}; "
              f"|v| median {np.median(np.linalg.norm(m[:, :3], axis=1)):.3f} m/sweep", flush=True)


if __name__ == "__main__":
    main()
