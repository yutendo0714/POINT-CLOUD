"""First pass for a deeper temporal context (2026-12-17): the previous scan helps the step / slope points most
(ANA-0022 5.4 (c) / 5.8), because it saw the surfaces around an occlusion edge from another position. Would the scan
before it see them more often? Oracle coverage, no model: for each point of a dev frame (08, ground-truth poses), the
points of scan i-1 (and of i-1 and i-2) moved into this scan's sensor frame and decoded at posQ 16; inside a small
angular window around the point's direction (+-0.15 deg in azimuth and elevation), is any of them within 2 cm of the
point's depth along its direction? Reported per point kind (smooth / slope / step, as bit_breakdown.py).

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/temporal_coverage.py --n 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.data import rel_pose  # noqa: E402
from pcc.lattice.sensor import read_lattice  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

KINDS = ["smooth", "slope", "step"]


def decoded(p: np.ndarray, posq: float) -> np.ndarray:
    return (np.round((p * 1000.0 + OFF_MM) / posq) * posq - OFF_MM) / 1000.0


def moved(p: np.ndarray, T: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--posq", type=float, default=16.0)
    ap.add_argument("--win-deg", type=float, default=0.15)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", [a.seq], 1)]
    sel = files[2:: max(1, len(files) // a.n)][: a.n]
    acc = {k: {"n": 0, "cov1": 0, "cov2": 0, "cov2only": 0} for k in KINDS}
    for f in sel:
        i = int(Path(f).stem)
        p, laser = read_lattice(f)
        T1 = rel_pose(f)                                                        # i-1 -> i
        f1 = str(Path(f).with_name(f"{i - 1:06d}.bin"))
        f2 = str(Path(f).with_name(f"{i - 2:06d}.bin"))
        T21 = rel_pose(f1)                                                      # i-2 -> i-1
        if T1 is None or T21 is None:
            continue
        p1 = moved(decoded(read_lattice(f1)[0], a.posq), T1)
        p2 = moved(moved(decoded(read_lattice(f2)[0], a.posq), T21), T1)
        r = np.linalg.norm(p, axis=1)
        prev_same = np.r_[False, laser[1:] == laser[:-1]]
        rel = np.full(len(p), np.inf)
        rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
        kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))

        def ang(q):
            rq = np.linalg.norm(q, axis=1)
            return np.stack([np.arctan2(q[:, 1], q[:, 0]), np.arcsin(np.clip(q[:, 2] / np.maximum(rq, 1e-6), -1, 1))], 1), rq

        def coverage(q):
            aq, rq = ang(q)
            tree = cKDTree(aq)
            ap_, _ = ang(p)
            w = np.radians(a.win_deg)
            nb = tree.query_ball_point(ap_, r=w * np.sqrt(2), p=np.inf)
            u = p / np.maximum(r[:, None], 1e-6)
            cov = np.zeros(len(p), dtype=bool)
            for j, lst in enumerate(nb):
                if lst:
                    s = q[lst] @ u[j]                                       # depth along the point's direction
                    cov[j] = np.any(np.abs(s - r[j]) < a.tol)
            return cov

        c1 = coverage(p1)
        c12 = c1 | coverage(p2)
        for k, name in enumerate(KINDS):
            m = kind == k
            acc[name]["n"] += int(m.sum())
            acc[name]["cov1"] += int(c1[m].sum())
            acc[name]["cov2"] += int(c12[m].sum())
            acc[name]["cov2only"] += int((c12 & ~c1)[m].sum())
        print(f"{Path(f).stem}: " + "; ".join(
            f"{k} {100 * acc[k]['cov1'] / max(acc[k]['n'], 1):.1f}% -> {100 * acc[k]['cov2'] / max(acc[k]['n'], 1):.1f}%"
            for k in KINDS), flush=True)
    print(f"\ncoverage within {a.tol * 100:g} cm inside +-{a.win_deg} deg (scan i-1 -> i-1 and i-2):")
    for k in KINDS:
        v = acc[k]
        print(f"  {k:7s} points {v['n']:8d}: {100 * v['cov1'] / v['n']:.1f}% -> {100 * v['cov2'] / v['n']:.1f}% "
              f"(+{100 * v['cov2only'] / v['n']:.1f} points only from i-2)")
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(acc, indent=1))


if __name__ == "__main__":
    main()
