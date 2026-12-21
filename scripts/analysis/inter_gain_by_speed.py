"""ANA-0027 / HB-210 (2026-12-21): the change between two lattice runs' per-frame estimates (eval_<tag>.json "val") by the
ego speed between the frame and its previous one (KITTI dev 08 every 10th scan: the relative pose / 0.1 s; nuScenes val
keyframes every --stride: the previous sweep's pose / its time gap). Bit-weighted per speed bin.

  python scripts/analysis/inter_gain_by_speed.py --ref EXP-0254 --run EXP-0265 --dataset kitti
  python scripts/analysis/inter_gain_by_speed.py --ref EXP-0205 --run EXP-0243 --dataset nuscenes
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

BINS = [0.0, 0.5, 3.0, 6.0, 9.0, 40.0]


def speeds(dataset: str, stride: int) -> np.ndarray:
    if dataset == "kitti":
        from pcc.data import lidar
        from pcc.lattice.data import rel_pose
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], stride)]
        out = []
        for f in files:
            T = rel_pose(f)
            out.append(np.nan if T is None else float(np.linalg.norm(np.asarray(T)[:3, 3]) / 0.1))
        return np.array(out)
    from pcc.data import nuscenes
    files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, stride)
    out = []
    for f in files:
        pf, T = nuscenes.prev_sweep(f)
        if pf is None:
            out.append(np.nan)
            continue
        dt = (int(Path(f).name.split("__")[-1].split(".")[0]) - int(Path(pf).name.split("__")[-1].split(".")[0])) / 1e6
        out.append(float(np.linalg.norm(T[:3, 3]) / dt))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--dataset", choices=["kitti", "nuscenes"], default="kitti")
    ap.add_argument("--stride", type=int, default=None, help="default: KITTI 10 (408 dev frames), nuScenes 20 (301)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    stride = a.stride or (10 if a.dataset == "kitti" else 20)
    ev0 = json.loads((ROOT / "outputs/runs" / a.ref / f"eval_{a.tag}.json").read_text())["val"]
    ev1 = json.loads((ROOT / "outputs/runs" / a.run / f"eval_{a.tag}.json").read_text())["val"]
    sp = speeds(a.dataset, stride)
    out = {}
    print(f"{a.run} vs {a.ref} by ego speed ({a.dataset}; speed quartiles {np.nanpercentile(sp, [25, 50, 75]).round(1)} m/s)")
    for q in ev0:
        x0, x1 = np.array(ev0[q]["per_frame"]), np.array(ev1[q]["per_frame"])
        n = min(len(x0), len(x1), len(sp))
        x0, x1, s = x0[:n], x1[:n], sp[:n]
        rows = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = np.isfinite(s) & (s >= lo) & (s < hi)
            if m.any():
                rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), change=float(x1[m].sum() / x0[m].sum() - 1)))
        out[q] = rows
        print(f"  posQ {q:>3s}: " + " | ".join(f"{r['lo']:g}-{r['hi']:g} m/s (n={r['n']}) {100 * r['change']:+.1f}%" for r in rows))
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(dict(ref=a.ref, run=a.run, dataset=a.dataset, rates=out), indent=1))


if __name__ == "__main__":
    main()
