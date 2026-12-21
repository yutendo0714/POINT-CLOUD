"""HB-210 (2026-12-21): does the inter lattice use the previous scan where it predicts well? Per point: the intra and the
inter run's bits (range + lateral) and the relative range residual of the nearest placed previous point on the same
laser (by azimuth, prev_placement at posQ 4); the inter gain by residual class. If the KITTI model under-trusts the
previous scan, its gain on the well-predicted points stays far below nuScenes'.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/inter_gain_by_residual.py \
      --intra EXP-0213 --inter EXP-0225 --dataset kitti --stride 400
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from inter_gain_by_kind import load_run, point_bits  # noqa: E402
from pcc.lattice.context import prev_placement, undo_motion  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for  # noqa: E402

EDGES = [0.0, 0.003, 0.01, 0.03, 0.1, np.inf]


def residuals(b) -> np.ndarray:
    """|r - r_prev| / r of the nearest placed previous point on the same laser (inf where none)."""
    with torch.no_grad():
        qpp, _, lpp, _, _, _ = prev_placement(b, 4.0, dedup=True)
    lz = b["laser"].numpy()
    qt = (undo_motion(b["m"], b["p"], tt=b["tt"]) if "tt" in b else undo_motion(b["m"], b["p"])).numpy()
    az, r = np.arctan2(qt[:, 1], qt[:, 0]), np.hypot(qt[:, 0], qt[:, 1])
    pq, pl = qpp.numpy(), lpp.numpy()
    paz, pr = np.arctan2(pq[:, 1], pq[:, 0]), np.hypot(pq[:, 0], pq[:, 1])
    out = np.full(len(lz), np.inf)
    for k in np.unique(lz):
        m, mp = lz == k, pl == k
        if mp.sum() < 2:
            continue
        o = np.argsort(paz[mp])
        pa, prk = paz[mp][o], pr[mp][o]
        j = np.clip(np.searchsorted(pa, az[m]), 1, len(pa) - 1)
        jj = np.where(np.abs(pa[j] - az[m]) < np.abs(pa[j - 1] - az[m]), j, j - 1)
        out[m] = np.abs(prk[jj] - r[m]) / r[m]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intra", required=True)
    ap.add_argument("--inter", required=True)
    ap.add_argument("--dataset", choices=["nuscenes", "kitti"], default="kitti")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 64.0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.dataset == "nuscenes":
        from pcc.data import nuscenes
        files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, a.stride)
    else:
        from pcc.data import lidar
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    runs = {"intra": load_run(a.intra, a.device), "inter": load_run(a.inter, a.device)}
    ds = {k: frames_for(files, v[1]) for k, v in runs.items()}
    acc = {f"{q:g}": {"intra": [], "inter": []} for q in a.posq}
    res_all = []
    with torch.no_grad():
        for i in range(len(files)):
            bi, bt = collate([ds["intra"][i]]), collate([ds["inter"][i]])
            if len(bt["pp"]) == 0:
                continue
            res_all.append(residuals(bt))
            for q in a.posq:
                acc[f"{q:g}"]["intra"].append(point_bits(*runs["intra"], bi, q, a.device))
                acc[f"{q:g}"]["inter"].append(point_bits(*runs["inter"], bt, q, a.device))
            print(f"{i + 1} / {len(files)}", flush=True)
    res = np.concatenate(res_all)
    out = {}
    for q, d in acc.items():
        x0, x1 = np.concatenate(d["intra"]), np.concatenate(d["inter"])
        rows = []
        print(f"\nposQ {q}: {len(x0)} points, intra {x0.mean():.3f} -> inter {x1.mean():.3f} ({100 * (x1.mean() / x0.mean() - 1):+.1f}%)")
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            m = (res >= lo) & (res < hi)
            if not m.any():
                continue
            row = dict(lo=lo, hi=hi if np.isfinite(hi) else None, share=float(m.mean()), intra=float(x0[m].mean()),
                       inter=float(x1[m].mean()), change=float(x1[m].mean() / x0[m].mean() - 1))
            rows.append(row)
            print(f"  residual {100 * lo:5.1f}-{100 * hi if np.isfinite(hi) else float('inf'):5.1f}%: {m.mean():6.1%} of the points, "
                  f"{row['intra']:6.3f} -> {row['inter']:6.3f} bits ({100 * row['change']:+6.1f}%)")
        out[q] = rows
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(dict(intra=a.intra, inter=a.inter, dataset=a.dataset, rates=out), indent=1))


if __name__ == "__main__":
    main()
