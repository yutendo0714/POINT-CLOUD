"""Does the previous scan help where the vertical edge fails? (2026-12-22; the research axis of the review of 2026-12-22:
"where spatial neighbours are missing, the previous scan makes up part of it" - here the vertical neighbour.)

Per point of dev / val frames, the intra and the inter run's bits (model.last_parts, range + lateral) by whether its
row-above neighbour sees the same surface: the return of the laser above (laser - 1, the lattice's order: laser 0 is the
top) nearest in azimuth, its range within 1% of the point's ("U agrees") or not ("U disagrees"), or no return of the
laser above within 1 deg ("no U"; e.g. the top laser, sky above). True points: a diagnostic of where the gain sits,
not a codec feature. If the time edges stand in for the vertical edges, the inter gain concentrates on "U disagrees",
and a sparser sensor (nuScenes, 1.33 deg between lasers against KITTI's 0.4) has more such points.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/inter_gain_by_vertical.py \
      --dataset kitti --intra EXP-0254 --inter EXP-0265 --stride 400
  ... --dataset nuscenes --intra EXP-0205 --inter EXP-0243 --stride 300
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from inter_gain_by_kind import load_run, point_bits  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for  # noqa: E402

CLASSES = ["U agrees", "U disagrees", "no U"]


def vertical_class(p: np.ndarray, laser: np.ndarray, tol: float = 0.01) -> np.ndarray:
    r = np.linalg.norm(p, axis=1)
    az = np.arctan2(p[:, 1], p[:, 0])
    cls = np.full(len(p), 2)
    for k in np.unique(laser):
        m = np.where(laser == k)[0]
        up = np.where(laser == k - 1)[0]
        if len(up) < 2:
            continue
        o = np.argsort(az[up])
        a_up, r_up = az[up][o], r[up][o]
        j = np.clip(np.searchsorted(a_up, az[m]), 1, len(a_up) - 1)
        jj = np.where(np.abs(a_up[j] - az[m]) < np.abs(a_up[j - 1] - az[m]), j, j - 1)
        near = np.abs(a_up[jj] - az[m]) < math.radians(1.0)
        agree = np.abs(r_up[jj] - r[m]) < tol * r[m]
        cls[m] = np.where(near, np.where(agree, 0, 1), 2)
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intra", required=True)
    ap.add_argument("--inter", required=True)
    ap.add_argument("--dataset", choices=["nuscenes", "kitti"], default="kitti")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.dataset == "nuscenes":
        from pcc.data import nuscenes
        files = nuscenes.split_files(ROOT / "data/nuscenes", "val", True, a.stride)
    else:
        from pcc.data import lidar
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    runs = {"intra": load_run(a.intra, "cpu"), "inter": load_run(a.inter, "cpu")}
    ds = {k: frames_for(files, v[1]) for k, v in runs.items()}
    acc = {f"{q:g}": {"intra": [], "inter": []} for q in a.posq}
    cls_all = []
    with torch.no_grad():
        for i in range(len(files)):
            bi, bt = collate([ds["intra"][i]]), collate([ds["inter"][i]])
            assert torch.equal(bi["p"], bt["p"]), "the two runs' frames differ"
            if "pp" in bt and len(bt["pp"]) == 0:
                continue                                   # no previous scan (a sequence's / scene's first)
            cls_all.append(vertical_class(bi["p"].numpy().astype(np.float64), bi["laser"].numpy()))
            for q in a.posq:
                acc[f"{q:g}"]["intra"].append(point_bits(*runs["intra"], bi, q, "cpu"))
                acc[f"{q:g}"]["inter"].append(point_bits(*runs["inter"], bt, q, "cpu"))
            print(f"{i + 1} / {len(files)}", flush=True)
    cls = np.concatenate(cls_all)
    out = {}
    print(f"\n{a.dataset}: {a.intra} -> {a.inter}, {len(cls_all)} frames, {len(cls)} points")
    for q, d in acc.items():
        bi, bt = np.concatenate(d["intra"]), np.concatenate(d["inter"])
        dtot = bt.sum() - bi.sum()
        print(f"posQ {q}: intra {bi.mean():.3f} -> inter {bt.mean():.3f} bits/pt ({100 * (bt.mean() / bi.mean() - 1):+.1f}%)")
        rows = []
        for k, name in enumerate(CLASSES):
            m = cls == k
            if not m.any():
                continue
            row = dict(cls=name, share=float(m.mean()), intra=float(bi[m].mean()), inter=float(bt[m].mean()),
                       change=float(bt[m].mean() / bi[m].mean() - 1), gain_share=float((bt[m].sum() - bi[m].sum()) / dtot),
                       saved_bits_per_pt=float(bi[m].mean() - bt[m].mean()))
            rows.append(row)
            print(f"  {name:12s} {row['share']:6.1%} of the points: {row['intra']:6.3f} -> {row['inter']:6.3f} bits "
                  f"({100 * row['change']:+6.1f}%, {row['saved_bits_per_pt']:+.3f} bits saved / pt), "
                  f"{100 * row['gain_share']:5.1f}% of the change")
        out[q] = rows
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(dict(intra=a.intra, inter=a.inter, dataset=a.dataset, rates=out), indent=1))


if __name__ == "__main__":
    main()
