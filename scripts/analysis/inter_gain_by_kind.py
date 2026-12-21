"""HB-209 (2026-12-21): where does the previous scan's gain go? Per point, the model's bits (range + lateral,
model.last_parts) of an intra and an inter lattice run on the same frames, grouped by the kind of point along its laser
(as class_bits.py: the range change from the laser's previous return - smooth < 1%, slope 1-10%, step > 10%, and the
laser's first return), per rate: each kind's share of the points, its bits under both runs, its change and its share
of the total change. nuScenes (val keyframes; inter = the previous sweep, 0.05 s) or KITTI (dev 08; the previous scan).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/inter_gain_by_kind.py \
      --intra EXP-0205 --inter EXP-0243 --dataset nuscenes --stride 300 --device cpu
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
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages  # noqa: E402

KINDS = ["smooth", "slope", "step", "first"]


def load_run(run: str, device: str):
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), device) if cfg["model"].get("fb_base") else None
    return model, kw, fb


def point_bits(model, kw, fb, b, q, device):
    bd = {k_: v.to(device) for k_, v in b.items()}
    model(with_messages(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw), model))
    rng, lat = (x.cpu().numpy() for x in model.last_parts)
    return rng + lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intra", required=True)
    ap.add_argument("--inter", required=True)
    ap.add_argument("--dataset", choices=["nuscenes", "kitti"], default="nuscenes")
    ap.add_argument("--stride", type=int, default=300, help="nuScenes: val keyframes; KITTI: 08 scans")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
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
    kinds = []
    with torch.no_grad():
        for i in range(len(files)):
            bi, bt = collate([ds["intra"][i]]), collate([ds["inter"][i]])
            assert torch.equal(bi["p"], bt["p"]), "the two runs' frames differ"
            p, laser = bi["p"].numpy(), bi["laser"].numpy()
            r = np.linalg.norm(p, axis=1)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            rel = np.full(len(p), np.inf)
            rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
            kinds.append(np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2))))
            no_prev = "pp" in bt and len(bt["pp"]) == 0
            for q in a.posq:
                acc[f"{q:g}"]["intra"].append(point_bits(*runs["intra"], bi, q, a.device))
                acc[f"{q:g}"]["inter"].append(point_bits(*runs["inter"], bt, q, a.device))
            print(f"{i + 1} / {len(files)} {Path(files[i]).name} {len(p)} points{' (no previous scan)' if no_prev else ''}",
                  flush=True)
    kind = np.concatenate(kinds)
    out = {}
    for q, d in acc.items():
        bi, bt = np.concatenate(d["intra"]), np.concatenate(d["inter"])
        dtot = bt.sum() - bi.sum()
        rows = []
        print(f"\nposQ {q}: {len(bi)} points; intra {bi.mean():.3f}, inter {bt.mean():.3f} bits/pt ({100 * (bt.mean() / bi.mean() - 1):+.1f}%)")
        for k, name in enumerate(KINDS):
            m = kind == k
            if not m.any():
                continue
            row = dict(kind=name, share=float(m.mean()), intra=float(bi[m].mean()), inter=float(bt[m].mean()),
                       change=float(bt[m].mean() / bi[m].mean() - 1), gain_share=float((bt[m].sum() - bi[m].sum()) / dtot))
            rows.append(row)
            print(f"  {name:7s} {row['share']:6.1%} of the points: {row['intra']:6.3f} -> {row['inter']:6.3f} bits "
                  f"({100 * row['change']:+6.1f}%), {100 * row['gain_share']:5.1f}% of the change")
        out[q] = rows
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(dict(intra=a.intra, inter=a.inter, dataset=a.dataset, stride=a.stride,
                                                  frames=len(files), rates=out), indent=1))


if __name__ == "__main__":
    main()
