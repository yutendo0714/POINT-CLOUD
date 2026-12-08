"""Low-rate diagnosis of the lattice coder (bottom-up, 2026-12-08): how much does it pay for points whose voxel is
already known (a duplicate of an earlier-decoded point)? The octree codes the voxel set only, so duplicates are free
there; the lattice codes every return.

Per frame and posQ, in the coder's order (laser by laser, firings in order):
  - class of each point: dup_L1 (same voxel as the previous firing of the same laser), dup_earlier (voxel already
    occupied by any earlier point, not L1), new (first point of its voxel); unique voxels per point;
  - the trained lattice model's bits per point (range + lateral, CPU) per class;
  - "merge mode" estimate: code a class symbol per point (new / dup_L1 / dup_earlier) with an exact adaptive coder
    (context: the previous point's class and its range band), then range + lateral only for the points that are not
    dup_L1 (dup_earlier keeps its model bits: it needs an index of which earlier voxel, not modelled here), so the
    estimate is conservative.

  source env/activate.sh
  python scripts/analysis/duplicate_voxels.py --run EXP-0161 --posq 4 16 64 --frames 5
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
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

OFF_MM = 131072.0


def classes(p: np.ndarray, laser: np.ndarray, posq: float) -> np.ndarray:
    v = np.round((p * 1000.0 + OFF_MM) / posq).astype(np.int64)
    key = (v[:, 0] << 42) ^ (v[:, 1] << 21) ^ v[:, 2]
    same_laser = np.r_[False, laser[1:] == laser[:-1]]
    dup_l1 = same_laser & np.r_[False, key[1:] == key[:-1]]
    _, first = np.unique(key, return_index=True)
    is_first = np.zeros(len(p), dtype=bool)
    is_first[first] = True
    cls = np.where(is_first, 0, np.where(dup_l1, 1, 2))   # 0 new, 1 dup_L1, 2 dup_earlier
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0161")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(8)
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    files = [str(f) for f in sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::400][: args.frames]]
    res = {}
    for q in args.posq:
        acc = dict(bits=[], cls=[], rng=[], n=0, uniq=0, flag_bits=0.0)
        for f in files:
            b = collate([LatticeFrames([f])[0]])
            with torch.no_grad():
                ctx = build_context(b, q, **kw)
                bits = model(ctx).double().numpy()
            p = b["p"].numpy().astype(np.float64)
            laser = b["laser"].numpy()
            cls = classes(p, laser, q)
            r = np.linalg.norm(p, axis=1)
            band = np.searchsorted([5.0, 10.0, 20.0, 40.0], r)
            prev_cls = np.r_[0, cls[:-1]]
            prev_band = np.r_[0, band[:-1]]
            acc["flag_bits"] += adaptive_bits(cls, np.c_[prev_cls, prev_band]) * len(cls)
            acc["bits"].append(bits)
            acc["cls"].append(cls)
            acc["n"] += len(p)
            acc["uniq"] += int((cls == 0).sum())
        bits = np.concatenate(acc["bits"])
        cls = np.concatenate(acc["cls"])
        n = acc["n"]
        out = dict(unique_per_point=acc["uniq"] / n, model_bits=float(bits.mean()))
        for c, name in enumerate(("new", "dup_L1", "dup_earlier")):
            sel = cls == c
            out[f"{name}_share_points"] = float(sel.mean())
            out[f"{name}_bits"] = float(bits[sel].mean()) if sel.any() else float("nan")
            out[f"{name}_share_bits"] = float(bits[sel].sum() / bits.sum())
        merged = (bits[cls != 1].sum() + acc["flag_bits"]) / n
        out["merge_flag_bits"] = acc["flag_bits"] / n
        out["merge_estimate_bits"] = float(merged)
        out["merge_saving"] = float(merged / bits.mean() - 1.0)
        res[f"{q:g}"] = out
        print(f"posQ {q:g}:", json.dumps({k: round(v, 4) for k, v in out.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(run=args.run, results=res), indent=1))


if __name__ == "__main__":
    main()
