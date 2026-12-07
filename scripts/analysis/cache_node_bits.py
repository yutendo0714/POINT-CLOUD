"""Cache the per-node bits of a trained octree model on the first-pass frames (seq 08, every 400th frame), so the
learning-free first passes (l04_phase.py and later ones) can compare with it without the GPU.

Output: outputs/runs/FIRSTPASS/node_bits/<run>_q<posQ>/<frame>.npz with, per level, the node coordinates at that
level (int64, (n, 3)) and the bits the model spends coding the node's children (s0 + s1).

  source env/activate.sh
  python scripts/analysis/cache_node_bits.py EXP-0123 --posq 4 16 --frames 10 --stride 400 --mem-frac 0.12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from split_group_bits import load_run  # noqa: E402
from pcc.engine.evaluate import frame_bxyz  # noqa: E402

OUT = ROOT / "outputs" / "runs" / "FIRSTPASS" / "node_bits"


def cache_dir(run: str, posq: float) -> Path:
    return OUT / f"{run}_q{posq:g}"


def load_node_bits(run: str, posq: float, stem: str):
    """{bitdepth: (sorted keys, bits)} and the total bitdepth B; None if not cached."""
    f = cache_dir(run, posq) / f"{stem}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    B = int(z["B"])
    out = {}
    for b in z["levels"].tolist():
        c = z[f"c{b}"]
        key = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
        srt = np.argsort(key)
        out[int(b)] = (key[srt], z[f"b{b}"][srt].astype(np.float64))
    return out, B


def subtree_bits(nb, B: int, k: int, v: np.ndarray) -> np.ndarray:
    """Bits the model spends on the subtree of each voxel's cell k levels up (levels B-k .. B-1), NaN if missing."""
    tot = np.zeros(len(v))
    for b in range(B - k, B):
        if b not in nb:
            return np.full(len(v), np.nan)
        keys, bits = nb[b]
        nodes = v >> (B - b)
        kk = (nodes[:, 0] << 42) | (nodes[:, 1] << 21) | nodes[:, 2]
        j = np.clip(np.searchsorted(keys, kk), 0, len(keys) - 1)
        tot += np.where(keys[j] == kk, bits[j], np.nan)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0])
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--mem-frac", type=float, default=0.12)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    cfg, model, which = load_run(args.run, "final")
    print(f"[cache] {args.run}: {which}", flush=True)
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::args.stride][: args.frames]
    for q in args.posq:
        d = cache_dir(args.run, q)
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            with torch.no_grad():
                o = model(frame_bxyz(str(f), q, False, "cuda"), posq=q, return_details=True)
            arrs, levels = {}, []
            for lv in o["levels"]:
                b = int(lv["bitdepth"])
                levels.append(b)
                arrs[f"c{b}"] = lv["coords"].long().cpu().numpy()
                arrs[f"b{b}"] = (lv["bits_s0"] + lv["bits_s1"]).float().cpu().numpy()
            np.savez_compressed(d / f"{f.stem}.npz", B=int(o["total_bitdepth"]), levels=np.array(levels), **arrs)
            tot = sum(float(arrs[f"b{b}"].sum()) for b in levels)
            print(f"[cache] posQ {q:g} {f.stem}: {tot / 1:.0f} bits over {len(levels)} levels", flush=True)
            del o
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
