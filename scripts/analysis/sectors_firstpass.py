"""First pass of HB-151 (2026-12-11): the rate cost of cutting the scan into S azimuth sectors decoded in parallel,
with a model trained without sectors (the neighbours across a cut are simply missing, as at gaps and laser starts).
Estimate (bits per point, range + lateral) on test frames at each S; the sequential steps of the wavefront drop to
about 1 / S.

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/sectors_firstpass.py --run EXP-0191 --sectors 1 8 32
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
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from train_lattice import load_config, load_fb_base, make_model, with_feedback  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0191")
    ap.add_argument("--sectors", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--posq", type=float, nargs="+", default=[4, 16, 64])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    files = lidar.semantickitti_files(ROOT / "data/semantickitti", resolve_seqs("test"), 50)
    files = files[:: max(1, len(files) // args.n)][: args.n]
    ds = LatticeFrames(files, temporal=kw.get("temporal", 0) > 0)
    res = {}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            for q in args.posq:
                for S in args.sectors:
                    kws = dict(kw, sectors=S) if S > 1 else kw
                    fbk = (fb[0], dict(fb[1], sectors=S) if S > 1 else fb[1]) if fb is not None else None
                    bits = model(with_feedback(build_context(b, q, **kws), fbk, b, q, kws)).double()
                    r = res.setdefault(f"{q:g}_{S}", [0.0, 0])
                    r[0] += float(bits.sum())
                    r[1] += int(bits.shape[0])
            print(f"[{i + 1}/{len(ds)}] " + "; ".join(
                f"posQ {q:g}: " + " ".join(f"S{S} {res[f'{q:g}_{S}'][0] / res[f'{q:g}_{S}'][1]:.4f}" for S in args.sectors)
                for q in args.posq), flush=True)
    out = {k: v[0] / v[1] for k, v in res.items()}
    for q in args.posq:
        b1 = out[f"{q:g}_{args.sectors[0]}"]
        print(f"posQ {q:g}: " + ", ".join(f"S={S}: {out[f'{q:g}_{S}']:.4f} ({100 * (out[f'{q:g}_{S}'] / b1 - 1):+.2f}%)"
                                         for S in args.sectors))
    if args.out:
        Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(ROOT / args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
