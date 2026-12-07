"""Where does the best lattice range coder spend its bits? (bottom-up diagnosis, 2026-12-08)

Per point bits of a trained lattice model (CPU) on the first-pass frames, broken down by
  - the depth change from the previous firing (truth, diagnostic): smooth (< 2 cm), mid, edge (> 10 cm)
  - range bin, and the noise-floor reference: a discretised Gaussian of sigma = 1.5 / 2.0 cm in the point's bins
  - which kind of mixture component carries most of the probability of the true bin (free / neighbour anchor /
    hypothesis anchor), from the model's own mixture (diagnostic)

  source env/activate.sh
  python scripts/analysis/lattice_bits_breakdown.py --run EXP-0143 --posq 4 16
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
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import log_bin_prob  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

RB = np.array([5.0, 10.0, 20.0, 40.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0143")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--frames", type=int, default=10)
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
        acc = {}
        for f in files:
            b = collate([LatticeFrames([f])[0]])
            with torch.no_grad():
                ctx = build_context(b, q, **kw)
                bits = model(ctx).numpy()
            p = b["p"].numpy()
            laser = b["laser"].numpy()
            r = np.linalg.norm(p, axis=1)
            prev_ok = np.r_[False, laser[1:] == laser[:-1]]
            dz = np.abs(r - np.r_[r[:1], r[:-1]])
            cls = np.where(~prev_ok, "first", np.where(dz < 0.02, "smooth", np.where(dz > 0.10, "edge", "mid")))
            rb = np.searchsorted(RB, r)
            # noise floor: discretised Gaussian in the point's bins (width = the bin in metres along the ray)
            width = np.exp(ctx["hi"].numpy()) - np.exp(ctx["lo"].numpy())
            for sig in (0.015, 0.02):
                fl = np.maximum(np.log2(sig * math.sqrt(2 * math.pi * math.e) / width), 0)
                acc.setdefault(f"floor_{sig * 100:g}cm", []).append(fl)
            acc.setdefault("bits", []).append(bits)
            acc.setdefault("cls", []).append(cls)
            acc.setdefault("rb", []).append(rb)
        bits = np.concatenate(acc["bits"])
        cls = np.concatenate(acc["cls"])
        rb = np.concatenate(acc["rb"])
        out = dict(mean=float(bits.mean()), floor_1p5=float(np.concatenate(acc["floor_1.5cm"]).mean()),
                   floor_2=float(np.concatenate(acc["floor_2cm"]).mean()))
        for c in ("smooth", "mid", "edge", "first"):
            sel = cls == c
            out[f"{c}_share_points"] = float(sel.mean())
            out[f"{c}_share_bits"] = float(bits[sel].sum() / bits.sum())
            out[f"{c}_bits"] = float(bits[sel].mean()) if sel.any() else float("nan")
        for g in range(len(RB) + 1):
            sel = rb == g
            out[f"r{g}_share_points"] = float(sel.mean())
            out[f"r{g}_bits"] = float(bits[sel].mean())
        res[f"{q:g}"] = out
        print(f"posQ {q:g}:", json.dumps({k: round(v, 3) for k, v in out.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(run=args.run, results=res), indent=1))


if __name__ == "__main__":
    main()
