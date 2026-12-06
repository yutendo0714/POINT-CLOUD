"""Bits per point of a trained run, per octree level, on chosen raw KITTI frames (ANA-0009: which levels' bits would
coding on the acquisition graph replace?). Estimated rate (the model's code length), as in the validation.

  python scripts/analysis/level_bits_frames.py EXP-0123 --seq 08 --frames 10 --stride 400 --posq 4 16 64 \
      --out outputs/runs/ANA-0009/level_bits_EXP-0123.json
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from split_group_bits import load_run  # noqa: E402
from pcc.engine.evaluate import frame_bxyz  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--ckpt", default="final", choices=["final", "last"])
    ap.add_argument("--mem-frac", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    cfg, model, which = load_run(args.run, args.ckpt)
    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[::args.stride]
    files = files[: args.frames]
    out = dict(run=args.run, which=which, frames=[f.stem for f in files], posq={})
    with torch.no_grad():
        for posq in args.posq:
            lv_bits, npts, per_frame = {}, 0, []
            for f in files:
                o = model(frame_bxyz(str(f), posq, False, "cuda"), posq=posq, return_details=True)
                fb = 0.0
                for lv in o["levels"]:
                    b = int(lv["bitdepth"])
                    s = float((lv["bits_s0"] + lv["bits_s1"]).double().sum())
                    lv_bits[b] = lv_bits.get(b, 0.0) + s
                    fb += s
                pts = int(o["n_points"])                  # input points, duplicates included (as all our bpp)
                npts += pts
                per_frame.append(dict(frame=f.stem, points=pts, bits=fb, bpp=fb / pts))
            tot = sum(lv_bits.values())
            out["posq"][f"{posq:g}"] = dict(
                bpp=tot / npts, per_level_bpp={str(b): v / npts for b, v in sorted(lv_bits.items())},
                per_level_share={str(b): v / tot for b, v in sorted(lv_bits.items())}, per_frame=per_frame)
            print(f"posQ {posq:g}: {tot / npts:.3f} bpp over {len(files)} frames ({which}); per level bpp: " +
                  ", ".join(f"b{b} {v / npts:.2f}" for b, v in sorted(lv_bits.items())), flush=True)
    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
