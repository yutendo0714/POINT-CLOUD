"""First pass (2026-12-08, HB-135): at low rates, code each laser's chain of distinct voxels instead of its returns.

Bottom-up: at posQ 64 the lattice coder pays for every return - the step classes (which firings returned, 0.34 bpp)
and the duplicates (32.8% of the points, already cheap at 0.94 bit for same-as-previous) - although the voxel set is all
that has to be reconstructed. Top-down: chain codes (Freeman) of contours in bi-level image coding code a contour as a
walk of small steps on the pixel grid.

Per laser (the acquisition graph's scan line), the distinct consecutive voxels form a walk on the voxel grid; each step
(dx, dy, dz) with |d| <= 2 per axis is a symbol of a 125 + 1 (escape) alphabet, coded with an exact adaptive coder
(KT counts) whose context is the previous step (clipped to +-1 per axis) and the range band; escapes (depth edges,
gaps) cost an Elias-gamma code per axis; each laser's first voxel costs 3 x 12 bits. Cross-laser duplicates are not
removed (conservative). Reported per input point (bpp) next to the lattice coder's bits on the same frames.

  source env/activate.sh
  python scripts/analysis/chain_code_firstpass.py --posq 64 16 --frames 5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.sensor import read_lattice  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

OFF_MM = 131072.0


def gamma_bits(x: np.ndarray) -> np.ndarray:
    """Elias-gamma length of |x| + 1, plus a sign bit when x != 0."""
    a = np.abs(x) + 1
    return 2 * np.floor(np.log2(a)) + 1 + (x != 0)


def frame(path: str, posq: float) -> dict:
    p, laser = read_lattice(path)
    v = np.round((p * 1000.0 + OFF_MM) / posq).astype(np.int64)
    r = np.linalg.norm(p, axis=1)
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(p)]
    syms, ctxs, esc_bits, n_chain, n_first = [], [], 0.0, 0, 0
    for s, e in zip(starts, ends):
        vv = v[s:e]
        keep = np.r_[True, (vv[1:] != vv[:-1]).any(1)]
        c = vv[keep]
        rr = r[s:e][keep]
        n_first += 1
        if len(c) < 2:
            continue
        d = np.diff(c, axis=0)
        small = (np.abs(d) <= 2).all(1)
        sym = np.where(small, (d[:, 0] + 2) * 25 + (d[:, 1] + 2) * 5 + (d[:, 2] + 2), 125)
        esc_bits += float(gamma_bits(d[~small]).sum())
        prev = np.vstack([np.zeros((1, 3), dtype=np.int64), np.clip(d[:-1], -1, 1)])
        pctx = (prev[:, 0] + 1) * 9 + (prev[:, 1] + 1) * 3 + (prev[:, 2] + 1)
        prev_esc = np.r_[False, ~small[:-1]]
        band = np.searchsorted([10.0, 20.0, 40.0], rr[1:])
        syms.append(sym)
        ctxs.append(np.c_[np.where(prev_esc, 27, pctx), band])
        n_chain += len(c)
    sym = np.concatenate(syms)
    ctx = np.concatenate(ctxs)
    step_bits = adaptive_bits(sym, ctx) * len(sym)
    total = step_bits + esc_bits + n_first * 36.0
    return dict(n=len(p), chain=n_chain, steps=len(sym), esc=int((sym == 125).sum()), bits=total,
                step_bits=step_bits, esc_bits=esc_bits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posq", type=float, nargs="+", default=[64.0, 16.0])
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::400][: args.frames]
    res = {}
    for q in args.posq:
        rows = [frame(str(f), q) for f in files]
        n = sum(r["n"] for r in rows)
        out = dict(bpp=sum(r["bits"] for r in rows) / n,
                   chain_per_point=sum(r["chain"] for r in rows) / n,
                   step_bits_per_step=sum(r["step_bits"] for r in rows) / sum(r["steps"] for r in rows),
                   esc_share=sum(r["esc"] for r in rows) / sum(r["steps"] for r in rows),
                   esc_bpp=sum(r["esc_bits"] for r in rows) / n)
        res[f"{q:g}"] = out
        print(f"posQ {q:g}:", json.dumps({k: round(v, 4) for k, v in out.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
