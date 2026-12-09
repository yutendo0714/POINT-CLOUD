"""First pass of HB-140 (2026-12-09): coarsen the acquisition graph at coarse rates. The decoder must reproduce the voxel
set, not every return: a return whose voxel was already decoded adds nothing. Contract those graph nodes - the encoder
drops them, the decoder never sees them (lossless for the voxel set; the header's per-laser counts are the kept counts).
What it saves: the dropped returns' range + lateral bits (the trained EXP-0161's estimate per point) and their step
symbols; what it costs: the kept returns' steps become longer gaps. ANA-0016 measured the first part only (posQ 64:
32.8% duplicates at 0.94 bit) and assumed the steps unchanged.

Variants (ideal adaptive code lengths, bits per input point; raster order):
  keep_all : LAT2 steps on all returns (the present coder)
  thin_L1  : drop a return whose voxel equals the last kept return's of the same laser
  thin_any : drop a return whose voxel is anywhere in the decoded set (all upper lasers + the laser so far; an upper
             bound - the wavefront decoder sees the upper rows only up to its window)
Thinned steps are coded with a 64-unit alphabet (+ escape), context = (LAT2's units since the last odd step, period)
or + the run length expected from the previous kept return's decoded range: a voxel of size q at range r spans about
(q / r) / 0.165 deg firings ("_r" variants).
Range + lateral of the kept returns are assumed unchanged (their context loses only the dropped returns' sub-voxel
detail, which the decoder never had; a model trained on thinned lattices would be needed to confirm).

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/thinning_firstpass.py --stride 100 --frames 20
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
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

FIRE = math.radians(0.165)


class Adaptive:
    def __init__(self, n_sym: int):
        self.n_sym, self.t = n_sym, {}

    def bits(self, ctx, s: int) -> float:
        c = self.t.get(ctx)
        if c is None:
            c = self.t[ctx] = np.ones(self.n_sym, dtype=np.int64)
        b = -math.log2(c[s] / c.sum())
        c[s] += 24
        if c.sum() > 60000:
            np.maximum(c // 2, 1, out=c)
        return b


def steps_bits(us: list[np.ndarray], ranges: list[np.ndarray] | None, posq: float, A: int) -> float:
    """Ideal bits of the step classes: alphabet A units (A - 1 = escape, then 4 + 4 * hex digits)."""
    m = Adaptive(A)
    tot = 0.0
    for k, u in enumerate(us):
        if len(u) < 2:
            continue
        since, period, pos, last_odd = 0, 0, 0, None
        for j in range(1, len(u)):
            n = int(u[j] - u[j - 1])
            s = min(n, A) - 1
            ctx = (min(since, 15), period)
            if ranges is not None:
                exp_run = (posq / 1000.0 / max(float(ranges[k][j - 1]), 0.5)) / FIRE        # firings per voxel
                ctx = ctx + (int(np.clip(np.floor(np.log2(exp_run + 1e-9) * 2), -4, 10)),)
            tot += m.bits(ctx, s)
            if s == A - 1:
                v = n - A
                tot += 4.0 + 4.0 * max(1, math.ceil(math.log2(v + 1) / 4))
            pos += n
            if n % 2 == 1:
                if last_odd is not None:
                    period = min(pos - last_odd, 15)
                last_odd, since = pos, 0
            else:
                since += n
    return tot


def job(f, posqs, model, kw):
    b = collate([LatticeFrames([f])[0]])
    p = b["p"].numpy()
    laser = b["laser"].numpy()
    u = b["u"].numpy().astype(np.int64)
    rng = np.linalg.norm(p, axis=1)
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    N = len(p)
    rows = []
    for q in posqs:
        with torch.no_grad():
            model(build_context(b, q, **kw))
        rl = (model.last_parts[0] + model.last_parts[1]).double().numpy()        # range + lateral bits per point
        vox = np.round((p * 1000.0 + OFF_MM) / q).astype(np.int64)
        row = dict(file=f, posq=q, n=N, rl_all=rl.sum() / N)
        row["steps_keep_all16"] = steps_bits([u[ix] for ix in idx], None, q, 16) / N
        for mode in ("L1", "any"):
            keep = np.ones(N, dtype=bool)
            seen: set = set()
            for ix in idx:
                last = None
                for i in ix:
                    key = tuple(vox[i])
                    dup = (key == last) if mode == "L1" else (key in seen)
                    if dup:
                        keep[i] = False
                    else:
                        last = key
                    seen.add(key)
            us = [u[ix][keep[ix]] for ix in idx]
            rs = [rng[ix][keep[ix]] for ix in idx]
            row[f"drop_{mode}"] = float((~keep).mean())
            row[f"saved_rl_{mode}"] = float(rl[~keep].sum() / N)
            row[f"steps_thin_{mode}"] = steps_bits(us, None, q, 64) / N
            row[f"steps_thin_{mode}_r"] = steps_bits(us, rs, q, 64) / N
        row["steps_keep_all64_r"] = steps_bits([u[ix] for ix in idx], [rng[ix] for ix in idx], q, 64) / N
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0161")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-thinning/firstpass.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    files = [str(x) for x in sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
             [:: args.stride][: args.frames]]
    rows = []
    for f in files:
        rows += job(f, args.posq, model, kw)
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=1))
    for q in args.posq:
        rr = [r for r in rows if r["posq"] == q]
        mean = lambda k: float(np.mean([r[k] for r in rr]))   # noqa: E731
        base = mean("rl_all") + mean("steps_keep_all16")
        print(f"posQ {q:g} ({len(rr)} frames): range+lateral {mean('rl_all'):.4f}, steps (LAT2) {mean('steps_keep_all16'):.4f}, "
              f"steps (64 + range ctx, all kept) {mean('steps_keep_all64_r'):.4f}")
        for mode in ("L1", "any"):
            for suf in ("", "_r"):
                net = -mean(f"saved_rl_{mode}") + mean(f"steps_thin_{mode}{suf}") - mean("steps_keep_all16")
                print(f"   thin_{mode}{suf}: dropped {mean(f'drop_{mode}'):.3f}, saved range+lateral {mean(f'saved_rl_{mode}'):.4f}, "
                      f"steps {mean(f'steps_thin_{mode}{suf}'):.4f}, net {net:+.4f} bpp ({100 * net / base:+.2f}% of range+lateral+steps)")


if __name__ == "__main__":
    main()
