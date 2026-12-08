"""Learning-free control on the lattice coder's own representation (the "Spindle type" baseline of the plan,
2026-12-08): the same symbols as EXP-0161 - the voxel along the predicted ray (voxseg, Kalman azimuth) and the lateral
correction - coded with rule-based predictors and adaptive statistics, no training. Isolates what learning adds
(0161 vs rule-MED) and what the graph adds without learning (rule-MED vs rule-chain).

Range (log depth along the ray; the true symbol = the ray's segment in the true voxel, [lo, hi)):
  chain : prediction = the previous firing of the same laser (L1), no other laser (graph-free; a predictive-tree chain)
  med   : LOCO-I median of L1, U, L1 + U - UL (the decoded row above; build_context's base prediction)
  Both: Laplacian centred at prediction + per-context bias, scale = per-context mean |residual| (LOCO-I style counts,
  halved at 64), context = quantised |L1 - L2| and |prediction - L1| (8 x 8). "+mix": 3% of a wide component (scale
  0.5) for depth edges.
Lateral (per axis, 15 classes -7..7; points with |correction| > 7 add 16 bits, as the model's estimate): adaptive
  counts per context (axis, the previous firing's correction on that axis, where the ray's segment sits in the voxel,
  |direction| on that axis, the classes of the axes decoded before).
The model's estimate (EXP-0161 by default) is computed on the same frames and contexts for comparison. Step classes and
header are the same for all (LAT2), not included here. Ideal code lengths (bits per input point), raster order.

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/lattice/rule_coder.py --stride 100 --frames 20 --posq 4 16 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

TH = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3])
FLOOR = 2.0 ** -30


def lap_cdf(x: float, mu: float, b: float) -> float:
    z = (x - mu) / b
    return 0.5 * math.exp(z) if z < 0 else 1.0 - 0.5 * math.exp(-z)


def range_bits(ctx: dict, mode: str, mix: bool) -> np.ndarray:
    lo, hi = ctx["lo"].numpy(), ctx["hi"].numpy()
    ok, ls = ctx["ok"].numpy(), ctx["ls_nb"].numpy()
    med = ctx["lrhat"].numpy()
    N = len(lo)
    L1 = np.where(ok[:, 0], ls[:, 0], np.log(10.0))
    pred = L1 if mode == "chain" else med
    g1 = np.where(ok[:, 0] & ok[:, 1], np.abs(ls[:, 0] - ls[:, 1]), 1.0)
    g2 = np.where(ok[:, 0], np.abs(pred - ls[:, 0]), 1.0) if mode == "med" else np.zeros(N)
    cx = np.digitize(g1, TH) * 8 + np.digitize(g2, TH)
    A = np.full(64, 0.02)
    B = np.zeros(64)
    C = np.ones(64)
    out = np.zeros(N)
    for i in range(N):
        c = cx[i]
        n = C[c]
        bias = max(-0.05, min(0.05, B[c] / n))
        mu = pred[i] + bias
        b = max(A[c] / n, 2e-5)
        p = lap_cdf(hi[i], mu, b) - lap_cdf(lo[i], mu, b)
        if mix:
            p = 0.97 * p + 0.03 * (lap_cdf(hi[i], mu, 0.5) - lap_cdf(lo[i], mu, 0.5))
        out[i] = -math.log2(max(p, FLOOR))
        r = 0.5 * (lo[i] + hi[i]) - pred[i]            # the decoded segment's midpoint: known to the decoder
        A[c] += abs(r - bias)
        B[c] += r
        C[c] += 1
        if C[c] >= 64:
            A[c] *= 0.5
            B[c] *= 0.5
            C[c] *= 0.5
    return out


def lateral_bits(ctx: dict) -> np.ndarray:
    cls = ctx["lat_cls"].numpy()
    esc = ctx["lat_esc"].numpy()
    f = ctx["lat_f"].numpy().astype(np.float64)
    N = len(cls)
    frac_b = np.digitize(f[:, 0:3], [-0.33, 0.33])
    dir_b = (f[:, 3:6] > 0.7).astype(np.int64)
    dprev = np.where(f[:, 10:11] > 0.5, np.round(f[:, 7:10]).astype(np.int64) + 1, 3)
    tab: dict = {}
    out = np.where(esc, 16.0, 0.0)
    for i in range(N):
        prior = ()
        for a in range(3):
            key = (a, int(dprev[i, a]), int(frac_b[i, a]), int(dir_b[i, a])) + prior
            cnt = tab.get(key)
            if cnt is None:
                cnt = tab[key] = np.ones(15)
            s = int(cls[i, a])
            out[i] += -math.log2(cnt[s] / cnt.sum())
            cnt[s] += 24
            if cnt.sum() > 60000:
                np.maximum(np.floor(cnt / 2), 1, out=cnt)
            prior = prior + ((0 if s < 7 else 1 if s == 7 else 2),)
    return out


def job(arg):
    f, posqs, run = arg
    torch.set_num_threads(1)
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    b = collate([LatticeFrames([f])[0]])
    rows = []
    for q in posqs:
        with torch.no_grad():
            ctx = build_context(b, q, **kw)
            model(ctx)
        est_r, est_l = (x.double().numpy() for x in model.last_parts)
        n = ctx["n"]
        row = dict(file=f, posq=q, n=n, model_range=est_r.sum() / n, model_lateral=est_l.sum() / n)
        lat = lateral_bits(ctx)
        row["rule_lateral"] = lat.sum() / n
        for mode in ("chain", "med"):
            for mix in (False, True):
                rb = range_bits(ctx, mode, mix)
                row[f"rule_{mode}{'_mix' if mix else ''}_range"] = rb.sum() / n
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0161")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="outputs/runs/ANA-rule-lattice/rule_08.json")
    args = ap.parse_args()
    files = [str(p) for p in sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))
             [:: args.stride][: args.frames]]
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.imap(job, [(f, args.posq, args.run) for f in files]) for r in rs]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    keys = [k for k in rows[0] if k not in ("file", "posq", "n")]
    for q in args.posq:
        rr = [r for r in rows if r["posq"] == q]
        print(f"posQ {q:g} ({len(rr)} frames): " + ", ".join(f"{k} {np.mean([r[k] for r in rr]):.4f}" for k in keys),
              flush=True)


if __name__ == "__main__":
    main()
