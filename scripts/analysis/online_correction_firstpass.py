"""First pass of HB-129 (2026-12-09): online correction of the learned lattice model's probabilities inside a frame
(PAQ's secondary estimation / CALIC's bias cancellation, on the acquisition graph): the decoder knows how wrong the
model was on the decoded graph neighbours (their code length), and can adapt a correction per context while decoding.
No side information, no training. Range part only (EXP-0161, voxel along the ray), ideal code lengths, raster order.

Variants (bits per input point of the range symbol):
  model : the learned mixture as is (equals the model's estimate)
  temp1 : one scale temperature per frame (s' = s * exp(t)), t adapted online by gradient steps on -log p
  tempS : a temperature per neighbour-surprise context (the mean code length of the decoded L1 and U neighbours,
          5 classes): where the neighbours were surprising, widen; where they were easy, sharpen (graph)
  wideS : a wide component (scale x 20) mixed in with a weight per surprise context, adapted online (counts)
  bothS : tempS + wideS
  seg5  : HB-118 (a hyperprior as side information, learned image coding): per segment of 64 returns of a laser, the
          encoder picks the best of 5 scale temperatures (-0.3..0.3) and sends the choice (log2 5 bits per segment,
          counted); an upper bound of per-region side information on top of the trained model
  nlms  : HB-130 (adaptive filters of lossless audio coding): an NLMS predictor per laser of the log depth from the
          decoded graph neighbours projected on the target ray (L1..L4, the 4 nearest slots of the row above, the
          LOCO-I median; missing slots -> the median), learned online while decoding; added as one more logistic
          component (scale = its running mean |error|) with a weight per surprise context adapted by counts

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/online_correction_firstpass.py --stride 100 --frames 20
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
from pcc.lattice.codec import mixture  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

FLOOR = 2.0 ** -30
VARIANTS = ["model", "temp1", "tempS", "wideS", "bothS", "nlms"]
S_TH = np.array([1.0, 2.0, 4.0, 8.0])


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def mix_p(lw, mu, sc, lo, hi, t=0.0):
    s = sc * math.exp(t)
    zh, zl = (hi - mu) / s, (lo - mu) / s
    sh, sl = sig(zh), sig(zl)
    w = np.exp(lw)
    p = float((w * (sh - sl)).sum())
    dp = float((w * (-zh * sh * (1 - sh) + zl * sl * (1 - sl))).sum())       # dp / dt
    return p, dp


def nlms_preds(ls, ok, med, laser, lo, hi, mu_step: float = 0.05):
    """Online NLMS predictions (log depth) and running scales, raster order; the decoder can do the same."""
    N = len(lo)
    cols = [0, 1, 2, 3, 12, 13, 14, 15]          # L1..L4 and the row above at offsets -2..1 (EXP-0142 layout)
    X = np.where(ok[:, cols], ls[:, cols], med[:, None]) - med[:, None]     # relative to the median
    X = np.concatenate([X, np.ones((N, 1))], 1)
    W = {}
    A = {}
    pred = np.zeros(N)
    scale = np.zeros(N)
    for i in range(N):
        k = int(laser[i])
        w = W.get(k)
        if w is None:
            w = W[k] = np.zeros(X.shape[1])
            A[k] = 0.05
        x = X[i]
        y_hat = float(w @ x)
        pred[i] = med[i] + y_hat
        scale[i] = max(A[k], 1e-4)
        y = 0.5 * (lo[i] + hi[i]) - med[i]                    # the decoded segment's midpoint
        e = y - y_hat
        w += mu_step * e * x / (1e-3 + float(x @ x))
        A[k] = 0.98 * A[k] + 0.02 * min(abs(e), 1.0)
    return pred, scale


def run_variant(lw, mu, sc, lo, hi, ctx_id, variant: str, eta: float = 0.02, nl=None):
    N = len(lo)
    t = np.zeros(6)
    wa = np.full(6, 0.01)                                           # weight of the extra component per context
    out = np.zeros(N)
    for i in range(N):
        c = ctx_id[i] if variant in ("tempS", "wideS", "bothS", "nlms") else 0
        tt = t[c] if variant in ("temp1", "tempS", "bothS") else 0.0
        p, dp = mix_p(lw[i], mu[i], sc[i], lo[i], hi[i], tt)
        if variant in ("nlms", "wideS", "bothS"):
            if variant == "nlms":
                pn, sn = nl[0][i], nl[1][i] / 1.386                 # logistic scale from the mean |error|
                pw = float(sig((hi[i] - pn) / sn) - sig((lo[i] - pn) / sn))
            else:
                pw, _ = mix_p(lw[i], mu[i], sc[i], lo[i], hi[i], math.log(20.0))
            a = wa[c]
            q = (1 - a) * p + a * pw
            # online EM (2026-12-09 fix): the weight follows the mean posterior responsibility of the extra component
            # (forgetting 1/512); the first version counted which component was better and started at 1/2 (biased up)
            resp = a * pw / max(q, 1e-300)
            wa[c] = min(0.5, max(1e-4, a + (resp - a) / 512.0))
        else:
            q = p
        out[i] = -math.log2(max(q, FLOOR))
        if variant in ("temp1", "tempS", "bothS") and p > 1e-12:
            g = -dp / p
            t[c] = min(1.0, max(-1.0, t[c] - eta * g))
    return out


def seg5_bits(lw, mu, sc, lo, hi, laser, seg: int = 64, temps=(-0.3, -0.15, 0.0, 0.15, 0.3)) -> float:
    """Total bits with the encoder's best temperature per (laser, segment of `seg` returns) + the choice."""
    N = len(lo)
    zs = []
    w = np.exp(lw)
    for t in temps:
        s_ = sc * math.exp(t)
        p = (w * (sig((hi[:, None] - mu) / s_) - sig((lo[:, None] - mu) / s_))).sum(1)
        zs.append(-np.log2(np.maximum(p, FLOOR)))
    Z = np.stack(zs, 1)                                             # (N, T)
    # segment id: laser k, running index within the laser // seg
    order = np.argsort(laser, kind="stable")
    rank = np.empty(N, dtype=np.int64)
    rank[order] = np.arange(N)
    first = np.zeros(int(laser.max()) + 2, dtype=np.int64)
    np.add.at(first, laser + 1, 1)
    start = np.cumsum(first)[laser]
    seg_id = laser.astype(np.int64) * 100000 + (rank - start) // seg
    uniq, inv = np.unique(seg_id, return_inverse=True)
    S = np.zeros((len(uniq), Z.shape[1]))
    np.add.at(S, inv, Z)
    return float(S.min(1).sum() + len(uniq) * math.log2(len(temps)))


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
            (lw, mu, sc), _ = mixture(model, ctx, torch.arange(ctx["n"]))
        est_r = model.last_parts[0].double().numpy()
        lw, mu, sc = lw.numpy(), mu.numpy(), sc.numpy()
        lo, hi = ctx["lo"].numpy(), ctx["hi"].numpy()
        nb, ok = ctx["nb"].numpy(), ctx["ok"].numpy()
        # surprise of the decoded neighbours: L1 (slot 0) and the nearest slot of the row above
        bits_nb0 = np.where(ok[:, 0], est_r[nb[:, 0]], np.nan)
        up = np.where(ok[:, 14], 14, 13)                       # the row above at offset 0, else -1 (EXP-0142 layout)
        has_up = ok[np.arange(len(lo)), up]
        bits_up = np.where(has_up, est_r[nb[np.arange(len(lo)), up]], np.nan)
        sur = np.nanmean(np.stack([bits_nb0, bits_up], 1), 1)
        ctx_id = np.where(np.isnan(sur), 5, np.digitize(np.nan_to_num(sur), S_TH))
        n = ctx["n"]
        row = dict(file=f, posq=q, n=n, model_est=est_r.sum() / n)
        nl = nlms_preds(ctx["ls_nb"].numpy(), ok, ctx["lrhat"].numpy(), ctx["laser"].numpy(), lo, hi)
        row["nlms_alone"] = float(np.mean(np.abs(nl[0] - 0.5 * (lo + hi))))
        row["med_alone"] = float(np.mean(np.abs(ctx["lrhat"].numpy() - 0.5 * (lo + hi))))
        for v in VARIANTS:
            if v == "seg5":
                row[v] = seg5_bits(lw, mu, sc, lo, hi, ctx["laser"].numpy()) / n
                continue
            row[v] = run_variant(lw, mu, sc, lo, hi, ctx_id, v, nl=nl).sum() / n
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0161")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="outputs/runs/ANA-online-correction/firstpass_08.json")
    ap.add_argument("--variants", nargs="+", default=None)
    args = ap.parse_args()
    if args.variants:
        VARIANTS[:] = args.variants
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
        base = np.mean([r["model"] for r in rr])
        print(f"posQ {q:g} ({len(rr)} frames): " + ", ".join(
            f"{k} {np.mean([r[k] for r in rr]):.4f} ({100 * (np.mean([r[k] for r in rr]) / base - 1):+.2f}%)" for k in keys),
            flush=True)


if __name__ == "__main__":
    main()
