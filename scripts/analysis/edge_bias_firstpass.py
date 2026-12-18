"""HB-180 first pass (2026-12-19): per-frame weights of the acquisition graph's edge types, adapted on decoded points.

The range distribution is a mixture of free components and one anchored component per graph slot (same laser's
previous returns, rows above 1..3, the previous scan's slots, the physical hypotheses); the network sets the weights
from the context alone. How much each edge type is worth varies between frames (a pose error or moving objects for the
previous scan, the scene for the rows above). A per-frame bias per edge type on the component logits, learned from the
points already decoded (both sides can: backward adaptation), would correct it. Bound first: the best bias per frame
(fitted on the frame's own points by L-BFGS, an oracle); if it is small, the online form cannot be better. Then the
online form (SGD on each batch of 256 points in coding order, the next batch coded with the current bias).
Range bits only (the lateral part does not depend on the weights).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/edge_bias_firstpass.py --run EXP-0238
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import log_bin_prob  # noqa: E402
from train_lattice import frames_for, load_config, make_model  # noqa: E402


def mixture_terms(model, ctx):
    """(log prior weights with -inf for invalid (N, C), log bin probabilities (N, C), group of each component)."""
    x = torch.cat([ctx["f_slot"].flatten(1), ctx["f_glob"],
                   model.emb(ctx["laser"].clamp(0, model.emb.num_embeddings - 1))], 1)
    z = model.mlp(x)
    h = model.head(z).double()
    K = model.K
    logit, dmu, log_s = h[:, :K], h[:, K:2 * K], h[:, 2 * K:]
    mu = ctx["lrhat"][:, None] + dmu
    S = model.n_slots + model.n_hyp
    ha = model.anchor_raw(z, ctx)
    okA = ctx["ok"] if model.n_hyp == 0 else torch.cat([ctx["ok"], ctx["ok_hyp"]], 1)
    lsA = ctx["ls_nb"] if model.n_hyp == 0 else torch.cat([ctx["ls_nb"], ctx["ls_hyp"]], 1)
    a_logit = ha[:, :S].masked_fill(~okA, float("-inf"))
    a_mu = model.anchor_mu(ha, lsA, ctx["lrhat"])
    logit = torch.cat([logit, a_logit], 1)
    mu = torch.cat([mu, a_mu], 1)
    log_s = torch.cat([log_s, ha[:, 2 * S:]], 1).clamp(-14.0, 3.0)
    lp = log_bin_prob(ctx["lo"], ctx["hi"], mu, log_s)
    kind = ctx["int"]["kind"]
    groups = ["free"] * K + [{0: "same laser", 1: "row 1", 2: "row 2", 3: "row 3", 100: "next",
                              200: "previous scan"}.get(int(k), f"kind {k}") for k in kind] + ["hypotheses"] * model.n_hyp
    return logit, lp, groups


def nll_bits(logit, lp, G, beta):
    lw = F.log_softmax(logit + (G @ beta)[None, :], 1)
    return -(torch.logsumexp(lw + lp, 1).clamp_min(-30.0 * math.log(2))) / math.log(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--stride", type=int, default=800)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = None
    if cfg["model"].get("fb_base"):
        from train_lattice import load_fb_base, with_feedback
        fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu")
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    res = {}
    t0 = time.time()
    for q in a.posq:
        tot = {"model": 0.0, "oracle": 0.0, "online": 0.0}
        npts = 0
        betas = []
        for f in files:
            b = collate([frames_for([f], kw)[0]])
            with torch.no_grad():
                ctx = build_context(b, q, **kw, return_internal=True)
                if fb is not None:
                    ctx = with_feedback(ctx, fb, b, q, kw)
                logit, lp, groups = mixture_terms(model, ctx)
            names = sorted(set(groups))
            G = torch.zeros(len(groups), len(names), dtype=torch.float64)
            for c, g_ in enumerate(groups):
                G[c, names.index(g_)] = 1.0
            base = nll_bits(logit, lp, G, torch.zeros(len(names), dtype=torch.float64))
            # oracle: the best bias for this frame
            beta = torch.zeros(len(names), dtype=torch.float64, requires_grad=True)
            opt = torch.optim.LBFGS([beta], max_iter=50, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = nll_bits(logit, lp, G, beta).mean()
                loss.backward()
                return loss
            opt.step(closure)
            with torch.no_grad():
                orc = nll_bits(logit, lp, G, beta)
            betas.append(dict(zip(names, [round(float(v), 3) for v in beta.detach()])))
            # online: batches in coding order (laser by laser, firing order), each coded with the bias learned so far
            bo = torch.zeros(len(names), dtype=torch.float64, requires_grad=True)
            sgd = torch.optim.Adam([bo], lr=a.lr)
            onl = 0.0
            for s_ in range(0, len(base), a.batch):
                sl = slice(s_, s_ + a.batch)
                with torch.no_grad():
                    onl += float(nll_bits(logit[sl], lp[sl], G, bo).sum())
                sgd.zero_grad()
                nll_bits(logit[sl], lp[sl], G, bo).mean().backward()
                sgd.step()
            tot["model"] += float(base.sum())
            tot["oracle"] += float(orc.sum())
            tot["online"] += onl
            npts += len(base)
            print(f"posQ {q:g} {Path(f).stem} ({time.time() - t0:.0f} s): model {base.mean():.4f}, oracle "
                  f"{orc.mean():.4f} ({(orc.sum() / base.sum() - 1) * 100:+.2f}%), online {onl / len(base):.4f} "
                  f"({(onl / float(base.sum()) - 1) * 100:+.2f}%), beta {betas[-1]}", flush=True)
        r = {k: v / npts for k, v in tot.items()}
        r.update(oracle_pct=(tot["oracle"] / tot["model"] - 1) * 100, online_pct=(tot["online"] / tot["model"] - 1) * 100,
                 betas=betas)
        res[str(q)] = r
        print(f"== posQ {q:g}: range bits {r['model']:.4f}; per-frame oracle bias {r['oracle_pct']:+.2f}%, online "
              f"{r['online_pct']:+.2f}%", flush=True)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
