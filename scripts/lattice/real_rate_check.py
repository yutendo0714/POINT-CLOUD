"""Arithmetic-code the lattice coder's range symbols (encoder side) and compare the real bytes with the estimate.

Per point, two symbols without escapes: the coarse bin (symbol // 64, 1,024 coarse bins cover the whole range) and
the fine offset (symbol % 64), each with its CDF from the model's mixture of logistics (float64), coded with torchac
(16-bit). (A first version with a window of +-256 bins around the mixture's mode and Exp-Golomb escapes cost
+10.6% / +7.2% / +4.2% over the estimate: 7% of the points at posQ 4 fell outside the window.) Decodability of the inputs is covered by tests/test_lattice_causality.py; the step
classes and lateral corrections are costed with exact adaptive code lengths in ray_model.py.

  python scripts/lattice/real_rate_check.py EXP-0138 --frames 3 --posq 4 16 64
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402


def mixture_params(model, ctx):
    """(logit, mu, log_s) of the mixture in float64, exactly as LatticeRangeModel.forward."""
    x = torch.cat([ctx["f_slot"].flatten(1), ctx["f_glob"], model.emb(ctx["laser"].clamp(0, model.emb.num_embeddings - 1))], 1)
    z = model.mlp(x)
    h = model.head(z).double()
    K = model.K
    logit, dmu, log_s = h[:, :K], h[:, K:2 * K], h[:, 2 * K:]
    mu = ctx["lrhat"][:, None] + dmu
    if model.anchors:
        S = model.n_slots
        ha = model.anchor_head(z).double()
        logit = torch.cat([logit, ha[:, :S].masked_fill(~ctx["ok"], float("-inf"))], 1)
        mu = torch.cat([mu, ctx["ls_nb"] + 0.01 * torch.tanh(ha[:, S:2 * S])], 1)
        log_s = torch.cat([log_s, ha[:, 2 * S:]], 1)
    return F.log_softmax(logit, 1), mu, log_s.clamp(-14.0, 3.0)


def main():
    import torchac

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--W", type=int, default=256)
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::400][: args.frames]
    ds = LatticeFrames([str(f) for f in files])
    W = args.W
    for posq in args.posq:
        est_all, real_all, n_all, esc_all = 0.0, 0.0, 0, 0
        for i in range(len(files)):
            b = collate([ds[i]])
            with torch.no_grad():
                ctx = build_context(b, posq, **kw)
                est = model(ctx)                                        # estimated bits per point
                lw, mu, ls = mixture_params(model, ctx)
            dr = torch.exp(ctx["hi"]) - torch.exp(ctx["lo"])           # bin width (= dr except the first bin)
            e = torch.round(torch.exp(0.5 * (ctx["lo"] + ctx["hi"])) / dr)     # symbol (bin index along the ray)
            # two-level coding without escapes: coarse = e // G over the whole range, then fine = e % G
            G, NC = 64, 1024                                           # 64 x 1024 bins cover > 100 m at every posQ
            e = e.clamp(0, G * NC - 1)
            coarse, fine = (e // G).long(), (e % G).long()
            mix_w, sc = torch.exp(lw), torch.exp(ls)

            def cdf_at(bounds, sl):                                    # mixture CDF at bin boundaries (in units of dr)
                lb = torch.log((bounds * dr[sl, None]).clamp_min(1e-6))
                return (mix_w[sl, None, :] * torch.sigmoid((lb[..., None] - mu[sl, None, :]) / sc[sl, None, :])).sum(-1)

            def to_cdf(p_):
                p_ = p_.clamp_min(1e-12)
                p_ = p_ / p_.sum(1, keepdim=True)
                return torch.cat([torch.zeros(len(p_), 1, dtype=torch.float64), p_.cumsum(1)], 1).clamp(0, 1).float()

            bits_real = 0.0
            for a0 in range(0, len(e), 4096):
                sl = slice(a0, a0 + 4096)
                cb = (torch.arange(NC + 1, dtype=torch.float64) * G - 0.5)[None].expand(len(e[sl]), -1)
                cc = cdf_at(cb, sl)
                cc[:, 0] = 0.0
                cc[:, -1] = 1.0                                        # the last coarse bin takes the tail
                pc = cc[:, 1:] - cc[:, :-1]
                d1 = torchac.encode_float_cdf(to_cdf(pc), coarse[sl].to(torch.int16), check_input_bounds=True)
                fb = (coarse[sl, None].double() * G + torch.arange(G + 1, dtype=torch.float64)[None] - 0.5)
                cf = cdf_at(fb, sl)
                pf = cf[:, 1:] - cf[:, :-1]
                d2 = torchac.encode_float_cdf(to_cdf(pf), fine[sl].to(torch.int16), check_input_bounds=True)
                bits_real += (len(d1) + len(d2)) * 8
            esc_bits, n_esc = 0.0, 0
            est_all += float(est.sum())
            real_all += bits_real
            n_all += len(e)
        print(f"posQ {posq:g}: estimated {est_all / n_all:.4f} bits/pt, arithmetic-coded {real_all / n_all:.4f} "
              f"({(real_all / est_all - 1) * 100:+.2f}%)", flush=True)


if __name__ == "__main__":
    main()
