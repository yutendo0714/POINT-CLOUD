"""HB-189 (2026-12-19): the bottom-first first pass calibrated by the trained model.

order_dir_firstpass.py compares the directions by the best match among the chain and the rows (an oracle choice of the
neighbour): it puts the band loss of the tiled configurations at +7.7 / +10.5% (q 16 / 64 mm), where the trained models
lose +0.55..1.29% (0217 against 0214). The proxy overstates what the rows are worth. Here the proxy is mapped to the
trained model's range bits: on the even frames, the mean range bits of 0238 (top-first, as trained) per bin of the
top-first proxy and point kind (chain head / other); on the odd frames, the predicted mean bits under another set of
edges = the map applied to that set's proxy. Checked first on the band loss (top-first with bands of 8 against
untiled), which was measured; then the prediction for bottom-first (untiled, and bands of 8).

  python scripts/analysis/order_dir_calibrated.py --stride 200 --out outputs/runs/ANA-0024/order_dir_calibrated.json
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from order_dir_firstpass import best_rows  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 64.0])
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--seqs", default="08")
    ap.add_argument("--nbins", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = frames_for(files, kw)
    E = {k: [] for k in ("frame", "head", "chain", "up", "down", "upb", "downb", "laser")}
    bits = {f"{q:g}": [] for q in a.posq}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            p = b["p"].numpy()
            laser = b["laser"].numpy()
            u = b["u"].numpy().astype(np.float64)
            n = len(p)
            r = np.linalg.norm(p, axis=1)
            ar = np.arange(n)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            chain = np.full(n, np.inf)
            for j in range(1, 9):
                idc = np.clip(ar - j, 0, n - 1)
                ok = (ar - j >= 0) & (laser[idc] == laser)
                chain = np.where(ok, np.minimum(chain, np.abs(r[idc] - r)), chain)
            for k, v in (("frame", np.full(n, i)), ("head", ~prev_same), ("chain", chain), ("laser", laser),
                         ("up", best_rows(laser, u, r, +1)), ("down", best_rows(laser, u, r, -1)),
                         ("upb", best_rows(laser, u, r, +1, band=8)), ("downb", best_rows(laser, u, r, -1, band=8))):
                E[k].append(v)
            bd = {k_: v.to(a.device) for k_, v in b.items()}
            for q in a.posq:
                model(with_messages(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw), model))
                bits[f"{q:g}"].append(model.last_parts[0].cpu().numpy())
            print(i, n, flush=True)
    c = {k: np.concatenate(v) for k, v in E.items()}
    train = c["frame"] % 2 == 0
    te = ~train
    out = {}
    for qs, bl in bits.items():
        q = float(qs)
        rb = np.concatenate(bl)
        pr = lambda x: np.log2(1.0 + np.minimum(x, 50.0) * 1000.0 / q)            # noqa: E731
        sets = {"top-first, untiled (as trained)": np.minimum(c["chain"], c["up"]),
                "bottom-first, untiled": np.minimum(c["chain"], c["down"]),
                "top-first, bands of 8": np.minimum(c["chain"], c["upb"]),
                "bottom-first, bands of 8": np.minimum(c["chain"], c["downb"]),
                "chain only": c["chain"]}
        P = {k: pr(v) for k, v in sets.items()}
        p0 = P["top-first, untiled (as trained)"]
        edges = np.unique(np.quantile(p0[train], np.linspace(0, 1, a.nbins + 1)))
        edges[-1] = np.inf
        fmap = {}
        for h in (False, True):
            m = train & (c["head"] == h)
            idx = np.clip(np.searchsorted(edges, p0[m], side="right") - 1, 0, len(edges) - 2)
            s_ = np.bincount(idx, rb[m], len(edges) - 1)
            n_ = np.bincount(idx, None, len(edges) - 1)
            f = np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan)
            f = np.maximum.accumulate(np.nan_to_num(f, nan=0.0))                    # monotone in the proxy
            fmap[h] = f

        def pred(px):
            o = np.zeros(len(px))
            for h in (False, True):
                m = c["head"] == h
                idx = np.clip(np.searchsorted(edges, px[m], side="right") - 1, 0, len(edges) - 2)
                o[m] = fmap[h][idx]
            return o

        base = pred(p0)[te].mean()
        res = dict(model_bits=float(rb[te].mean()), mapped_top_untiled=float(base))
        print(f"\nposQ {qs}: 0238 range bits on the odd frames {rb[te].mean():.4f}; the map of the top-first proxy gives "
              f"{base:.4f}")
        for k, px in P.items():
            v = pred(px)[te].mean()
            res[k] = dict(mapped=float(v), vs_top_untiled=float(v / base - 1), proxy=float(px[te].mean()),
                          proxy_vs_top=float(px[te].mean() / p0[te].mean() - 1))
            print(f"  {k:34s} mapped {v:.4f} ({v / base - 1:+.2%})   raw proxy {px[te].mean():.4f} "
                  f"({px[te].mean() / p0[te].mean() - 1:+.2%})")
        bt, bb = res["top-first, bands of 8"]["mapped"], res["bottom-first, bands of 8"]["mapped"]
        print(f"  bands of 8: bottom-first vs top-first {bb / bt - 1:+.2%} (mapped)")
        res["bands_bottom_vs_top"] = float(bb / bt - 1)
        out[qs] = res
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
