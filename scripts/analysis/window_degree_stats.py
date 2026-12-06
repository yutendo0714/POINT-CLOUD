"""How much does a trained window-GFA model actually vary the number of keys per node ("how many")?

Runs a trained model on validation frames and records, for every window-GFA module call (site x order x level),
the per-query quota k_i (last_stats["quota"]) over the valid queries: mean, spread, percentiles, the share at the
floor (k_min) and at the cap (all keys of the window), and how much of the variance is between windows (budgets
are per window, so only the within-window part can be reallocated).

  python scripts/analysis/window_degree_stats.py --run EXP-0118 --frames 5
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train import load_config  # noqa: E402
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.engine.train import dataset_files  # noqa: E402
from pcc.models.context import GFAWindow  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0118")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--posq", type=float, default=4)
    ap.add_argument("--out", default=None, help="JSON output (default outputs/runs/<run>/degree_stats.json)")
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/experiments").glob(f"{args.run}_*.yaml"))))
    model = build_model(cfg["model"]).cuda()
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "model_final.pt", map_location="cuda"))
    model.eval()
    mods = {id(m): f"m{i}:{m.order}" for i, m in enumerate(mm for mm in model.modules() if isinstance(mm, GFAWindow))}
    rec = defaultdict(lambda: dict(k=[], win=[]))

    def hook(mod, inp, out):
        st = mod.last_stats
        kq = st.get("quota")
        if kq is None:
            return
        # the windows tile the ordered sequence; only the first N queries are real nodes (the last window is padded)
        n, (wn, p) = st["nodes"], kq.shape
        valid = torch.zeros(wn * p, dtype=torch.bool, device=kq.device)
        valid[:n] = True
        valid = valid.view(wn, p)
        r = rec[(mods[id(mod)], int(st["bitdepth"]))]
        r["k"].append(kq[valid].cpu().numpy())
        r["win"].append(torch.arange(wn, device=kq.device)[:, None].expand(wn, p)[valid].cpu().numpy())

    for m in model.modules():
        if isinstance(m, GFAWindow):
            m.register_forward_hook(hook)
    _, val = dataset_files(cfg["data"], ROOT / cfg["data"]["root"])
    for f in val[: args.frames]:
        bxyz = frame_bxyz(f, args.posq, prequantized=False, device="cuda")
        with torch.no_grad():
            model(bxyz, posq=args.posq)
    res = {}
    for (name, b), r in sorted(rec.items(), key=lambda t: (t[0][1], t[0][0])):
        k = np.concatenate(r["k"]).astype(np.float64)
        # within-window share of the variance (per frame windows are distinct; offsets keep them apart)
        wins, off = [], 0
        for w in r["win"]:
            wins.append(w + off)
            off += int(w.max()) + 1
        wid = np.concatenate(wins)
        wmean = np.bincount(wid, weights=k) / np.maximum(np.bincount(wid), 1)
        within = float(((k - wmean[wid]) ** 2).mean() / max(k.var(), 1e-12))
        res[f"b{b}:{name}"] = dict(nodes=int(k.size), mean=float(k.mean()), std=float(k.std()),
                                   cv=float(k.std() / max(k.mean(), 1e-12)),
                                   p05=float(np.percentile(k, 5)), p25=float(np.percentile(k, 25)),
                                   p50=float(np.percentile(k, 50)), p75=float(np.percentile(k, 75)),
                                   p95=float(np.percentile(k, 95)), at_floor=float((k <= 1).mean()),
                                   ge_2x_mean=float((k >= 2 * k.mean()).mean()), within_window_var_share=within)
    out = Path(args.out) if args.out else ROOT / "outputs/runs" / args.run / "degree_stats.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"| level:module | nodes | mean k | std | CV | p05 / p25 / p50 / p75 / p95 | k<=1 | k>=2x mean | within-window var |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, s in res.items():
        print(f"| {key} | {s['nodes']} | {s['mean']:.1f} | {s['std']:.1f} | {s['cv']:.2f} | "
              f"{s['p05']:.0f} / {s['p25']:.0f} / {s['p50']:.0f} / {s['p75']:.0f} / {s['p95']:.0f} | "
              f"{100 * s['at_floor']:.1f}% | {100 * s['ge_2x_mean']:.1f}% | {100 * s['within_window_var_share']:.0f}% |")


if __name__ == "__main__":
    main()
