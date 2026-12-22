"""What in the laser's own history makes the graph beat the grid? (2026-12-23, ANA-0026 4.1 / EXP-0246-0247; analysis
only, no selection)

The stepwise split of 2026-12-23: 0246 (the strong grid: the laser's own history = the 8 pixels to the left, the rows
above = pixels, columns from the smoothed azimuths) -> 0266 (the same grid, the own history from the graph: the laser's
previous 8 returns) is -2.07% BD, and 0266 -> 0238 (the rows above from the graph too) +0.02%. So the graph's gain over
the grid is in the own history. The counts of valid slots (grid_vs_graph_slots.py) did not explain all of it: points
with as many valid history slots in both still lost. Here the slots' contents are compared: per point of dev frames
(08), the returns that the 8 history slots point at (the context's neighbour indices) in 0246 and in 0266, and the
estimated bits (range + lateral) of the two models:
  first   is the grid's first valid history slot the laser's previous return (the graph's first slot)?
  overlap how many of the graph's 8 previous returns are among the grid's valid history pixels (as a set)?
  order   are the grid's valid history pixels the graph's returns in the same order (no swap from column rounding)?
The bits difference 0246 - 0266 is summed by these classes.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/grid_history_content.py --n 10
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
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages  # noqa: E402

N_PREV = 8


def load(run):
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    return model, kw, fb


def history(ctx):
    """(N, 8) neighbour indices of the own-history slots, -1 where the slot is empty."""
    nb = ctx["nb"][:, :N_PREV].numpy().astype(np.int64)
    ok = ctx["ok"][:, :N_PREV].numpy() & (nb < len(nb))
    return np.where(ok, nb, -1)


def classes(hg: np.ndarray, hh: np.ndarray):
    """hg: the grid's history (N, 8), hh: the graph's (N, 8); -1 = empty."""
    N = len(hg)
    vg = hg >= 0
    vh = hh >= 0
    first_g = np.where(vg.any(1), hg[np.arange(N), vg.argmax(1)], -1)      # the grid's first valid pixel
    first_h = np.where(vh[:, 0], hh[:, 0], -1)
    first_same = (first_g == first_h) & (first_h >= 0)
    # overlap: the graph's valid previous returns found among the grid's valid pixels
    eq = (hh[:, :, None] == hg[:, None, :]) & vh[:, :, None] & vg[:, None, :]       # (N, 8, 8)
    found = eq.any(2)                                                         # graph slot j found in the grid
    overlap = found.sum(1)
    n_h = vh.sum(1)
    # order: the grid's valid pixels, compacted, equal the graph's first len() returns
    same_order = np.zeros(N, dtype=bool)
    for i in range(N):
        g = hg[i][hg[i] >= 0]
        h = hh[i][hh[i] >= 0]
        same_order[i] = len(g) > 0 and np.array_equal(g, h[: len(g)])
    dup = np.zeros(N, dtype=bool)                  # a return twice in the grid's history (cannot happen: one per pixel)
    return dict(first_same=first_same, overlap=overlap, n_graph=n_h, n_grid=vg.sum(1), same_order=same_order,
                first_empty_grid=~vg[:, 0], has_prev=first_h >= 0, dup=dup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="EXP-0246")
    ap.add_argument("--hist", default="EXP-0266", help="the grid with the graph's own history")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0026/grid_history_content.json")
    a = ap.parse_args()
    models = {"grid": load(a.grid), "hist": load(a.hist)}
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    acc = {f"{q:g}": {k: [] for k in ("d", "base", "first_same", "overlap", "n_graph", "n_grid", "same_order",
                                     "first_empty_grid", "has_prev")} for q in a.posq}
    with torch.no_grad():
        for i, f in enumerate(files):
            for q in a.posq:
                res = {}
                for name, (model, kw, fb) in models.items():
                    b = collate([frames_for([f], kw)[0]])
                    ctx = with_messages(with_feedback(build_context(b, q, **kw), fb, b, q, kw), model)
                    res[name] = (model(ctx).double().numpy(), history(ctx))
                assert len(res["grid"][0]) == len(res["hist"][0])
                c = classes(res["grid"][1], res["hist"][1])
                A = acc[f"{q:g}"]
                A["d"].append(res["grid"][0] - res["hist"][0])
                A["base"].append(res["hist"][0])
                for k in ("first_same", "overlap", "n_graph", "n_grid", "same_order", "first_empty_grid", "has_prev"):
                    A[k].append(c[k])
            print(f"[{i + 1}/{len(files)}] {Path(f).stem}", flush=True)
    summary = {}
    for q, A in acc.items():
        X = {k: np.concatenate(v) for k, v in A.items()}
        d, base = X["d"], X["base"]
        tot = d.sum()
        print(f"\nposQ {q}: 0246 - 0266 {d.mean():+.4f} bit/pt ({100 * tot / base.sum():+.2f}% of 0266's bits), "
              f"{len(d)} points")
        s = {"mean": float(d.mean()), "rel": float(tot / base.sum()), "n": int(len(d)), "bins": {}}
        hp = X["has_prev"]
        full = hp & (X["n_graph"] == N_PREV)
        bins = [
            ("no previous return (chain start)", ~hp),
            ("grid history = graph's, same order", hp & X["same_order"] & (X["n_grid"] == X["n_graph"])),
            ("first slot the same, rest differs", hp & X["first_same"] & ~(X["same_order"] & (X["n_grid"] == X["n_graph"]))),
            ("first slot differs, grid's first pixel empty", hp & ~X["first_same"] & X["first_empty_grid"]),
            ("first slot differs, grid's first pixel another return", hp & ~X["first_same"] & ~X["first_empty_grid"]),
        ]
        for lab, m in bins:
            if m.any():
                print(f"  {lab:55s} points {100 * m.mean():5.1f}%: {d[m].mean():+.4f} bit/pt, share {100 * d[m].sum() / tot:5.1f}%")
                s["bins"][lab] = dict(share_points=float(m.mean()), mean=float(d[m].mean()),
                                      share_diff=float(d[m].sum() / tot))
        ov = X["overlap"]
        print("  overlap of the graph's 8 previous returns with the grid's history pixels (points with 8 previous):")
        for lo, hi in ((8, 8), (6, 7), (3, 5), (0, 2)):
            m = full & (ov >= lo) & (ov <= hi)
            if m.any():
                print(f"    {lo}-{hi}: points {100 * m.mean():5.1f}%: {d[m].mean():+.4f} bit/pt, share {100 * d[m].sum() / tot:5.1f}%")
                s["bins"][f"overlap {lo}-{hi}"] = dict(share_points=float(m.mean()), mean=float(d[m].mean()),
                                                     share_diff=float(d[m].sum() / tot))
        summary[q] = s
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
