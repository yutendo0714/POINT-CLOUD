"""First pass of HB-131 (2026-12-09): track depth-edge contours across lasers. At a depth edge the open question is
which surface the firing hits; the lasers above (decoded first) show where the edge is in their rows, and the edge's
position moves smoothly from row to row (object silhouettes). Information check, no training: on the points whose
surface differs from the previous firing's (L1), how often does each rule pick the right surface (log depth within
0.03 of the truth), and what does the trained EXP-0161 pay there?

Rules (all from decoded neighbours, the EXP-0142 slot layout: prev 8, rows 1 / 2 / 3 above with 12 / 8 / 4 slots):
  near : the nearest slot of the row above (smallest |azimuth offset|)
  edge1: the row above's largest depth jump near the target (|jump| > 0.1 in log depth): the side of the target
  cont : the edge positions in rows 1 and 2 (and 3) extrapolated to this row (a contour line), then the side
Reported per rule: hit rate on the edge points, and the model's mean bits where cont is right but near is wrong.

  nice -n 19 env OMP_NUM_THREADS=1 python scripts/analysis/edge_contour_firstpass.py --frames 10 --posq 4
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
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

ROWS = {1: list(range(8, 20)), 2: list(range(20, 28)), 3: list(range(28, 32))}


def row_edge(ls, ok, dphi, cols, near_lim=0.01):
    """Per point: (edge azimuth offset, left log depth, right log depth, found) of the largest jump in one row."""
    L = ls[:, cols]
    V = ok[:, cols]
    P = dphi[:, cols]
    jump = np.abs(L[:, 1:] - L[:, :-1])
    pair_ok = V[:, 1:] & V[:, :-1]
    mid = 0.5 * (P[:, 1:] + P[:, :-1])
    jump = np.where(pair_ok & (np.abs(mid) < near_lim) & (jump > 0.1), jump, -1.0)
    i = jump.argmax(1)
    r = np.arange(len(ls))
    found = jump[r, i] > 0
    return mid[r, i], L[r, i], L[r, i + 1], found


def job(f, q, model, kw):
    b = collate([LatticeFrames([f])[0]])
    with torch.no_grad():
        ctx = build_context(b, q, **kw)
        model(ctx)
    bits = model.last_parts[0].double().numpy()
    ls = ctx["ls_nb"].numpy()
    ok = ctx["ok"].numpy()
    dphi = ctx["f_slot"][:, :, 1].double().numpy() * 3e-3
    true = 0.5 * (ctx["lo"].numpy() + ctx["hi"].numpy())
    N = len(true)
    r = np.arange(N)
    edge_pts = ok[:, 0] & (np.abs(true - ls[:, 0]) > 0.1)
    # near: the row above's slot with the smallest |dphi|
    c1 = np.array(ROWS[1])
    d1 = np.where(ok[:, c1], np.abs(dphi[:, c1]), np.inf)
    j = d1.argmin(1)
    near_ok = np.isfinite(d1[r, j])
    near = ls[:, c1][r, j]
    e = {o: row_edge(ls, ok, dphi, cols) for o, cols in ROWS.items()}
    e1, l1, r1, f1 = e[1]
    side1 = np.where(e1 > 0, l1, r1)                      # target at dphi 0: left of an edge at e1 > 0
    # contour: extrapolate rows 1 and 2 (3 if found) to row 0
    e2, _, _, f2 = e[2]
    e3, _, _, f3 = e[3]
    ext = np.where(f2, 2 * e1 - e2, e1)
    ext = np.where(f2 & f3, e1 + (e1 - e3) / 2.0 * 1.0, ext)           # slope from rows 1 and 3
    sidec = np.where(ext > 0, l1, r1)
    hit = lambda pred, valid: valid & (np.abs(pred - true) < 0.03)   # noqa: E731
    m = edge_pts
    out = dict(file=f, posq=q, n=N, n_edge=int(m.sum()), edge_bits=float(bits[m].sum() / N), all_bits=float(bits.sum() / N),
               f1=float(f1[m].mean()), f12=float((f1 & f2)[m].mean()))
    out["hit_near"] = float(hit(near, near_ok)[m].mean())
    out["hit_edge1"] = float(hit(side1, f1)[m].mean())
    out["hit_cont"] = float(hit(sidec, f1)[m].mean())
    out["hit_L1"] = float(hit(ls[:, 0], ok[:, 0])[m].mean())                   # 0 by construction
    gain = m & hit(sidec, f1) & ~hit(near, near_ok)
    lose = m & ~hit(sidec, f1) & hit(near, near_ok)
    out["n_cont_only"] = int(gain.sum())
    out["n_near_only"] = int(lose.sum())
    out["bits_cont_only"] = float(bits[gain].mean()) if gain.any() else None
    out["bits_near_only"] = float(bits[lose].mean()) if lose.any() else None
    out["bits_edge_mean"] = float(bits[m].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0161")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0])
    ap.add_argument("--out", default="outputs/runs/ANA-edge-contour/firstpass.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    files = [str(p) for p in sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
             [:: args.stride][: args.frames]]
    rows = [job(f, q, model, kw) for q in args.posq for f in files]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for q in args.posq:
        rr = [r for r in rows if r["posq"] == q]
        tot = lambda k: sum(r[k] for r in rr)   # noqa: E731
        print(f"posQ {q:g}: edge points {tot('n_edge') / tot('n'):.3f} of points, "
              f"{np.mean([r['edge_bits'] / r['all_bits'] for r in rr]):.3f} of range bits, "
              f"{np.mean([r['bits_edge_mean'] for r in rr]):.2f} bit / edge point")
        print(f"  row-1 edge found {np.mean([r['f1'] for r in rr]):.3f}, rows 1 and 2 {np.mean([r['f12'] for r in rr]):.3f}")
        print("  hit rate (surface within 0.03 log depth): " + ", ".join(
            f"{k[4:]} {np.mean([r[k] for r in rr]):.3f}" for k in ("hit_near", "hit_edge1", "hit_cont")))
        print(f"  cont right, near wrong: {tot('n_cont_only')} points, model {np.nanmean([r['bits_cont_only'] or np.nan for r in rr]):.2f} bit; "
              f"near right, cont wrong: {tot('n_near_only')} points, model {np.nanmean([r['bits_near_only'] or np.nan for r in rr]):.2f} bit")


if __name__ == "__main__":
    main()
