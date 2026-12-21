"""Where does the acquisition graph beat the fixed range-image grid? (2026-12-21, the review of 12-21 section 3.2,
ANA-0026; analysis only)

0246 (the strong fixed-grid control: the same 32 slots from a 64 x 2048 range image, the columns from the smoothed
azimuths) loses +1.6-2.6% to 0238 (the graph windows: the returns ranked by their decoded azimuths), on every dev frame.
The review asks what the graph solves: the grid's empty pixels (missed returns), its pixel collisions, the laser's own
history and the cross-laser correspondence change at once. Here, per point of dev frames (08) and posQ, the two models'
estimated bits (range + lateral) are compared by the number of valid slots each window has:
  prev   the 8 slots of the laser's own history (graph: the laser's previous returns; grid: the pixels to the left);
  rows   the 24 slots of the rows above (graph: the rows' returns ranked by decoded azimuth; grid: the pixels above).
A point whose grid window is short of valid pixels where the graph still has returns is where "skipping the missing
returns" can pay.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/grid_vs_graph_slots.py --n 10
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

N_PREV, N_ROWS = 8, 24


def load(run):
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    return model, kw, fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="EXP-0238")
    ap.add_argument("--grid", default="EXP-0246")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0026/grid_vs_graph_slots.json")
    a = ap.parse_args()
    models = {"graph": load(a.graph), "grid": load(a.grid)}
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    rows = {f"{q:g}": [] for q in a.posq}
    with torch.no_grad():
        for i, f in enumerate(files):
            for q in a.posq:
                res = {}
                for name, (model, kw, fb) in models.items():
                    b = collate([frames_for([f], kw)[0]])
                    ctx = with_messages(with_feedback(build_context(b, q, **kw), fb, b, q, kw), model)
                    bits = model(ctx).double().numpy()
                    ok = ctx["ok"].numpy()
                    assert ok.shape[1] >= N_PREV + N_ROWS, ok.shape
                    res[name] = (bits, ok[:, :N_PREV].sum(1), ok[:, N_PREV:N_PREV + N_ROWS].sum(1))
                assert len(res["graph"][0]) == len(res["grid"][0])
                rows[f"{q:g}"].append(dict(
                    d=(res["grid"][0] - res["graph"][0]).tolist(), base=res["graph"][0].tolist(),
                    grid_prev=res["grid"][1].tolist(), grid_rows=res["grid"][2].tolist(),
                    graph_prev=res["graph"][1].tolist(), graph_rows=res["graph"][2].tolist()))
            print(f"[{i + 1}/{len(files)}] {Path(f).stem}", flush=True)
    summary = {}
    for q, rr in rows.items():
        d = np.concatenate([np.asarray(r["d"]) for r in rr])
        base = np.concatenate([np.asarray(r["base"]) for r in rr])
        gp, gr = (np.concatenate([np.asarray(r[k]) for r in rr]) for k in ("grid_prev", "grid_rows"))
        hp, hr = (np.concatenate([np.asarray(r[k]) for r in rr]) for k in ("graph_prev", "graph_rows"))
        tot = d.sum()
        print(f"\nposQ {q}: grid - graph {d.mean():+.4f} bit/pt ({100 * tot / base.sum():+.2f}% of the graph's bits), "
              f"{len(d)} points")
        s = {"mean": float(d.mean()), "rel": float(tot / base.sum()), "bins": {}}
        for name, g, h, n_ in (("rows above", gr, hr, N_ROWS), ("own history", gp, hp, N_PREV)):
            short = h - g                                   # slots the graph has and the grid lacks
            print(f"  {name}: valid slots grid {g.mean():.1f} / graph {h.mean():.1f} of {n_}")
            for lo, hi, lab in ((-n_, 0, "grid >= graph"), (1, 2, "graph +1-2"), (3, 5, "graph +3-5"),
                                (6, n_, "graph +6 or more")):
                m = (short >= lo) & (short <= hi)
                if m.any():
                    print(f"    {lab:17s} points {100 * m.mean():5.1f}%: grid - graph {d[m].mean():+.4f} bit/pt, "
                          f"share of the difference {100 * d[m].sum() / tot:5.1f}%")
                    s["bins"][f"{name}: {lab}"] = dict(share_points=float(m.mean()), mean=float(d[m].mean()),
                                                       share_diff=float(d[m].sum() / tot))
        summary[q] = s
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
