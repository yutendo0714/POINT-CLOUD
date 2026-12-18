"""HB-179 first pass (2026-12-19): brick-laid tiles (build_context's stagger) on a tiled model without retraining.

F2 / F4 cut the acquisition graph into 8 azimuth sectors x 8 laser bands (408 sequential steps); the bands cost
+0.55..1.29% over the sectors alone on dev (0217 against 0214), almost all at each band's top laser, which has no rows
above. With each band's sector boundaries moved earlier by b * stagger, the band above's tile with the same sector index
starts `stagger` later and, in the lock-step wavefront, is decoded past a top-laser target's window wherever the target
lies in it (stagger >= 48 firings = 8 deg for bands of 8 and lead 6): ~80% of the band tops get their rows above back at
the same number of steps. Here the model's estimate (range + lateral bits per point, as real_codec's est_*) of the
tiled dev model on dev frames under: the tiles as trained, staggered tiles, and no bands (sectors only; the bound),
overall and on the band-top lasers.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/stagger_estimate.py --run EXP-0236
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, make_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0236")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--stride", type=int, default=800)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--staggers", type=float, nargs="+", default=[8.0, 10.0])
    ap.add_argument("--opp", type=float, nargs="*", default=[],
                    help="HB-179 opportunistic: staggers whose cover comes from the schedule (stagger_free_cover.py)")
    ap.add_argument("--tiles", action="store_true",
                    help="impose F2's tiles (8 sectors, bands of 8) on an untiled model (neutral to band positions)")
    ap.add_argument("--out", default="outputs/runs/ANA-0024/stagger_estimate.json")
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = None
    if cfg["model"].get("fb_base"):
        from train_lattice import load_fb_base, with_feedback
        fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu")
    variants = {}
    if a.tiles:
        variants["untiled"] = dict(kw)
        kw = dict(kw, sectors=8, bands=(8, 16, 24, 32, 40, 48, 56))
    tops = sorted(int(x) for x in kw.get("bands") or [])
    variants.update({"tiles": dict(kw), "nobands": dict(kw, bands=None)})
    for sv in a.staggers:
        variants[f"stagger{sv:g}"] = dict(kw, stagger=sv)
    for sv in a.opp:
        variants[f"opp{sv:g}"] = dict(kw, stagger=sv)
    if a.opp:
        sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
        from stagger_free_cover import cover_mask
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    acc = {q: {v: [0.0, 0.0] for v in variants} for q in a.posq}       # all points, band tops
    npts = {q: [0, 0] for q in a.posq}
    t0 = time.time()
    for fi, f in enumerate(files):
        b = collate([frames_for([f], kw)[0]])
        top = np.isin(b["laser"].numpy(), tops)
        for q in a.posq:
            npts[q][0] += len(top)
            npts[q][1] += int(top.sum())
            for v, kv in variants.items():
                bb = b
                if v.startswith("opp"):
                    bb = dict(b, xcov=torch.from_numpy(cover_mask(b, float(kv["stagger"]))))
                with torch.no_grad():
                    ctx = build_context(bb, q, **kv)
                    if fb is not None:
                        ctx = with_feedback(ctx, fb, bb, q, kv)
                    model(ctx)
                    bits = sum(x.double() for x in model.last_parts).numpy()
                acc[q][v][0] += float(bits.sum())
                acc[q][v][1] += float(bits[top].sum())
            line = ", ".join(f"{v} {acc[q][v][0] / npts[q][0]:.4f}" for v in variants)
            print(f"[{fi + 1}/{len(files)}] {Path(f).stem} posQ {q:g} ({time.time() - t0:.0f} s): {line}", flush=True)
    res = {"run": a.run, "frames": [Path(f).stem for f in files], "band_tops": tops, "posq": {}}
    print(f"\n{a.run}, {len(files)} frames of 08 (every {a.stride}); bits per point (range + lateral, the estimate)")
    for q in a.posq:
        base_all = acc[q]["tiles"][0] / npts[q][0]
        base_top = acc[q]["tiles"][1] / max(npts[q][1], 1)
        r = {}
        for v in variants:
            all_ = acc[q][v][0] / npts[q][0]
            top_ = acc[q][v][1] / max(npts[q][1], 1)
            r[v] = dict(all=all_, top=top_, d_all_pct=(all_ / base_all - 1) * 100, d_top_pct=(top_ / base_top - 1) * 100)
            print(f"posQ {q:g} {v:>11}: all {all_:.4f} ({r[v]['d_all_pct']:+.2f}%), band tops {top_:.4f} "
                  f"({r[v]['d_top_pct']:+.2f}%)")
        res["posq"][str(q)] = r
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
