"""ANA-0024 4.15 (2026-12-19): do the smooth points pay for a short history along the laser at the coarse rates?

At posQ 64 the smooth points (range change < 1% from the laser's previous return, 81% of the points) cost 1.43 bits of
range against a noise floor of ~0.5 (ANA-0010), 55% of all bits. At a coarse quantisation the decoded ranges of a
smooth surface form a staircase: the range bin stays for a run of returns, then moves by one. Where the surface sits
inside its bin (the phase) is visible only in the run lengths, and the model sees the laser's previous 8 returns
(prev 8) - a near-frontal wall at 10 m crosses a 64 mm bin every ~20 returns. This measures, per point of the model's
estimate (model.last_parts, as bit_breakdown.py), the range bits by the length of the current run (consecutive previous
returns of the laser in the same range bin, the bin = floor(range / posQ), a proxy for the ray voxel) and by whether
the point stays in the bin or leaves it; and how much of a run the rows above already see (the nearest return of the
laser above in azimuth crosses its own bin within +-2 returns: a vertical wall's staircase repeats in the row above).

  python scripts/analysis/run_phase_diag.py --run EXP-0238 --posq 4 16 64 --stride 400 --out outputs/runs/ANA-0024/run_phase_0238.json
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

RUN_EDGES = [1, 2, 4, 8, 16, 32]          # run classes: 1, 2-3, 4-7, 8-15, 16-31, 32+
RUN_NAMES = ["1", "2-3", "4-7", "8-15", "16-31", "32+"]


def runs_per_laser(laser: np.ndarray, k: np.ndarray):
    """For each return: the length of the run of equal bins that ends at the laser's previous return (0 for a laser's
    first return), whether the return leaves that bin, and the index of the previous return (or -1)."""
    n = len(k)
    run = np.zeros(n, np.int64)
    jump = np.zeros(n, bool)
    first = np.r_[True, laser[1:] != laser[:-1]]
    cur = 0
    for i in range(n):                    # n ~ 120k per frame: a plain loop is fine for a diagnostic
        if first[i]:
            cur = 1
            continue
        run[i] = cur
        if k[i] == k[i - 1]:
            cur += 1
        else:
            jump[i] = True
            cur = 1
    return run, jump, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--seqs", default="08")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = frames_for(files, kw)
    acc = {f"{q:g}": {"rng": [], "lat": [], "kind": [], "run": [], "jump": [], "above": [], "band": []} for q in a.posq}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            p = b["p"].numpy()
            laser = b["laser"].numpy()
            u = b["u"].numpy()
            r = np.linalg.norm(p, axis=1)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            rel = np.full(len(p), np.inf)
            rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
            kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
            band = np.digitize(r, [10.0, 20.0, 40.0])
            bd = {k_: v.to(a.device) for k_, v in b.items()}
            for q in a.posq:
                bits = model(with_messages(with_feedback(build_context(bd, q, **kw), fb, bd, q, kw), model))
                rng, lat = (x.cpu().numpy() for x in model.last_parts)
                kb = np.floor(r * 1000.0 / q).astype(np.int64)
                run, jump, first = runs_per_laser(laser, kb)
                # the row above: does the nearest return of the laser above (by the data's azimuth units) leave its
                # bin within +-2 returns of it (the staircase step of a vertical surface, seen one laser up)?
                above = np.zeros(len(p), bool)
                for l_ in np.unique(laser):
                    s = np.where(laser == l_)[0]
                    sa = np.where(laser == l_ - 1)[0]
                    if len(sa) < 3:
                        continue
                    ja = np.r_[False, kb[sa][1:] != kb[sa][:-1]]           # the row above leaves its bin here
                    pos = np.clip(np.searchsorted(u[sa], u[s]), 0, len(sa) - 1)
                    win = np.zeros(len(s), bool)
                    for o in range(-2, 3):
                        win |= ja[np.clip(pos + o, 0, len(sa) - 1)]
                    above[s] = win
                d = acc[f"{q:g}"]
                for key, v in (("rng", rng), ("lat", lat), ("kind", kind), ("run", run), ("jump", jump),
                               ("above", above), ("band", band)):
                    d[key].append(v)
            print(i, len(p), flush=True)
    out = {}
    for q, d in acc.items():
        c = {k_: np.concatenate(v) for k_, v in d.items()}
        tot = c["rng"] + c["lat"]
        sm = c["kind"] == 0
        rc = np.digitize(c["run"], RUN_EDGES[1:])
        res = dict(points=int(len(tot)), bits=float(tot.mean()), range=float(c["rng"].mean()),
                   smooth_share=float(sm.mean()), smooth_range=float(c["rng"][sm].mean()),
                   smooth_range_bit_share=float(c["rng"][sm].sum() / tot.sum()), rows=[])
        print(f"\nposQ {q}: {len(tot)} points, {tot.mean():.3f} bits/pt (range {c['rng'].mean():.3f}); smooth "
              f"{sm.mean():.1%} of points, range {c['rng'][sm].mean():.3f} bits, {c['rng'][sm].sum() / tot.sum():.1%} of all bits")
        print("  smooth points by the run they end (run of equal bins up to the previous return) and stay / leave:")
        for j, name in enumerate(RUN_NAMES):
            m = sm & (rc == j)
            if m.sum() == 0:
                continue
            row = dict(run=name, share=float(m.mean()), frac_of_smooth=float(m.sum() / sm.sum()))
            for lab, mm in (("stay", m & ~c["jump"]), ("leave", m & c["jump"])):
                row[lab] = dict(n=int(mm.sum()), frac=float(mm.sum() / max(m.sum(), 1)),
                                range=float(c["rng"][mm].mean()) if mm.any() else None,
                                bit_share=float(c["rng"][mm].sum() / tot.sum()))
            for lab, mm in (("above_sees", m & c["above"]), ("above_blind", m & ~c["above"])):
                row[lab] = dict(frac=float(mm.sum() / max(m.sum(), 1)),
                                leave_rate=float(c["jump"][mm].mean()) if mm.any() else None,
                                range=float(c["rng"][mm].mean()) if mm.any() else None)
            res["rows"].append(row)
            print(f"  run {name:5s} {m.sum() / sm.sum():6.1%} of smooth: stay {row['stay']['frac']:6.1%} at "
                  f"{row['stay']['range'] if row['stay']['range'] is not None else float('nan'):6.3f} bits, leave "
                  f"{row['leave']['frac']:6.1%} at {row['leave']['range'] if row['leave']['range'] is not None else float('nan'):6.3f} bits"
                  f" | share of all bits: stay {row['stay']['bit_share']:5.1%}, leave {row['leave']['bit_share']:5.1%}"
                  f" | row above crosses nearby {row['above_sees']['frac']:5.1%} (leave rate "
                  f"{row['above_sees']['leave_rate'] if row['above_sees']['leave_rate'] is not None else float('nan'):.2f} vs "
                  f"{row['above_blind']['leave_rate'] if row['above_blind']['leave_rate'] is not None else float('nan'):.2f})")
        out[q] = res
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
