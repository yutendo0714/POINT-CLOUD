"""Where a tiled model's change acts along its chains (2026-12-22; the review of 2026-12-22 section 2 (3), ANA-0029: the
decision of 0273 (HB-213) and 0247 (HB-175) with the bits split by position). Per point of dev frames (08), the model's
range and lateral bits (model.last_parts) under two runs, by region:
  band heads   - the lasers starting a band (8, 16, ..., 56): no rows above in their tile;
  chain first  - the first return of its (laser, sector) chain (no own-laser history), band heads excluded;
  chain next 2 - its 2nd and 3rd returns;
  interior     - the rest.
Sectors as the codec's tiles: 8 by the nominal azimuth (th0 + unit x u). Printed per rate: the share of the points, the
two runs' bits per point (range, lateral), the change and its share of the frame's total change. The side information
that a run adds (e.g. HB-175's offsets) is not in the model's bits - it is counted by the real coder.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/chain_head_breakdown.py --ref EXP-0256 --run EXP-0273
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from inter_gain_by_kind import load_run  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import UNIT, build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, with_feedback, with_messages  # noqa: E402

HEADS = [8, 16, 24, 32, 40, 48, 56]
REGIONS = ["band heads", "chain first", "chain next 2", "interior"]


def regions(b, sectors: int) -> np.ndarray:
    laser = b["laser"].numpy()
    nom = (b["th0"] + UNIT * b["u"]).numpy()
    sec = np.clip(np.floor(sectors * np.mod(nom - math.pi, 2 * math.pi) / (2 * math.pi)), 0, sectors - 1).astype(int)
    pos = np.full(len(laser), 99)
    for k in np.unique(laser):
        idx = np.where(laser == k)[0]
        for s in range(sectors):
            ch = idx[sec[idx] == s]
            pos[ch] = np.minimum(np.arange(len(ch)), 99)
    r = np.where(pos == 0, 1, np.where(pos <= 2, 2, 3))
    return np.where(np.isin(laser, HEADS), 0, r)


def parts(model, kw, fb, f, q):
    b = collate([frames_for([f], kw)[0]])
    ctx = with_feedback(build_context(b, q, **kw), fb, b, q, kw)
    model(with_messages(ctx, model))
    rng, lat = (x.double().numpy() for x in model.last_parts)
    return b, rng, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="EXP-0256")
    ap.add_argument("--run", default="EXP-0273")
    ap.add_argument("--n", type=int, default=21)
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--sectors", type=int, default=8)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m0, m1 = load_run(a.ref, "cpu"), load_run(a.run, "cpu")
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.n]
    acc = {f"{q:g}": {r: dict(n=0, r0=0.0, l0=0.0, r1=0.0, l1=0.0) for r in REGIONS} for q in a.posq}
    with torch.no_grad():
        for i, f in enumerate(files):
            for q in a.posq:
                b0, r0, l0 = parts(*m0, f, q)
                b1, r1, l1 = parts(*m1, f, q)
                assert torch.equal(b0["p"], b1["p"]), "the two runs' frames differ"
                reg = regions(b0, a.sectors)
                for j, name in enumerate(REGIONS):
                    mk = reg == j
                    e = acc[f"{q:g}"][name]
                    e["n"] += int(mk.sum())
                    e["r0"] += float(r0[mk].sum()); e["l0"] += float(l0[mk].sum())
                    e["r1"] += float(r1[mk].sum()); e["l1"] += float(l1[mk].sum())
            print(f"[{i + 1}/{len(files)}] {Path(f).stem}", flush=True)
    out = {}
    for q, d in acc.items():
        N = sum(e["n"] for e in d.values())
        tot0 = sum(e["r0"] + e["l0"] for e in d.values())
        dtot = sum(e["r1"] + e["l1"] - e["r0"] - e["l0"] for e in d.values())
        print(f"\nposQ {q}: {a.run} vs {a.ref}, total {100 * dtot / tot0:+.3f}% ({N} points)")
        rows = {}
        for name, e in d.items():
            n = max(e["n"], 1)
            dr, dl = (e["r1"] - e["r0"]) / n, (e["l1"] - e["l0"]) / n
            share = (e["r1"] + e["l1"] - e["r0"] - e["l0"]) / dtot if dtot else float("nan")
            rows[name] = dict(share_points=e["n"] / N, bits_ref=(e["r0"] + e["l0"]) / n, d_range=dr, d_lateral=dl,
                              share_of_change=share)
            print(f"  {name:13s} {e['n'] / N:6.2%} of the points: {(e['r0'] + e['l0']) / n:7.3f} bits/pt, "
                  f"change range {dr:+.3f} lateral {dl:+.3f} bits/pt ({100 * share:+.0f}% of the change)")
        out[q] = dict(total_change=dtot / tot0, regions=rows)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(dict(ref=a.ref, run=a.run, rates=out), indent=1))


if __name__ == "__main__":
    main()
