"""HB-207 first pass (2026-12-20, GPU): how much could the hybrid's octree part save if it were coded given the lattice
part's voxels (the lattice decoded first)?

The hybrid (HB-199 / HB-200) codes the bottom lasers' returns with the octree (AnyPcc + cone) independently of the top
lasers' lattice part; the decoder takes the union. Objects span both parts (a car's upper part on the top lasers, its
lower part on the bottom ones), so at coarse levels the two parts' occupancies are shared. Under one octree model the
chain rule gives the conditional cost of the octree part given the lattice part as
    H(oct | lat) ~ H(oct u lat) - H(lat)
(whole frame minus the lattice part alone, both with the same model), against the octree part alone, H(oct). The
difference H(oct) - [H(all) - H(lat)] is the most a conditional octree (the lattice part's occupancy as context at
every level) could save under this model - an estimate, no model trained with that context yet. Per frame, rate and
split L (one split per frame, HB-199's L values).

  python scripts/analysis/hb207_conditional_octree.py --every 4 --posq 32 64 --splits 16 24 28 32 40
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
sys.path.insert(0, str(ROOT / "scripts" / "anypcc"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from laser_split_sectors import files_for  # noqa: E402

OUT = ROOT / "outputs/runs/ANA-HB205"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="outputs/runs/EXP-0202/model_final.pt")
    ap.add_argument("--cone-max-mm", type=float, default=512.0)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--splits", type=int, nargs="+", default=[16, 24, 28, 32, 40])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from finetune import sensor_any, voxels
    from pcc.anypcc.model import UCMCone
    from pcc.lattice.data import read_lattice
    from torchsparse import SparseTensor
    model = UCMCone(64, 5, device="cuda", cone=True, max_node_mm=a.cone_max_mm)
    model.load_state_dict(torch.load(ROOT / a.weights, map_location="cpu"))
    model.eval()
    files = files_for(a.stride, "dev")[:: a.every]
    if a.limit:
        files = files[: a.limit]

    def bits(xyz, sensor, q):
        if len(xyz) == 0:
            return 0.0
        C = voxels(xyz.astype(np.float64), q)
        x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
        return float(model(x, sensor=sensor, posq=q, return_bits=True))

    rows = []
    t0 = time.time()
    with torch.no_grad():
        for i, f in enumerate(files):
            xyz, laser = read_lattice(f)
            sensor = sensor_any(f, 0.0, with_prev=False)
            row = dict(file=f, n=int(len(xyz)))
            for q in a.posq:
                r = dict(all=bits(xyz, sensor, q))
                for L in a.splits:
                    r[f"lat_{L}"] = bits(xyz[laser < L], sensor, q)       # the lattice part alone (same model)
                    r[f"oct_{L}"] = bits(xyz[laser >= L], sensor, q)      # the octree part alone (HB-199)
                row[f"{q:g}"] = r
            rows.append(row)
            print(f"  {i + 1} / {len(files)} {Path(f).stem} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cond_octree_e{a.every}.json").write_text(json.dumps(rows))
    for q in a.posq:
        qs = f"{q:g}"
        for L in a.splits:
            oc = np.array([r[qs][f"oct_{L}"] for r in rows])
            cond = np.array([r[qs]["all"] - r[qs][f"lat_{L}"] for r in rows])
            n = np.array([r["n"] for r in rows], float)
            print(f"posQ {qs} L {L}: octree part alone {np.mean(oc / n):.4f} bpp, given the lattice part (chain rule) "
                  f"{np.mean(cond / n):.4f} bpp, saving {np.mean((oc - cond) / n):+.4f} bpp ({100 * np.mean((oc - cond) / oc):.1f}% of the part)")


if __name__ == "__main__":
    main()
