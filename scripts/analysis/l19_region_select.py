"""L19 / L15 first pass (proposal 2026-12-07, HB-112 / HB-108): how much does choosing the coder per region (the
octree, Cartesian domain; or the lattice range coder, sensor domain) save over choosing it per frame (HB-93), with
the side information of the choice included?

Per frame (seq 08, every 400th: the frames of the first passes) and posQ:
  octree   EXP-0123's per-node bits (cache_node_bits.py). A region is an occupied node at level b_r (a cube of about
           S metres); its octree cost = the bits of every node inside it at levels b_r .. B-1. The levels above b_r
           are coded by the octree in every scheme.
  lattice  per point: the range bits of a trained lattice model (--lattice, CPU) + the realistic ray tax per point
           (ray_model.frame_analysis(per_point=True): step class, per-axis lateral correction, side information).
Schemes (bits per input point, duplicates included as in all our bpp):
  octree, lattice, frame (the cheaper per frame + 1 bit: HB-93)
  oracle   per region the cheaper coder + one flag per region (adaptive, context: the region's range bin): the
           upper bound of an encoder-side choice on a fixed partition (L15's MDL choice in its simplest form)
  rule_R   no flags: the lattice for regions nearer than R metres (decodable from the coarse levels); R on a grid,
           chosen on these frames (optimistic)
Caveats: the two coders are costed as if they did not interact (the lattice's neighbours inside octree regions are
decoded voxels there; the octree's contexts next to lattice regions); the lattice's step classes and side information
are attributed per point.

  source env/activate.sh
  python scripts/analysis/l19_region_select.py --lattice EXP-0138 --posq 4 16 64 \
      --out outputs/runs/FIRSTPASS/l19_region_select.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from cache_node_bits import load_node_bits  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.sensor import read_lattice  # noqa: E402
from ray_model import adaptive_bits, frame_analysis  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

OFF_MM = 131072.0
SIZES = [0.5, 1.0, 2.0, 4.0, 8.0]
RS = [5.0, 10.0, 15.0, 20.0, 30.0, 40.0]
RBINS = np.array([5.0, 10.0, 20.0, 40.0])


def lattice_point_bits(run: str, path: str, posqs):
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    model, ctx_kw = make_model(cfg["model"])
    sd = torch.load(ROOT / "outputs/runs" / run / "ckpt_final.pt", map_location="cpu")["model"]
    model.load_state_dict(sd)
    model.eval()
    b = collate([LatticeFrames([path])[0]])
    out = {}
    with torch.no_grad():
        for q in posqs:
            out[q] = model(build_context(b, q, **ctx_kw)).double().numpy()
    return out


def frame(path, posqs, run):
    p, _ = read_lattice(path)
    N = len(p)
    rng_bits = lattice_point_bits(run, path, posqs)
    tax = frame_analysis(path, posqs, 8, per_point=True)["per_point"]
    res = {}
    for q in posqs:
        lat_pp = rng_bits[q] + tax["step"] + tax["lateral"][f"{q:g}"] + tax["side"]
        nb, B = load_node_bits("EXP-0123", q, Path(path).stem)
        oct_total = sum(float(v[1].sum()) for v in nb.values())
        v = np.round((p * 1000 + OFF_MM) / q).astype(np.int64)
        r = dict(octree=oct_total / N, lattice=float(lat_pp.sum()) / N, range_bits=float(rng_bits[q].mean()),
                 tax=float((lat_pp - rng_bits[q]).mean()))
        r["frame"] = (min(oct_total, float(lat_pp.sum())) + 1.0) / N
        for S in SIZES:
            br = B - int(round(np.log2(S * 1000.0 / q)))
            shared = sum(float(nb[b][1].sum()) for b in nb if b < br)
            # octree cost per region
            keys, costs = [], []
            for b, (kk, bits) in nb.items():
                if b < br:
                    continue
                c = np.stack([(kk >> 42) & ((1 << 21) - 1), (kk >> 21) & ((1 << 21) - 1), kk & ((1 << 21) - 1)], 1)
                a = c >> (b - br)
                keys.append((a[:, 0] << 42) | (a[:, 1] << 21) | a[:, 2])
                costs.append(bits)
            keys, costs = np.concatenate(keys), np.concatenate(costs)
            reg, inv = np.unique(keys, return_inverse=True)
            oct_r = np.bincount(inv, weights=costs, minlength=len(reg))
            a = v >> (B - br)
            pk = (a[:, 0] << 42) | (a[:, 1] << 21) | a[:, 2]
            j = np.clip(np.searchsorted(reg, pk), 0, len(reg) - 1)
            ok = reg[j] == pk
            lat_r = np.bincount(j[ok], weights=lat_pp[ok], minlength=len(reg))
            if not ok.all():                       # points outside every octree region (should not happen)
                lat_r[0] += lat_pp[~ok].sum()
            ctr = np.stack([(reg >> 42) & ((1 << 21) - 1), (reg >> 21) & ((1 << 21) - 1), reg & ((1 << 21) - 1)], 1)
            ctr = ((ctr.astype(np.float64) + 0.5) * (1 << (B - br)) * q - OFF_MM) / 1000.0
            rr = np.linalg.norm(ctr, axis=1)
            use_lat = lat_r < oct_r
            flag = adaptive_bits(use_lat.astype(int), np.searchsorted(RBINS, rr)) * len(reg)
            r[f"oracle_{S:g}m"] = (shared + np.minimum(oct_r, lat_r).sum() + flag) / N
            r[f"oracle_{S:g}m_flagbits"] = flag / N
            r[f"oracle_{S:g}m_lat_share_pts"] = float(np.bincount(j[ok], minlength=len(reg))[use_lat].sum() / N)
            r[f"regions_{S:g}m"] = int(len(reg))
            for R in RS:
                r[f"rule{R:g}_{S:g}m"] = (shared + np.where(rr < R, lat_r, oct_r).sum()) / N
        res[f"{q:g}"] = r
    return res


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", default="EXP-0138")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(8)
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::args.stride][: args.frames]
    rows = []
    for f in files:
        r = frame(str(f), args.posq, args.lattice)
        rows.append(r)
        print(f.stem, json.dumps({q: {k: round(v, 3) for k, v in d.items() if not k.startswith(("rule", "regions"))}
                                  for q, d in r.items()}), flush=True)
    summ = {}
    for q in rows[0]:
        summ[q] = {k: float(np.mean([r[q][k] for r in rows])) for k in rows[0][q]}
        s = summ[q]
        best_range = min((k for k in s if k.startswith("rule")), key=lambda k: s[k])
        print(f"posQ {q}: octree {s['octree']:.3f} lattice {s['lattice']:.3f} (range {s['range_bits']:.3f} + tax "
              f"{s['tax']:.3f}) frame {s['frame']:.3f} | " +
              " ".join(f"oracle{S:g}m {s[f'oracle_{S:g}m']:.3f} (flags {s[f'oracle_{S:g}m_flagbits']:.3f}, lattice pts "
                       f"{s[f'oracle_{S:g}m_lat_share_pts']:.2f})" for S in SIZES) +
              f" | best range rule {best_range} {s[best_range]:.3f}", flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(lattice=args.lattice, summary=summ, frames=rows), indent=1))


if __name__ == "__main__":
    main()
