"""nuScenes comparison table (ADR-0016, 2026-12-11): our coders and the baselines on the same keyframes (val for
decisions, test once), every 20th keyframe, scene points, the five rates.

  lattice  = the lattice model's estimate (eval_<tag>.json of the run, per frame, range + lateral) + the coded steps
             (return mask, HB-152) + header (outputs/runs/ANA-nusc/steps_<split>301.json)
  octree   = AnyPcc + cone (eval_est per_frame.json, or real_cone per_frame.json with --octree-is-real)
  per frame = the cheaper of the two per frame (+1 bit / frame)
  baselines: any per_frame.json (eval_est / anypcc_eval: bpp per (file, posq)) or per_frame.csv (eval_rate)
BD = geometric mean of the bpp ratios over the rates (identical distortion: lossless at each posQ).

  python scripts/analysis/rate_switch_nusc.py --split val --lattice EXP-0196 --lattice-tag final \
      --octree outputs/runs/EXP-0199v/per_frame.json \
      --base "AnyPcc official=outputs/runs/EXP-0197v/per_frame.json" "AnyPcc retrained=outputs/runs/EXP-0198v/per_frame.json" \
             "ELiC official=outputs/runs/EXP-0201ov/per_frame.csv" "ELiC retrained=outputs/runs/EXP-0201av/per_frame.csv"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import nuscenes  # noqa: E402

RATES = [4, 8, 16, 32, 64]


def key(f: str) -> str:
    return Path(f).name


def load_table(path: str) -> dict:
    p = ROOT / path
    if p.suffix == ".csv":
        df = pd.read_csv(p)
        return {(key(f), int(q)): b for f, q, b in zip(df["file"], df["posq"], df["bpp"])}
    js = json.loads(p.read_text())
    return {(key(r["file"]), int(r["posq"])): r["bpp"] for r in js}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--lattice", default=None, help="lattice run (outputs/runs/<run>/eval_<tag>.json)")
    ap.add_argument("--lattice-tag", default="final")
    ap.add_argument("--side-tag", default="",
                    help="2026-12-21: the side-bits file steps_<split>301<tag>.json (e.g. _inter: LATN / LATM choice + "
                         "compact header + pose; _intra: LATN + compact header; mask_prev_real.py --side-out)")
    ap.add_argument("--octree", default=None, help="per-frame json of AnyPcc + cone")
    ap.add_argument("--octree-is-real", action="store_true", help="real bitstreams with side info (no side added)")
    ap.add_argument("--octree-side-bpp", type=float, default=None,
                    help="side info added to an estimated octree (default: 152 bytes per scan / its points)")
    ap.add_argument("--base", nargs="*", default=[], help='"name=path" per baseline')
    ap.add_argument("--lattice-alt", default=None,
                    help="2026-12-21: a second lattice the encoder may choose per frame (e.g. the intra EXP-0205 next to "
                         "the inter EXP-0243 - a scene's first sweep has no previous one): RUN:TAG:SIDE_TAG[:REAL]")
    ap.add_argument("--real", default=None,
                    help="2026-12-19 (ANA-0024 4.13): real-bytes rows of the lattice run (real_codec.py --dataset nuscenes, "
                         "e.g. outputs/runs/EXP-0205/real_test31_free_cpu.json): the lattice column is scaled per rate "
                         "by their real / estimate ratio (ratio of the means, a subset of the keyframes)")
    ap.add_argument("--legacy", action="store_true",
                    help="the tables of 2026-12-19..21 as made: the real / estimate ratio of the totals (range + lateral + "
                         "steps + header) applied to every frame's total, and a fixed choice cost of 1 or 2 bits per "
                         "25,000 points. Default since 2026-12-22 (ANA-0029 section 4.1): the ratio of the estimated part "
                         "only (real - steps - header over range + lateral) scales the estimate, the exact steps and "
                         "header are added unscaled, and the per-frame choice costs one byte over the frame's own points")
    args = ap.parse_args()
    root = ROOT / ("data/nuscenes_test" if args.split == "test" else "data/nuscenes")
    files = nuscenes.split_files(root, args.split, True, args.stride)
    keys = [key(f) for f in files]
    cols = {}
    specs = []
    if args.lattice:
        specs.append(("lattice", args.lattice, args.lattice_tag, args.side_tag, args.real))
    if args.lattice_alt:
        a_ = args.lattice_alt.split(":")
        specs.append(("lattice_alt", a_[0], a_[1], a_[2], a_[3] if len(a_) > 3 else None))
    for col, run, tag, stag, real in specs:
        ev = json.loads((ROOT / "outputs/runs" / run / f"eval_{tag}.json").read_text())["val"]
        side = {key(r["file"]): (r["steps"], r["header_bpp"])
                for r in json.loads((ROOT / f"outputs/runs/ANA-nusc/steps_{args.split}301{stag}.json").read_text())}
        lat, est = {}, {}
        for q in RATES:
            pf = ev[f"{q:g}"]["per_frame"]
            assert len(pf) == len(keys), (len(pf), len(keys))
            for k, v in zip(keys, pf):
                est[(k, q)] = v
                lat[(k, q)] = v + side[k][0] + side[k][1]
        if real:                              # measured real / estimate per rate (the encoder's choices, edge escape)
            rr = json.loads((ROOT / real).read_text())
            for q in RATES:
                rq = [r for r in rr if int(r["posq"]) == q]
                assert rq and all(r["lossless"] in (True, None) for r in rq), q
                if args.legacy:
                    ratio = float(np.mean([r["bpp"] for r in rq])
                                  / np.mean([r["est_range_bpp"] + r["est_lateral_bpp"] + r["steps_bpp"] + r["header_bpp"]
                                             for r in rq]))
                    for k in keys:
                        lat[(k, q)] *= ratio
                else:                         # the estimated part only; steps and header are exact (ANA-0029 4.1)
                    ratio = float(np.mean([r["bpp"] - r["steps_bpp"] - r["header_bpp"] for r in rq])
                                  / np.mean([r["est_range_bpp"] + r["est_lateral_bpp"] for r in rq]))
                    for k in keys:
                        lat[(k, q)] = est[(k, q)] * ratio + side[k][0] + side[k][1]
                print(f"{col} ({run}) real / estimate at posQ {q}: {100 * (ratio - 1):+.2f}% ({len(rq)} keyframes"
                      f"{', totals' if args.legacy else ', range + lateral'})")
        cols[col] = lat
    if args.octree:
        o = load_table(args.octree)
        if not args.octree_is_real:
            npts = {key(f): len(nuscenes.read_scan(f)[0]) for f in files} if args.octree_side_bpp is None else None
            o = {kq: v + (args.octree_side_bpp if npts is None else 8.0 * 152 / npts[kq[0]]) for kq, v in o.items()}
        cols["octree"] = o
    for spec in args.base:
        name, path = spec.split("=", 1)
        cols[name] = load_table(path)
    npts_all = None
    if not args.legacy and "lattice" in cols and "octree" in cols:
        npts_all = np.array([len(nuscenes.read_scan(f)[0]) for f in files], dtype=np.float64)
    rows = []
    for q in RATES:
        r = dict(posq=q)
        for name, d in cols.items():
            v = [d.get((k, q)) for k in keys]
            r[name] = float(np.mean(v)) if all(x is not None for x in v) else float("nan")
        if "lattice" in cols and "octree" in cols:
            L = np.array([cols["lattice"][(k, q)] for k in keys])
            O = np.array([cols["octree"][(k, q)] for k in keys])
            if args.legacy:
                choice = np.full(len(keys), (2.0 if "lattice_alt" in cols else 1.0) / 25000)
            else:                                     # one byte per frame over its own points (as KITTI's system)
                choice = 8.0 / npts_all
            if "lattice_alt" in cols:                 # three choices per frame
                A = np.array([cols["lattice_alt"][(k, q)] for k in keys])
                r["per_frame"] = float((np.minimum(np.minimum(L, A), O) + choice).mean())
                r["alt_share"] = float(((A < L) & (A < O)).mean())
            else:
                r["per_frame"] = float((np.minimum(L, O) + choice).mean())
            r["lattice_share"] = float((L < O).mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    names = [c for c in df.columns if c not in ("posq", "lattice_share", "alt_share")]
    print(f"nuScenes {args.split}, {len(keys)} keyframes")
    print("bpp: " + "  ".join(f"{n}: " + " / ".join(f"{v:.3f}" for v in df[n]) for n in names))
    ours = [n for n in ("per_frame", "lattice", "lattice_alt", "octree") if n in df.columns]
    bases = [n for n in names if n not in ("per_frame", "lattice", "lattice_alt", "octree")]
    for o in ours:
        for b in bases:
            rr = df[o] / df[b]
            if rr.isna().any():
                continue
            bd = 100 * (math.exp(np.log(rr).mean()) - 1)
            print(f"{o:10s} vs {b:18s}: " + " / ".join(f"{100 * (x - 1):+.1f}%" for x in rr) + f"   BD {bd:+.1f}%")
    if "lattice_share" in df.columns:
        print("frames where the lattice is smaller: " + " / ".join(f"{v:.2f}" for v in df["lattice_share"]))
    if "alt_share" in df.columns:
        print("frames where the alternative lattice is chosen: " + " / ".join(f"{v:.3f}" for v in df["alt_share"]))


if __name__ == "__main__":
    main()
