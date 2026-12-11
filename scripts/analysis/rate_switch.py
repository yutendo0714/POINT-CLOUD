"""Choosing the architecture per rate or per frame (2026-12-09): the lattice coder (EXP-0169, test protocol) is better
at fine rates, the octree + cone + ray (EXP-0165 evaluated on the test frames, EXP-0172) at coarse ones. On the common
413 test frames (11-21 every 50th), compare with the official ELiC (EXP-0009 per frame):
  lattice  = 0169's range + lateral (eval_final.json, per frame) + LAT2 step classes + header (per frame,
             outputs/runs/ANA-steps-graph/lat2_test413.json) + the escape excess measured on dev (EXP-0167)
  octree   = 0172's estimated bits + 0.03 bpp of side information (motion + cones)
  per rate = the better coder's mean at each rate; per frame = the better coder for each frame (+1 bit / frame)
BD = geometric mean of the bpp ratios over the five rates (identical distortion: lossless at each posQ).

  python scripts/analysis/rate_switch.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402

RATES = [4, 8, 16, 32, 64]
ESC = {4: 0.020, 8: 0.015, 16: 0.010, 32: 0.007, 64: 0.004}       # lateral escape excess, EXP-0167 (dev)
SIDE_OCT = 0.03


def key(path: str) -> str:
    p = Path(path)
    return f"{p.parts[-3]}/{p.stem}"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", default="EXP-0169", help="lattice run with eval_final.json on the test frames")
    ap.add_argument("--octree", default="outputs/runs/EXP-0172/per_frame.csv", help="octree per-frame csv")
    ap.add_argument("--tag", default="summary_413")
    ap.add_argument("--octree-json", default=None, help="per-frame json of an AnyPcc variant (eval_est.py) instead of --octree")
    ap.add_argument("--octree-real-scale", default="1.0027,1.0032,1.0042,1.0060,1.0096",
                    help="real / estimate of the official AnyPcc per rate (EXP-0170b / 0170e), applied to --octree-json")
    ap.add_argument("--lattice-scale", default=None,
                    help="per-rate factors on the lattice's bpp (posQ 4..64), e.g. the encoder's symbol choices (HB-144) "
                         "measured on a sample of frames with the real encoder - an approximation, label it so")
    ap.add_argument("--anchor-json", default=None,
                    help="G-PCC per-frame json (gpcc_predgeom.py) as one more baseline; frames limited to those in it")
    ap.add_argument("--anchor-mode", default="oct1")
    ap.add_argument("--octree-is-real", action="store_true",
                    help="--octree-json holds real bitstreams with side information (EXP-0184r): no scaling, no side added")
    args = ap.parse_args()
    files10 = lidar.semantickitti_files(ROOT / "data" / "semantickitti", resolve_seqs("test"), 10)
    ev = json.loads((ROOT / "outputs/runs" / args.lattice / "eval_final.json").read_text())["val"]
    lat = {}
    for q in RATES:
        pf = ev[f"{q:g}"]["per_frame"]
        assert len(pf) == len(files10), (len(pf), len(files10))
        for f, v in zip(files10, pf):
            lat[(key(f), q)] = v
    side = {key(r["file"]): (r["lat2"], r["header_bpp"])
            for r in json.loads((ROOT / "outputs/runs/ANA-steps-graph/lat2_test413.json").read_text())}
    side_oct = 0.0 if args.octree_is_real else SIDE_OCT
    if args.octree_json:
        sc = dict(zip(RATES, [1.0] * 5 if args.octree_is_real else [float(x) for x in args.octree_real_scale.split(",")]))
        js = json.loads((ROOT / args.octree_json).read_text())
        oct_ = pd.DataFrame([dict(file=r["file"], posq=int(r["posq"]), bpp=r["bpp"] * sc[int(r["posq"])]) for r in js])
    else:
        oct_ = pd.read_csv(ROOT / args.octree)
    elic = pd.read_csv(ROOT / "outputs/runs/EXP-0009/per_frame.csv")
    anyp = json.loads((ROOT / "outputs/runs/EXP-0170/test413.json").read_text())
    anyd = {(key(r["file"]), int(r["posq"])): r["bpp"] for r in anyp}
    octd = {(key(f), int(q)): b + side_oct for f, q, b in zip(oct_["file"], oct_["posq"], oct_["bpp"])}
    elicd = {(key(f), int(q)): b for f, q, b in zip(elic["file"], elic["posq"], elic["bpp"])}
    frames = sorted(side)
    gd = None
    if args.anchor_json:                       # e.g. the best G-PCC octree (IDCM 1, EXP-0168), possibly partial
        gj = json.loads((ROOT / args.anchor_json).read_text())
        gd = {(key(r["file"]), int(r["posq"])): r["bpp"] for r in gj if r.get("mode") == args.anchor_mode and "bpp" in r}
        frames = [f for f in frames if all((f, q) in gd for q in RATES)]
        print(f"frames with the anchor at every rate: {len(frames)}")
    lsc = dict(zip(RATES, [float(x) for x in args.lattice_scale.split(",")])) if args.lattice_scale else {q: 1.0 for q in RATES}
    rows = []
    for q in RATES:
        L = lsc[q] * np.array([lat[(f, q)] + side[f][0] + side[f][1] + ESC[q] for f in frames])
        O = np.array([octd[(f, q)] for f in frames])
        E = np.array([elicd[(f, q)] for f in frames])
        AP = np.array([anyd[(f, q)] for f in frames])
        row = dict(posq=q, frames=len(frames), elic=E.mean(), anypcc=AP.mean(), lattice=L.mean(), octree=O.mean(),
                   per_rate=min(L.mean(), O.mean()), per_frame=np.minimum(L, O).mean() + 1.0 / 120000,
                   lattice_share=float((L < O).mean()))
        if gd is not None:
            row["gpcc"] = np.mean([gd[(f, q)] for f in frames])
        rows.append(row)
    df = pd.DataFrame(rows)
    bases = ("elic", "anypcc") + (("gpcc",) if gd is not None else ())
    for c in ("anypcc", "lattice", "octree", "per_rate", "per_frame") + (("elic",) if gd is not None else ()):
        for base in bases:
            if c == base:
                continue
            r = df[c] / df[base]
            df[f"{c}_vs_{base}"] = 100 * (r - 1)
            bd = 100 * (math.exp(np.log(r).mean()) - 1)
            print(f"{c:10s} vs {base:6s}: " + " / ".join(f"{v:.3f}" for v in df[c]) + "  " +
                  " / ".join(f"{v:+.1f}%" for v in df[f'{c}_vs_{base}']) + f"  BD {bd:+.1f}%")
    print("official ELiC: " + " / ".join(f"{v:.3f}" for v in df["elic"]))
    print("frames where the lattice is smaller: " + " / ".join(f"{v:.2f}" for v in df["lattice_share"]))
    out = ROOT / "outputs/runs/ANA-rate-switch"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
