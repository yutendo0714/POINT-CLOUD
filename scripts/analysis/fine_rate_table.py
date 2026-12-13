"""Fine precision (2026-12-13): the voxel-lossless comparison at posQ 1 / 2 / 4 on the 413 test frames (11-21, every
50th scan). Lattice = a run's eval (2,045 frames, the 413 subset) + the coded step classes and header
(outputs/runs/ANA-steps-graph/lat2_test413.json, the same at every rate) + the lateral escape excess (--esc per rate, real
coder vs estimate); octree = AnyPcc + cone estimates (eval_est per_frame.json) + 0.03 bpp side information; per frame =
the cheaper (+1 bit). Baselines: ELiC official (eval_rate per_frame.csv), AnyPcc official (eval_est per_frame.json),
the G-PCC octree (gpcc_predgeom json, IDCM 1). posQ 4 rows come from the earlier runs (EXP-0009, EXP-0170, the G-PCC
oct1_test413, our octree's posQ-4 estimate).

  python scripts/analysis/fine_rate_table.py --lattice EXP-0209 --octree EXP-0210c --rates 1 2 4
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
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402


def key(path: str) -> str:
    p = Path(path)
    return f"{p.parts[-3]}/{p.stem}"


def table_json(paths: list[str], mode: str | None = None) -> dict:
    out = {}
    for p in paths:
        f = ROOT / p
        if not f.exists():
            continue
        if f.suffix == ".csv":
            df = pd.read_csv(f)
            for fl, q, b in zip(df["file"], df["posq"], df["bpp"]):
                out[(key(fl), int(q))] = float(b)
        else:
            for r in json.loads(f.read_text()):
                if mode is not None and r.get("mode") != mode:
                    continue
                if "bpp" in r:
                    out[(key(r["file"]), int(r["posq"]))] = float(r["bpp"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", default="EXP-0209")
    ap.add_argument("--lattice-tag", default="final")
    ap.add_argument("--octree", nargs="+", default=["outputs/runs/EXP-0210c/per_frame.json", "outputs/runs/EXP-0202e/per_frame.json"],
                    help="AnyPcc + cone estimates (posQ 1 / 2 from EXP-0210c, posQ 4 from 0202e, the same weights)")
    ap.add_argument("--rates", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--esc", type=float, nargs="+", default=[0.03, 0.025, 0.020],
                    help="lateral escape excess per rate (real coder vs estimate)")
    a = ap.parse_args()
    files10 = lidar.semantickitti_files(ROOT / "data" / "semantickitti", resolve_seqs("test"), 10)
    ev = json.loads((ROOT / "outputs/runs" / a.lattice / f"eval_{a.lattice_tag}.json").read_text())["val"]
    lat = {}
    for q in a.rates:
        pf = ev[f"{q:g}"]["per_frame"]
        for f, v in zip(files10, pf):
            lat[(key(f), q)] = v
    side = {key(r["file"]): r["lat2"] + r["header_bpp"]
            for r in json.loads((ROOT / "outputs/runs/ANA-steps-graph/lat2_test413.json").read_text())}
    elic = table_json(["outputs/runs/EXP-0210e/per_frame.csv", "outputs/runs/EXP-0009/per_frame.csv"])
    anyp = table_json(["outputs/runs/EXP-0210a/per_frame.json", "outputs/runs/EXP-0170/test413.json"])
    gpcc = table_json(["outputs/runs/EXP-0168/oct1_test413_fine.json", "outputs/runs/EXP-0168/oct1_test413.json"], "oct1")
    octr = table_json(a.octree)
    esc = dict(zip(a.rates, a.esc))
    frames = sorted(side)
    rows = []
    for q in a.rates:
        fr = [f for f in frames if all((f, q) in t for t in (elic, anyp, gpcc, octr))]
        L = np.array([lat[(f, q)] + side[f] + esc[q] for f in fr])
        O = np.array([octr[(f, q)] + 0.03 for f in fr])
        rows.append(dict(posq=q, frames=len(fr), gpcc=np.mean([gpcc[(f, q)] for f in fr]),
                         elic=np.mean([elic[(f, q)] for f in fr]), anypcc=np.mean([anyp[(f, q)] for f in fr]),
                         lattice=L.mean(), octree=O.mean(), system=np.minimum(L, O).mean() + 1.0 / 120000,
                         lattice_share=float((L < O).mean())))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for c in ("elic", "anypcc", "octree", "lattice", "system"):
        for base in ("gpcc", "elic", "anypcc"):
            if c == base:
                continue
            r = df[c] / df[base]
            print(f"{c:8s} vs {base:6s}: " + " / ".join(f"{100 * (v - 1):+.1f}%" for v in r) +
                  f"  BD {100 * (math.exp(np.log(r).mean()) - 1):+.1f}%")


if __name__ == "__main__":
    main()
