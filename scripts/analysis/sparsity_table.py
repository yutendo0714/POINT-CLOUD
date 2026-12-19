"""HB-163 (2026-12-19): is the lattice's lead over the octree a property of sparse data? The same scans of 08 (dev, every
10th) with all 64 lasers, every 2nd (32) and every 4th (16, ~1.4 deg spacing as the HDL-32E of nuScenes), coded by the
lattice (0238 / 0250 / 0251, trained on the same subsets of 00-07, 09, 10) and by G-PCC (octree IDCM 1, the final
tables' reference; scripts/eval/gpcc_predgeom.py --laser-keep, ANA-HB163/oct1_08_keep<k>.json) on the same points.

The lattice's rate per frame = the model's estimate (range + lateral, eval_final.json) + the step classes and the
header as the real encoder writes them (spindle_protocol.step_bits on the subset). Steps are computed once and cached
(--steps-only computes them without the lattice runs). Ratios lattice / G-PCC per rate (means over the frames) and their
geometric mean (all lossless at the same quantisation).

  python scripts/analysis/sparsity_table.py --steps-only
  python scripts/analysis/sparsity_table.py --out outputs/runs/ANA-HB163/table.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402

RUNS = {1: "EXP-0238", 2: "EXP-0250", 4: "EXP-0251"}
RATES = ["4", "8", "16", "32", "64"]
OUT = ROOT / "outputs/runs/ANA-HB163"


def frames():
    return [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", ["08"], 10)]


def steps_for(k: int, files: list[str]) -> dict:
    """{file: (step + header bits, points)} of the k-th-laser subset, cached."""
    path = OUT / f"steps_keep{k}.json"
    if path.exists():
        return json.loads(path.read_text())
    from spindle_protocol import step_bits
    ds = LatticeFrames(files, laser_keep=k)
    res = {}
    for i, f in enumerate(files):
        b = collate([ds[i]])
        sb, hb, kind = step_bits(b)
        res[f] = (float(sb + hb), int(len(b["p"])), kind)
        if i % 50 == 0:
            print(f"  steps keep {k}: {i} / {len(files)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-only", action="store_true")
    ap.add_argument("--keeps", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--out", default=None)
    ap.add_argument("--transfer-tag", default="tr",
                    help="with --transfer: eval_keep<k><tag>.json - tr = the laser embedding as trained (laser j of the "
                         "subset gets the 64-laser model's row j), tre = remapped to its own laser (row j*k, "
                         "train_lattice.py --emb-stride)")
    ap.add_argument("--transfer", action="store_true",
                    help="the 64-laser model 0238 evaluated on the subsets without retraining (eval_keep<k>tr.json, a "
                         "conservative early look: its rows above are now 2 / 4 lasers apart)")
    a = ap.parse_args()
    files = frames()
    steps = {k: steps_for(k, files) for k in a.keeps}
    for k in a.keeps:
        v = np.array([steps[k][f][0] / steps[k][f][1] for f in files])
        print(f"keep {k}: {len(files)} frames, points {np.mean([steps[k][f][1] for f in files]):.0f}, "
              f"steps + header {v.mean():.4f} bpp")
    if a.steps_only:
        return
    out = {}
    for k in a.keeps:
        ev = ROOT / "outputs/runs" / RUNS[k] / "eval_final.json"
        if a.transfer and k > 1:
            ev = ROOT / "outputs/runs" / RUNS[1] / f"eval_keep{k}{a.transfer_tag}.json"
        gp = OUT / f"oct1_08_keep{k}.json"
        if not ev.exists() or not gp.exists():
            print(f"keep {k}: missing {ev if not ev.exists() else gp}")
            continue
        e = json.loads(ev.read_text())["val"]
        g = {}
        for r in json.loads(gp.read_text()):
            if "bpp" in r:
                g[(r["file"], f"{r['posq']}")] = r["bpp"]
        rows, ratios = {}, []
        for q in RATES:
            lat = np.asarray(e[q]["per_frame"]) + np.array([steps[k][f][0] / steps[k][f][1] for f in files])
            assert len(lat) == len(files), (k, q, len(lat), len(files))
            gpc = np.array([g[(f, q)] for f in files])
            ratio = lat.mean() / gpc.mean()
            ratios.append(ratio)
            rows[q] = dict(lattice=float(lat.mean()), gpcc=float(gpc.mean()), ratio=float(ratio),
                           frames_lattice_lower=float((lat < gpc).mean()))
        bd = float(np.exp(np.mean(np.log(ratios))) - 1)
        name = RUNS[k] if not (a.transfer and k > 1) else f"{RUNS[1]} without retraining"
        out[str(k)] = dict(run=name, lasers=64 // k, rates=rows, gmean_change=bd)
        print(f"\n{64 // k} lasers ({name}): lattice / G-PCC octree IDCM 1 on the same points, 08 ({len(files)} frames)")
        for q in RATES:
            r = rows[q]
            print(f"  posQ {q:>2s}: lattice {r['lattice']:.3f}  G-PCC {r['gpcc']:.3f}  {100 * (r['ratio'] - 1):+.1f}%  "
                  f"(lattice lower on {r['frames_lattice_lower']:.0%})")
        print(f"  geometric mean of the rate ratios: {100 * bd:+.1f}%")
    if a.out and out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
