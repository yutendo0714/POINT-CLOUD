"""Total bits of the decodable lattice coder vs octree runs on the same frames (dev val), with the same-distortion BD-rate.

lattice total per frame = range bits (EXP run, eval_final.json) + step classes + side information + lateral corrections
(ANA-0010 ray_model.py on the same frames). All are bits per input point. The octree runs' per-frame bpp come from
their val_final.csv. Both are lossless at the same posQ, so the BD-rate is the mean log-ratio over posQ 4 / 16 / 64.
"hybrid" = per posQ, the smaller of the lattice coder and the given octree run (one flag per frame).

  python scripts/analysis/lattice_vs_octree.py --lattice EXP-0143 --tax outputs/runs/ANA-0010/ray_model_devval.json \
      --octree EXP-0002 EXP-0123
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.analysis.bdrate import same_distortion_rate_change  # noqa: E402
from pcc.data import lidar  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", nargs="+", required=True)
    ap.add_argument("--tax", default="outputs/runs/ANA-0010/ray_model_devval.json")
    ap.add_argument("--octree", nargs="+", default=["EXP-0002", "EXP-0123"])
    ap.add_argument("--csv", default="val_final.csv")
    ap.add_argument("--voxseg", action="store_true",
                    help="range bits of the voxel-along-the-ray symbol (outputs/runs/<run>/voxel_segment_val.json)")
    ap.add_argument("--realistic", action="store_true",
                    help="adaptive coders: step classes (adaptive_prev_since) and the per-axis lateral coder (lateral_bits_fact)")
    args = ap.parse_args()
    files = lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 10)[:200]
    stems = [Path(f).stem for f in files]
    tax = json.loads((ROOT / args.tax).read_text())["frames"]
    posqs = ["4", "16", "64"]
    rows = []
    tax_cols = {}
    for q in posqs:
        ck, lk = ("adaptive_prev_since", "lateral_bits_fact") if args.realistic else ("h_prev_since", "lateral_bits")
        tax_cols[q] = np.array([tax[s]["step_class_bits"][ck] + tax[s]["side_info_bits_per_point"] +
                                tax[s]["posq"][q][lk] if s in tax else np.nan for s in stems])
    table = {}
    for run in args.lattice:
        ev = json.loads((ROOT / "outputs/runs" / run / "eval_final.json").read_text())["val"]
        vs = json.loads((ROOT / "outputs/runs" / run / "voxel_segment_val.json").read_text())["posq"] if args.voxseg else None
        for q in posqs:
            rng = np.array(vs[q]["seg"]) if args.voxseg else np.array(ev[q]["per_frame"])
            table[(run, "range", q)] = rng
            table[(run, "total", q)] = rng + tax_cols[q]
    for run in args.octree:
        df = pd.read_csv(ROOT / "outputs/runs" / run / args.csv)
        df["stem"] = df.file.map(lambda f: Path(f).stem)
        for q in posqs:
            d = df[df.posq == float(q)].set_index("stem")
            table[(run, "octree", q)] = np.array([d.bpp.get(s, np.nan) for s in stems])
    ok = np.ones(len(stems), bool)
    for v in table.values():
        ok &= np.isfinite(v)
    print(f"frames with all values: {ok.sum()} of {len(stems)}")
    mean = {k: float(v[ok].mean()) for k, v in table.items()}
    print("| run | part | posQ 4 | posQ 16 | posQ 64 |")
    print("|---|---|---|---|---|")
    for run in args.lattice:
        for part in ["range", "total"]:
            print(f"| {run} | {part} | " + " | ".join(f"{mean[(run, part, q)]:.3f}" for q in posqs) + " |")
    print("| ray tax (ANA-0010) | | " + " | ".join(f"{np.nanmean(tax_cols[q][ok]):.3f}" for q in posqs) + " |")
    for run in args.octree:
        print(f"| {run} | octree | " + " | ".join(f"{mean[(run, 'octree', q)]:.3f}" for q in posqs) + " |")
    print()
    for ref in args.octree:
        r = [mean[(ref, "octree", q)] for q in posqs]
        for run in args.lattice:
            t = [mean[(run, "total", q)] for q in posqs]
            print(f"BD (same distortion) {run} total vs {ref}: {same_distortion_rate_change(r, t):+.2f}%  "
                  f"(per posQ: " + ", ".join(f"{(tt / rr - 1) * 100:+.1f}%" for tt, rr in zip(t, r)) + ")")
            for oc in args.octree:
                h = [min(mean[(run, "total", q)], mean[(oc, "octree", q)]) for q in posqs]
                print(f"   hybrid min({run}, {oc}) vs {ref}: {same_distortion_rate_change(r, h):+.2f}%")


if __name__ == "__main__":
    main()
