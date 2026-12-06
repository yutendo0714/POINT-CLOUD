"""Compare validation / evaluation results of several runs against a reference run.

Reads outputs/runs/<run>/<csv> (per-frame rows from pcc.engine.evaluate.estimate_rate: file, posq, bits,
n_points, bpp, bits_bXX...), restricted to frames present in all runs, and prints markdown tables:
  * mean bpp per posQ and the change vs the reference (%), plus the same-distortion BD-rate
    (mean log-ratio over posQ; valid because all variants are lossless at identical quantisation)
  * per-level bits-per-point change vs the reference at one posQ

  python scripts/analysis/compare_runs.py --ref EXP-0002 --runs EXP-0003 EXP-0004 --csv val_final.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.analysis.bdrate import same_distortion_rate_change  # noqa: E402


def load(run: str, csv: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "outputs" / "runs" / run / csv)
    df["run"] = run
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--csv", default="val_final.csv")
    ap.add_argument("--level-posq", type=float, default=4)
    args = ap.parse_args()
    runs = [args.ref] + [r for r in args.runs if r != args.ref]
    dfs = {r: load(r, args.csv) for r in runs}
    common = set.intersection(*[set(zip(d.file, d.posq)) for d in dfs.values()])
    for r in runs:
        d = dfs[r]
        dfs[r] = d[[(f, q) in common for f, q in zip(d.file, d.posq)]]

    posqs = sorted(dfs[args.ref].posq.unique())
    ref_bpp = dfs[args.ref].groupby("posq").bpp.mean()
    lines = ["| run | " + " | ".join(f"posQ{int(q)} bpp (Δ%)" for q in posqs) + " | BD-rate vs ref |",
             "|---|" + "---|" * (len(posqs) + 1)]
    for r in runs:
        b = dfs[r].groupby("posq").bpp.mean()
        cells = [f"{b[q]:.4f} ({100 * (b[q] / ref_bpp[q] - 1):+.2f})" for q in posqs]
        bd = same_distortion_rate_change(ref_bpp[posqs].values, b[posqs].values)
        lines.append(f"| {r} | " + " | ".join(cells) + f" | {bd:+.2f}% |")
    print(f"frames per posQ: {len(common) // len(posqs)}\n")
    print("\n".join(lines))

    q = args.level_posq
    lv_cols = sorted(c for c in dfs[args.ref].columns if c.startswith("bits_b"))
    ref = dfs[args.ref][dfs[args.ref].posq == q]
    npts = ref.n_points.sum()
    print(f"\nper-level bits per point at posQ{int(q)} (Δ vs {args.ref})\n")
    print("| level | " + " | ".join(runs) + " |")
    print("|---|" + "---|" * len(runs))
    for c in lv_cols:
        base = ref[c].sum() / npts
        if base < 1e-3:
            continue
        cells = []
        for r in runs:
            d = dfs[r][dfs[r].posq == q]
            v = d[c].sum() / d.n_points.sum()
            cells.append(f"{v:.4f}" if r == args.ref else f"{v:.4f} ({100 * (v / base - 1):+.1f}%)")
        print(f"| {c.replace('bits_', '')} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
