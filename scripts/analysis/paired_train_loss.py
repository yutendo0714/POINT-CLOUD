"""Training-loss comparison of runs that see the same batches (same seed and data order), from their logs.

  python scripts/analysis/paired_train_loss.py --ref EXP-0141 --runs EXP-0140 EXP-0147 EXP-0150
Each "[train] step N bpp X" line is the mean loss of the last log_every steps; the table gives the relative
difference to the reference at common steps and its running mean over the last `--window` logged points.
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def curve(run: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(ROOT / "outputs/logs/exp" / f"{run}_2*.log"))):
        if "stopped" in f:
            continue
        for line in open(f, errors="ignore"):
            m = re.search(r"\[train\] step (\d+) bpp ([0-9.]+)", line)
            if m:
                out[int(m.group(1))] = float(m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--window", type=int, default=10)
    args = ap.parse_args()
    ref = curve(args.ref)
    for r in args.runs:
        c = curve(r)
        steps = sorted(s for s in set(ref) & set(c) if s > 0)
        if not steps:
            print(f"{r}: no common steps with {args.ref}")
            continue
        d = np.array([(c[s] / ref[s] - 1) * 100 for s in steps])
        w = min(args.window, len(d))
        print(f"{r} vs {args.ref}: {len(steps)} common logged steps (last {steps[-1]}); mean diff over the last {w}: "
              f"{d[-w:].mean():+.2f}% (all: {d.mean():+.2f}%)")


if __name__ == "__main__":
    main()
