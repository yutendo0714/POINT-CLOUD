"""Paired comparison of lattice runs on the same evaluation frames (eval_final.json, per-frame bits per point).

For each run against the reference: the mean bits per posQ and the change (%), the share of frames where the run is
lower, a paired bootstrap 95% interval of the change of the mean (frames resampled), and the BD over the rates as the
geometric mean of the per-rate ratios of the means (every variant is lossless at the same quantisation). ADR-0018:
dev decisions use the dev runs' "val" set (08, every 10th scan, 408 frames).

  python scripts/analysis/compare_lattice_runs.py --ref EXP-0238 --runs EXP-0249
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--set", default="val")
    ap.add_argument("--file", default="eval_final.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    load = lambda r: json.load(open(ROOT / "outputs/runs" / r / a.file))[a.set]          # noqa: E731
    ref = load(a.ref)
    rng = np.random.default_rng(0)
    out = {}
    for run in a.runs:
        d = load(run)
        rates = [q for q in ref if q in d]
        res, ratios = {}, []
        print(f"\n{run} vs {a.ref} ({a.set})")
        for q in rates:
            x, y = np.asarray(ref[q]["per_frame"]), np.asarray(d[q]["per_frame"])
            assert len(x) == len(y), (q, len(x), len(y))
            ch = 100 * (y.mean() / x.mean() - 1)
            idx = rng.integers(0, len(x), (a.boot, len(x)))
            bs = 100 * (y[idx].mean(1) / x[idx].mean(1) - 1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            lower = float((y < x).mean())
            ratios.append(y.mean() / x.mean())
            res[q] = dict(ref=float(x.mean()), run=float(y.mean()), change_pct=float(ch), ci95=[float(lo), float(hi)],
                          frames_lower=lower, n=int(len(x)))
            print(f"  posQ {q:>3s}: {x.mean():.4f} -> {y.mean():.4f}  {ch:+.2f}% [{lo:+.2f}, {hi:+.2f}]  "
                  f"lower on {lower:.0%} of {len(x)} frames")
        bd = 100 * (np.exp(np.mean(np.log(ratios))) - 1)
        res["bd_pct"] = float(bd)
        print(f"  BD (geometric mean of the rate ratios): {bd:+.2f}%")
        out[run] = res
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
