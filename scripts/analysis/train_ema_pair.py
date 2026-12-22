"""Paired training-loss curves of two lattice runs with the same seed and data order (2026-12-23; e.g. HB-214's
EXP-0282 against EXP-0254): at a given step both runs saw the same batches and the same posQ draws, so the logged EMA
of the training bits compares directly. A progress view only - the decision uses the final evaluation
(compare_lattice_runs.py), as the EXP document fixed beforehand.

  python scripts/analysis/train_ema_pair.py EXP-0254 EXP-0282 [--every 2000]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def curve(run: str) -> dict[int, dict[str, float]]:
    logs = sorted((ROOT / "outputs/logs/exp").glob(f"{run}_*.log"))
    assert logs, f"no training log of {run}"
    out = {}
    for line in logs[-1].read_text().splitlines():
        m = re.search(r"step (\d+) posQ \S+ bits \S+ ema (.*?) lr \S+ ([\d.]+)s/step", line)
        if m:
            out[int(m.group(1))] = {k: float(v) for k, v in re.findall(r"q(\d+):([\d.]+)", m.group(2))}
            out[int(m.group(1))]["s_step"] = float(m.group(3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=2000)
    a = ap.parse_args()
    A, B = curve(a.ref), curve(a.run)
    common = sorted(set(A) & set(B))
    if not common:
        print("no common steps")
        return
    print(f"{a.run} against {a.ref}: training EMA bits at the same steps (same batches), last common step {common[-1]}")
    for st in [s for s in common if s % a.every == 0] + ([common[-1]] if common[-1] % a.every else []):
        print(f"  step {st:6d} " + "  ".join(f"q{k} {A[st][k]:.3f} -> {B[st][k]:.3f} ({B[st][k] / A[st][k] - 1:+.2%})"
                                           for k in ("4", "16", "64")) +
              f"   s/step {A[st]['s_step']:.3f} / {B[st]['s_step']:.3f}")


if __name__ == "__main__":
    main()
