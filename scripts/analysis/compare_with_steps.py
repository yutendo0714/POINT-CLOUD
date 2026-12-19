"""Compare two lattice runs on their totals: the model's estimate (range + lateral, eval_<tag>.json per frame) + the
step classes and the header as the real encoder writes them (spindle_protocol.step_bits), each run with its own step
units (HB-192, 2026-12-19: with the emitter offsets the units come from the firing azimuths, so the step stream differs
between the two runs and compare_lattice_runs.py, which compares the model's estimates only, would miss it).

Frames: 08 every 10th scan (the dev evaluation, 408). BD = the geometric mean over the rates of the ratio of the mean
totals; per rate also the share of frames whose total is lower.

  python scripts/analysis/compare_with_steps.py --ref EXP-0238 --run EXP-0253 --run-h-off 0.026 \
      --out outputs/runs/EXP-0253/compare_0238_steps.json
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
from pcc.data import lidar  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402

RATES = ["4", "8", "16", "32", "64"]
CACHE = ROOT / "outputs/runs/ANA-HB192"


def steps(files: list[str], h_off: float) -> dict:
    """{file: (step + header bits, points)} with units from the observed (h_off 0) or the firing azimuths, cached."""
    path = CACHE / f"steps_s10_h{h_off:g}.json"
    if path.exists():
        res = json.loads(path.read_text())
        if all(f in res for f in files):
            return res
    from spindle_protocol import step_bits
    ds = LatticeFrames(files, h_off=h_off)
    res = {}
    for i, f in enumerate(files):
        b = collate([ds[i]])
        sb, hb, _ = step_bits(b)
        res[f] = (float(sb + hb), int(len(b["p"])))
        if i % 50 == 0:
            print(f"  steps h_off {h_off:g}: {i} / {len(files)}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="EXP-0238")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref-tag", default="final")
    ap.add_argument("--run-tag", default="final")
    ap.add_argument("--ref-h-off", type=float, default=0.0)
    ap.add_argument("--run-h-off", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 10)]
    ref = json.loads((ROOT / f"outputs/runs/{a.ref}/eval_{a.ref_tag}.json").read_text())["val"]
    run = json.loads((ROOT / f"outputs/runs/{a.run}/eval_{a.run_tag}.json").read_text())["val"]
    assert len(ref["4"]["per_frame"]) == len(files) == len(run["4"]["per_frame"]), "both runs: 08 every 10th scan"
    s0, s1 = steps(files, a.ref_h_off), steps(files, a.run_h_off)
    st0 = np.array([s0[f][0] / s0[f][1] for f in files])
    st1 = np.array([s1[f][0] / s1[f][1] for f in files])
    res = dict(ref=a.ref, run=a.run, frames=len(files), steps_ref=float(st0.mean()), steps_run=float(st1.mean()),
               rates={})
    print(f"{a.run} against {a.ref}, 08 every 10th ({len(files)} frames), model estimate + real steps and header")
    print(f"  steps + header: {st0.mean():.4f} -> {st1.mean():.4f} bpp ({100 * (st1.mean() / st0.mean() - 1):+.1f}%)")
    logs = []
    for q in RATES:
        m0, m1 = np.array(ref[q]["per_frame"]), np.array(run[q]["per_frame"])
        t0, t1 = m0 + st0, m1 + st1
        r = float(t1.mean() / t0.mean())
        logs.append(np.log(r))
        res["rates"][q] = dict(model_ref=float(m0.mean()), model_run=float(m1.mean()), total_ref=float(t0.mean()),
                               total_run=float(t1.mean()), change=r - 1, frames_lower=float((t1 < t0).mean()),
                               model_change=float(m1.mean() / m0.mean() - 1))
        print(f"  posQ {q:>2}: model {m0.mean():.4f} -> {m1.mean():.4f} ({100 * (m1.mean() / m0.mean() - 1):+.2f}%), "
              f"total {t0.mean():.4f} -> {t1.mean():.4f} ({100 * (r - 1):+.2f}%, lower on {(t1 < t0).mean():.0%})")
    res["bd"] = float(np.exp(np.mean(logs)) - 1)
    print(f"  BD (geometric mean of the rate ratios): {100 * res['bd']:+.2f}%")
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
