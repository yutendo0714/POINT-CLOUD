"""HB-192 (2026-12-19): the lattice with the lasers' horizontal emitter offsets (KITTI HDL-64E, +-2.6 cm) against
today's rays from the sensor axis, on the same dev frames (08, every --stride-th), no retraining (0238).

Per frame and rate: the model's estimate (range + lateral; eval_final.json of the run for the baseline, read at the
same frames from its every-10th list; eval_<tag>.json for the offsets) + the step classes and the header as the real
encoder writes them (spindle_protocol.step_bits) on u from the observed azimuths (today) or the firing azimuths.

  python scripts/analysis/hoff_steps_table.py --stride 100 --tag hoff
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


def steps(files, h_off, path: Path):
    if path.exists():
        return json.loads(path.read_text())
    from spindle_protocol import step_bits
    ds = LatticeFrames(files, h_off=h_off)
    res = {}
    for i, f in enumerate(files):
        b = collate([ds[i]])
        sb, hb, kind = step_bits(b)
        res[f] = (float(sb + hb), int(len(b["p"])), kind)
    path.write_text(json.dumps(res))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--tag", default="hoff")
    ap.add_argument("--h-off", type=float, default=0.026)
    a = ap.parse_args()
    out = ROOT / "outputs/runs/ANA-HB192"
    out.mkdir(parents=True, exist_ok=True)
    all10 = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 10)][:200 * 1000]
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    pos = {f: i for i, f in enumerate(all10)}
    s0 = steps(files, 0.0, out / f"steps_s{a.stride}_base.json")
    s1 = steps(files, a.h_off, out / f"steps_s{a.stride}_h{a.h_off:g}.json")
    if a.steps_only if hasattr(a, "steps_only") else False:
        return
    base = json.loads((ROOT / f"outputs/runs/{a.run}/eval_final.json").read_text())["val"]
    new = json.loads((ROOT / f"outputs/runs/{a.run}/eval_{a.tag}.json").read_text())["val"]
    res = {}
    print(f"{a.run} without retraining, 08 every {a.stride}th ({len(files)} frames): today's rays vs emitter offsets "
          f"(+-{100 * a.h_off:g} cm)")
    st0 = np.array([s0[f][0] / s0[f][1] for f in files])
    st1 = np.array([s1[f][0] / s1[f][1] for f in files])
    print(f"  step classes + header: {st0.mean():.4f} -> {st1.mean():.4f} bpp ({100 * (st1.mean() / st0.mean() - 1):+.1f}%)")
    for q in RATES:
        m0 = np.array([base[q]["per_frame"][pos[f]] for f in files])
        m1 = np.array(new[q]["per_frame"])
        assert len(m1) == len(files)
        t0, t1 = m0 + st0, m1 + st1
        res[q] = dict(model_base=float(m0.mean()), model_new=float(m1.mean()), steps_base=float(st0.mean()),
                      steps_new=float(st1.mean()), total_base=float(t0.mean()), total_new=float(t1.mean()),
                      change=float(t1.mean() / t0.mean() - 1), frames_lower=float((t1 < t0).mean()))
        print(f"  posQ {q:>2}: model {m0.mean():.4f} -> {m1.mean():.4f} ({100 * (m1.mean() / m0.mean() - 1):+.2f}%), "
              f"total {t0.mean():.4f} -> {t1.mean():.4f} ({100 * (t1.mean() / t0.mean() - 1):+.2f}%, lower on "
              f"{(t1 < t0).mean():.0%})")
    (out / f"table_{a.run}_{a.tag}_s{a.stride}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
