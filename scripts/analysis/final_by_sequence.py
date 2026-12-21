"""The round-1220 systems per sequence / drive (2026-12-21, ANA-0026; the final confirmation's numbers broken down, no
selection follows): from the per-frame choice of final_tables.py --hybrid --hyb-exact --dump-choice (each frame's
system estimate) and the official baselines' per-frame real bitstreams / estimates, the geometric mean over the five
rates of the bpp ratios per sequence (test 11-21) and per drive (KITTI-360).

  python scripts/analysis/final_by_sequence.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from final_tables import RATES, SETS, STEPS_1220, rows_by_key  # noqa: E402

CHOICE = ROOT / "outputs/runs/ANA-0026/choice_1220_v2.json"
NAMES = {"EXP-0257": "F1", "EXP-0258": "F2", "EXP-0259": "F3", "EXP-0260": "F4"}


def main():
    ch = json.loads(CHOICE.read_text())
    out = {}
    for sname in ("test", "kitti360"):
        S = SETS[sname]
        n = {k: r for k, r in ((f"{Path(r['file']).parts[-3]}/{Path(r['file']).stem}", r["n"])
                               for r in json.loads((ROOT / STEPS_1220[sname]).read_text()))}
        base = {nm: rows_by_key(S[k]) for nm, k in (("ELiC", "elic"), ("AnyPcc", "anypcc"))}
        print(f"\n== {sname}: per sequence, the system + hybrid against the official baselines (5-rate geometric mean)")
        out[sname] = {}
        for run, cn in NAMES.items():
            c = ch[run][sname]
            frames = sorted(c[str(RATES[0])])
            by = defaultdict(list)
            for f in frames:
                by[f.split("/")[0]].append(f)
            res = {}
            for sq, fs in sorted(by.items()):
                r_ = {}
                for nm, d in base.items():
                    logs = []
                    for q in RATES:
                        sysm = np.mean([c[str(q)][f]["est_bpp"] + 1.0 / n[f] for f in fs])
                        bm = np.mean([d[(f, float(q))] for f in fs])
                        logs.append(math.log(sysm / bm))
                    r_[nm] = 100 * (math.exp(np.mean(logs)) - 1)
                res[sq] = dict(frames=len(fs), **r_)
            out[sname][cn] = res
            print(f"{cn}: " + "  ".join(f"{sq}({v['frames']}) {v['ELiC']:+.1f}/{v['AnyPcc']:+.1f}" for sq, v in res.items()))
            e = np.array([v["ELiC"] for v in res.values()])
            ap = np.array([v["AnyPcc"] for v in res.values()])
            print(f"     ELiC: {e.min():+.1f} .. {e.max():+.1f}%, AnyPcc: {ap.min():+.1f} .. {ap.max():+.1f}% "
                  f"({len(res)} {'sequences' if sname == 'test' else 'drives'})")
    (ROOT / "outputs/runs/ANA-0026/final_by_sequence.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
