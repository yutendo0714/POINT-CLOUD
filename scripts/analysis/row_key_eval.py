"""HB-170 first pass (2026-12-18): a trained lattice model's estimate with the rows-above windows placed by nominal
azimuths (as trained) and by decoded azimuths (build_context row_key="decoded"), without retraining, on dev frames
(08). The base model of the neighbours' surprise follows the main model's key (with_tiling).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/row_key_eval.py --run EXP-0213 --stride 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import UNIT, build_context, undo_motion  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import wrap_pi  # noqa: E402
from tile_temporal_dd import load  # noqa: E402
from train_lattice import frames_for, with_feedback  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0213")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 8.0, 16.0, 32.0, 64.0])
    ap.add_argument("--variants", nargs="+", default=["nominal", "decoded"],
                    help="row keys (nominal / decoded / smoothed); 'KEY+az' also takes the slots' azimuths from the "
                         "smoothed azimuths (HB-174, az_feat). Compared with the first")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, kw, fb = load(a.run)
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    rows = []
    with torch.no_grad():
        for i, f in enumerate(files):
            b = collate([frames_for([f], kw)[0]])
            qt = undo_motion(b["m"], b["p"])
            drift = float(torch.sqrt(torch.mean(wrap_pi(torch.atan2(qt[:, 1], qt[:, 0]) - (b["th0"] + UNIT * b["u"])) ** 2)))
            r = dict(file=f, drift_mrad=drift * 1e3)
            for q in a.posq:
                for v in a.variants:
                    rk, _, az = v.partition("+")
                    kq = dict(kw, row_key=rk, **({"az_feat": "smoothed"} if az else {}))
                    r[f"{v}_{q:g}"] = float(model(with_feedback(build_context(b, q, **kq), fb, b, q, kq)).double().mean())
            rows.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    v0 = a.variants[0]
    print(f"\n{a.run}, {len(rows)} frames of 08 (every {a.stride}th): row keys vs {v0}, without retraining")
    for q in a.posq:
        nom = np.array([r[f"{v0}_{q:g}"] for r in rows])
        dr = np.array([r["drift_mrad"] for r in rows])
        hi = dr > np.median(dr)
        for v in a.variants[1:]:
            dec = np.array([r[f"{v}_{q:g}"] for r in rows])
            print(f"  posQ {q:g} {v}: {nom.mean():.4f} -> {dec.mean():.4f} bit/pt ({100 * (dec.mean() / nom.mean() - 1):+.2f}%); "
                  f"frames above the median drift {100 * (dec[hi].mean() / nom[hi].mean() - 1):+.2f}%, below "
                  f"{100 * (dec[~hi].mean() / nom[~hi].mean() - 1):+.2f}%")
    out = ROOT / (a.out or f"outputs/runs/ANA-0024/row_key_eval_{a.run}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
