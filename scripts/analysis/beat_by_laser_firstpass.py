"""HB-190 first pass (2026-12-19): drop the beat only on the low lasers, chosen by elevation (decodable, no interleaving).

HB-138 coded every laser's steps in firings (1- and 2-unit steps = the next firing): the step classes fall from ~0.43 to
~0.19 bpp, but the azimuth is then known only to +-0.5 unit (0.8 mrad) and the lateral bits rise most for far points
(0.8 mrad x range against the voxel). HB-171 wanted the precision to follow the range, which needs the step stream
interleaved with the geometry. The lasers' elevations are side information, and a low laser hits the ground near the
car (sensor 1.73 m up: -10 deg -> 9.8 m, -15 deg -> 6.5 m): keeping the beat on the lasers above a split K0 and coding
the lasers from K0 down in firings keeps the step stream a pre-pass. Per point, the model's bits (range + lateral) come
from the all-units or the all-firings evaluation by its own laser (a point's own ray depends on its laser's units; its
neighbours' decoded positions do not; only the neighbours' geo surprise differs - an approximation), and the step
classes are coded exactly for each split (LAT2 / LAT3, the smaller, for the lasers above K0 in units; LAT2's coder for
the ones below in firings). No retraining: the model never saw firing units (a lower bound on a retrained model).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/beat_by_laser_firstpass.py --n 12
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
from firing_units_firstpass import firing_batch  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from tile_temporal_dd import load  # noqa: E402
from train_lattice import frames_for, with_feedback, with_messages  # noqa: E402

SPLITS = [64, 56, 48, 44, 40, 36, 32, 24, 16, 0]


def steps_split(u_list, f_list, counts, th0k, K0) -> float:
    """Step bits: lasers < K0 in units (min of LAT2 / LAT3), lasers >= K0 in firings (LAT2's coder)."""
    b = 0.0
    if K0 > 0:
        e2, e3 = codec.Enc(), codec.Enc()
        codec.code_steps(e2, u_list[:K0], counts[:K0])
        codec.code_steps_xl(e3, u_list[:K0], counts[:K0],
                            codec.start_units(codec.quant_side(th0k[:K0], np.zeros(K0), np.zeros(K0))[0]))
        b += min(e2.bits["steps"], e3.bits["steps"])
    if K0 < len(counts):
        e4 = codec.Enc()
        codec.code_steps(e4, f_list[K0:], counts[K0:])
        b += e4.bits["steps"]
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 32.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0024/beat_by_laser_firstpass.json")
    a = ap.parse_args()
    model, kw, fb = load(a.run)
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 1)]
    files = files[:: max(1, len(files) // a.n)][: a.n]
    steps = {K0: 0.0 for K0 in SPLITS}
    per = {f"{q:g}": dict(u=[], f=[], lat_u=[], lat_f=[]) for q in a.posq}
    lasers, ranges = [], []
    with torch.no_grad():
        for i, f in enumerate(files):
            b = collate([frames_for([f], kw)[0]])
            b2, u_list, f_list = firing_batch(b)
            counts = [len(x) for x in u_list]
            th0 = b["th0"].numpy()
            laser = b["laser"].numpy()
            th0k = np.array([th0[laser == k][0] if (laser == k).any() else 0.0 for k in range(len(counts))])
            for K0 in SPLITS:
                steps[K0] += steps_split(u_list, f_list, counts, th0k, K0)
            lasers.append(laser)
            ranges.append(np.linalg.norm(b["p"].numpy(), axis=1))
            for q in a.posq:
                e = per[f"{q:g}"]
                for tag, bb in (("u", b), ("f", b2)):
                    bits = model(with_messages(with_feedback(build_context(bb, q, **kw), fb, bb, q, kw), model))
                    e[tag].append(bits.double().numpy())
                    e[f"lat_{tag}"].append(model.last_parts[1].double().numpy())
            print(f"[{i + 1}/{len(files)}] {Path(f).stem}", flush=True)
    laser, rng = np.concatenate(lasers), np.concatenate(ranges)
    N = len(laser)
    res = dict(frames=len(files), points=int(N), steps_bpp={str(k): v / N for k, v in steps.items()}, rates={})
    print(f"\n{a.run}, {len(files)} frames of 08, no retraining. Step classes (bpp) by split K0 (lasers >= K0 in firings): "
          + ", ".join(f"{k}: {v / N:.4f}" for k, v in steps.items()))
    for q in a.posq:
        e = per[f"{q:g}"]
        bu, bf = np.concatenate(e["u"]), np.concatenate(e["f"])
        lu, lf = np.concatenate(e["lat_u"]), np.concatenate(e["lat_f"])
        base = bu.mean() + steps[64] / N
        rows = {}
        print(f"  posQ {q:g}: all units {base:.4f} bpp (model {bu.mean():.4f} + steps {steps[64] / N:.4f})")
        for K0 in SPLITS:
            low = laser >= K0
            model_b = np.where(low, bf, bu).mean()
            tot = model_b + steps[K0] / N
            rows[str(K0)] = dict(total=float(tot), model=float(model_b), steps=float(steps[K0] / N),
                                 lateral_low_units=float(lu[low].mean()) if low.any() else None,
                                 lateral_low_firings=float(lf[low].mean()) if low.any() else None,
                                 share_low=float(low.mean()), median_range_low=float(np.median(rng[low])) if low.any()
                                 else None, change=float(tot / base - 1))
            ll = (f"lateral of the low lasers {lu[low].mean():.3f} -> {lf[low].mean():.3f}, median range "
                  f"{np.median(rng[low]):5.1f} m" if low.any() else "")
            print(f"    K0 {K0:2d} ({low.mean():5.1%} of points in firings): {tot:.4f} ({100 * (tot / base - 1):+.2f}%)  "
                  f"steps {steps[K0] / N:.4f}  {ll}")
        res["rates"][f"{q:g}"] = rows
        # by laser band: the model's increase in firings against the band's share of the step saving
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
