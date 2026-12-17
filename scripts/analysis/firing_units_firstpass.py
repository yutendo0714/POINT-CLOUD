"""HB-138 first pass (2026-12-18): KITTI's step classes in firings instead of 0.09-deg units at coarse rates.

The step classes (side information, ~0.43 bpp at every rate) say which 0.09-deg slots returned. The true azimuths sit
on that grid (steps of 1 and 2 units, |fraction| median 0.02-0.04 units), and the 1-vs-2 pattern (the beat) is 56% of
the step cost: coding only the firing structure (1- and 2-unit steps = the next firing, longer steps = gaps) costs
~0.19 instead of ~0.43 bpp. Without the beat the decoder knows each return's azimuth only to +-0.5 unit (0.8 mrad;
1.6 cm at 20 m) - below a 32 / 64 mm voxel for most points. Here a trained lattice model (default 0223 with the
rows-above windows by decoded azimuths, HB-170; no retraining, so a lower bound on what a model trained this way
would do) is evaluated on the same frames with u in firings and the firing angle (the frame's mean advance per firing,
side information: one float) as the unit - the representation the nuScenes stream already uses (LATN) - and the
totals (model range + lateral + step classes) are compared per rate.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/firing_units_firstpass.py --n 12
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
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import UNIT, build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from tile_temporal_dd import load  # noqa: E402
from train_lattice import frames_for, with_feedback  # noqa: E402

PERIOD = 1.845          # 0.09-deg units per firing (KITTI HDL-64E, 08: mean step 1.845-1.856)


def firing_batch(b: dict) -> tuple[dict, list[np.ndarray], list[np.ndarray]]:
    """b with u in firings (1- and 2-unit steps = 1 firing, a longer step n = round(n / PERIOD) firings) and the
    frame's mean advance per firing as the unit; also the unit and firing sequences per laser (for the step coders)."""
    laser, u = b["laser"].numpy(), b["u"].numpy().astype(np.int64)
    K = int(laser.max()) + 1
    uf = np.zeros(len(u))
    u_list, f_list = [], []
    adv, fir = 0.0, 0.0
    for k in range(K):
        ix = np.where(laser == k)[0]
        uk = u[ix]
        n = np.diff(uk)
        fk = np.r_[0, np.cumsum(np.maximum(1, np.round(n / PERIOD)))].astype(np.int64)
        uf[ix] = fk
        u_list.append(uk)
        f_list.append(fk)
        if len(ix) > 1:
            adv += float(uk[-1]) * UNIT
            fir += float(fk[-1])
    unit_f = float(np.float32(adv / max(fir, 1.0)))          # side information: one float32 per frame
    b2 = dict(b)
    b2["u"] = torch.from_numpy(uf)
    b2["unit"] = torch.full((len(u),), unit_f, dtype=torch.float64)
    return b2, u_list, f_list


def step_bits(u_list, counts, th0k, xl: bool) -> float:
    e2, e3 = codec.Enc(), codec.Enc()
    codec.code_steps(e2, u_list, counts)
    if not xl:
        return e2.bits["steps"]
    codec.code_steps_xl(e3, u_list, counts, codec.start_units(codec.quant_side(th0k, np.zeros(len(counts)),
                                                                              np.zeros(len(counts)))[0]))
    return min(e2.bits["steps"], e3.bits["steps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0223")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 32.0, 64.0])
    ap.add_argument("--row-key", default="decoded")
    ap.add_argument("--out", default="outputs/runs/ANA-0024/firing_units_firstpass.json")
    a = ap.parse_args()
    model, kw, fb = load(a.run)
    kw = dict(kw, row_key=a.row_key)
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 1)]
    files = files[:: max(1, len(files) // a.n)][: a.n]
    acc = {f"{q:g}": dict(n=0, model_u=0.0, model_f=0.0, lat_u=0.0, lat_f=0.0) for q in a.posq}
    steps_u = steps_f = 0.0
    n_all = 0
    with torch.no_grad():
        for i, f in enumerate(files):
            b = collate([frames_for([f], kw)[0]])
            b2, u_list, f_list = firing_batch(b)
            counts = [len(x) for x in u_list]
            th0 = b["th0"].numpy()
            laser = b["laser"].numpy()
            th0k = np.array([th0[laser == k][0] if (laser == k).any() else 0.0 for k in range(len(counts))])
            steps_u += step_bits(u_list, counts, th0k, True)
            steps_f += step_bits(f_list, counts, th0k, False)
            n_all += len(laser)
            for q in a.posq:
                e = acc[f"{q:g}"]
                for tag, bb in (("u", b), ("f", b2)):
                    bits = model(with_feedback(build_context(bb, q, **kw), fb, bb, q, kw)).double()
                    e[f"model_{tag}"] += float(bits.sum())
                    e[f"lat_{tag}"] += float(model.last_parts[1].double().sum())
                e["n"] += len(laser)
            print(f"[{i + 1}/{len(files)}] {Path(f).stem}", flush=True)
    res = dict(steps_units_bpp=steps_u / n_all, steps_firings_bpp=steps_f / n_all, rates={})
    print(f"\n{a.run} (row keys {a.row_key}, no retraining), {len(files)} frames of 08")
    print(f"step classes: units (LAT2 / LAT3, the smaller) {steps_u / n_all:.4f} bpp, firings (LAT2's coder) "
          f"{steps_f / n_all:.4f} bpp")
    for q in a.posq:
        e = acc[f"{q:g}"]
        mu, mf = e["model_u"] / e["n"], e["model_f"] / e["n"]
        tu, tf = mu + steps_u / n_all, mf + steps_f / n_all
        res["rates"][f"{q:g}"] = dict(model_units=mu, model_firings=mf, lateral_units=e["lat_u"] / e["n"],
                                      lateral_firings=e["lat_f"] / e["n"], total_units=tu, total_firings=tf)
        print(f"  posQ {q:g}: model {mu:.4f} -> {mf:.4f} (lateral {e['lat_u'] / e['n']:.4f} -> {e['lat_f'] / e['n']:.4f}); "
              f"total with the step classes {tu:.4f} -> {tf:.4f} bpp ({100 * (tf / tu - 1):+.2f}%)")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
