"""What the sector starts lose (ANA-0024 section 4.3, HB-169 first pass). With the previous scan the tiles' remaining
cost is 45-67% at the sector starts (the first 3 returns of each (laser, sector) chain, 1.1% of the points), and the
previous scan recovers only 3-5% of it there. Per point of dev frames (08), intra 0213 (no tiles) against 0217 (8
sectors + 8 bands), outside the band-head lasers, by the position in the sector chain (1st, 2nd, 3rd, 4th-8th, later):
  - the extra range and lateral bits of the tiles (model estimate, last_parts);
  - the azimuth error of the predicted ray (th_err, mrad) under each model;
and for the first return of each chain, whether the slow azimuth drift is shared with the laser above (HB-139 found
the fast jitter after the Kalman filter is not): the true deviation from the nominal azimuth (side information) of the
target, and the decoded deviation of the nearest return of the laser above in nominal azimuth - the error of the
nominal prediction (what the codec uses at a chain start) against the nominal + the row above's deviation.

  nice -n 19 env OMP_NUM_THREADS=2 python scripts/analysis/sector_start_firstpass.py --n 12
"""
from __future__ import annotations

import argparse
import json
import math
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
from pcc.lattice.model import OFF_MM, wrap_pi  # noqa: E402
from tile_temporal_dd import HEADS, load  # noqa: E402
from train_lattice import frames_for, with_feedback  # noqa: E402

POS = ["1st", "2nd", "3rd", "4-8th", "later"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0024/sector_start_firstpass.json")
    a = ap.parse_args()
    models = {"full": load("EXP-0213"), "tiles": load("EXP-0217")}
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 350)][: a.n]
    acc = {f"{q:g}": {p: dict(n=0, d_range=0.0, d_lat=0.0, err_full=[], err_tiles=[], rng=[]) for p in POS} for q in a.posq}
    drift = {f"{q:g}": dict(dev=[], dev_above=[], err_chain=[], rng=[]) for q in a.posq}
    with torch.no_grad():
        for i, f in enumerate(files):
            pos = None
            for q in a.posq:
                out = {}
                for k, (model, kw, fb) in models.items():
                    b = collate([frames_for([f], kw)[0]])
                    ctx = with_feedback(build_context(b, q, **kw), fb, b, q, kw)
                    model(ctx)
                    rb, lb = (x.double().numpy() for x in model.last_parts)
                    out[k] = (rb, lb, ctx["th_err"].double().numpy())
                laser = b["laser"].numpy()
                nom_t = b["th0"] + UNIT * b["u"]
                nom = nom_t.numpy()
                if pos is None:                     # position in the (laser, sector) chain (8 sectors as 0217)
                    sec = np.clip(np.floor(8 * np.mod(nom - math.pi, 2 * math.pi) / (2 * math.pi)), 0, 7).astype(int)
                    pos = np.full(len(laser), 4)
                    for k_ in np.unique(laser):
                        idx = np.where(laser == k_)[0]
                        for s_ in range(8):
                            ch = idx[sec[idx] == s_]
                            for j_, v in enumerate((0, 1, 2)):
                                if len(ch) > j_:
                                    pos[ch[j_]] = v
                            pos[ch[3:8]] = 3
                    pos[np.isin(laser, HEADS)] = -1
                    qt = undo_motion(b["m"], b["p"])
                    dev_true = wrap_pi(torch.atan2(qt[:, 1], qt[:, 0]) - nom_t).numpy()
                    rng = qt.norm(dim=1).numpy()
                cen = (torch.round((b["p"] * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0
                qd = undo_motion(b["m"], cen)
                dev_dec = wrap_pi(torch.atan2(qd[:, 1], qd[:, 0]) - nom_t).numpy()
                key = f"{q:g}"
                for p_, name in enumerate(POS):
                    m = pos == p_
                    e = acc[key][name]
                    e["n"] += int(m.sum())
                    e["d_range"] += float((out["tiles"][0] - out["full"][0])[m].sum())
                    e["d_lat"] += float((out["tiles"][1] - out["full"][1])[m].sum())
                    e["err_full"] += np.abs(out["full"][2][m]).tolist()
                    e["err_tiles"] += np.abs(out["tiles"][2][m]).tolist()
                    e["rng"] += rng[m].tolist()
                # the first return of each chain: the row above's decoded deviation at the nearest nominal azimuth
                for j in np.where(pos == 0)[0]:
                    k_ = laser[j]
                    up = np.where(laser == k_ - 1)[0]
                    if not len(up):
                        continue
                    near = up[np.argsort(np.abs(wrap_pi(torch.from_numpy(nom[up] - nom[j])).numpy()))[:3]]
                    d = drift[key]
                    d["dev"].append(float(dev_true[j]))
                    d["dev_above"].append(float(np.median(dev_dec[near])))
                    d["err_chain"].append(float(out["full"][2][j]))
                    d["rng"].append(float(rng[j]))
            print(f"[{i + 1}/{len(files)}] {Path(f).stem}", flush=True)
    res = {}
    print("\nthe tiles' extra bits (0217 - 0213) by the position in the sector chain (band-head lasers excluded)")
    for q in a.posq:
        key = f"{q:g}"
        res[key] = {}
        print(f"posQ {key}")
        for name in POS:
            e = acc[key][name]
            if not e["n"]:
                continue
            ef, et, r = np.array(e["err_full"]), np.array(e["err_tiles"]), np.array(e["rng"])
            row = dict(n=e["n"], d_range=e["d_range"] / e["n"], d_lat=e["d_lat"] / e["n"],
                       az_err_full_mrad=float(np.sqrt(np.mean(ef ** 2)) * 1e3),
                       az_err_tiles_mrad=float(np.sqrt(np.mean(et ** 2)) * 1e3),
                       lat_vox_full=float(np.median(ef * r * 1000.0 / q)), lat_vox_tiles=float(np.median(et * r * 1000.0 / q)))
            res[key][name] = row
            print(f"  {name:6s} n {e['n']:7d}: +range {row['d_range']:+.3f}  +lateral {row['d_lat']:+.3f} bit/pt; "
                  f"azimuth error rms {row['az_err_full_mrad']:.3f} -> {row['az_err_tiles_mrad']:.3f} mrad, "
                  f"median lateral offset {row['lat_vox_full']:.2f} -> {row['lat_vox_tiles']:.2f} voxels")
        d = drift[key]
        dev, dab, ec = np.array(d["dev"]), np.array(d["dev_above"]), np.array(d["err_chain"])
        rms = lambda v: float(np.sqrt(np.mean(v ** 2)) * 1e3)
        res[key]["drift"] = dict(n=len(dev), nominal_mrad=rms(dev), nominal_plus_above_mrad=rms(dev - dab),
                                 chain_mrad=rms(ec), corr=float(np.corrcoef(dev, dab)[0, 1]) if len(dev) > 2 else None)
        print(f"  chain starts n {len(dev)}: azimuth error rms - nominal {rms(dev):.3f}, nominal + the row above's "
              f"deviation {rms(dev - dab):.3f}, the full chain (0213) {rms(ec):.3f} mrad; corr(dev, above) "
              f"{res[key]['drift']['corr']:.3f}")
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
