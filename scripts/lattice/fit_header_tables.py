"""HB-194 (2026-12-19): fit the compact header's sensor tables (codec.HDR_TABLES) on training sequences only.

Per table: the medians of the per-laser int16 codes (th0_k - th0_0 wrapped, a_k, c_k) and the Exp-Golomb order of each
field's residual (n_k - n_{k-1} too) that minimises the mean code length on the same frames. Frames whose laser split
does not give the table's K, or whose cone codes are scaled (side_scales > 0), are left out of the fit (the encoder
sends such fields raw when that is shorter).

  python scripts/lattice/fit_header_tables.py --which kitti     # kitti_hdl64_h0 / kitti_hdl64_h026 (00-07, 09, 10)
  python scripts/lattice/fit_header_tables.py --which nusc      # nusc_hdl32 (nuScenes train keyframes)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.codec import _wrap_i16, eg_len, quant_side, side_scales  # noqa: E402

OUT = ROOT / "src/pcc/lattice/header_tables"


def codes(d: dict, K: int):
    laser = d["laser"].numpy()
    if int(laser.max()) + 1 != K:
        return None
    idx = [np.where(laser == k)[0] for k in range(K)]
    if any(len(ix) == 0 for ix in idx):
        return None
    th0 = np.array([d["th0"].numpy()[ix[0]] for ix in idx])
    a = np.array([d["a"].numpy()[ix[0]] for ix in idx])
    c = np.array([d["c"].numpy()[ix[0]] for ix in idx])
    ka, kc = side_scales(a, c)
    if ka or kc:
        return None
    t, qa, qc = quant_side(th0, a, c, ka, kc)
    return dict(th=[int(x) for x in t], a=[int(x) for x in qa], c=[int(x) for x in qc],
                n=[int(len(ix)) for ix in idx])


def fit(F: list[dict], K: int, name: str, src: str) -> dict:
    med_dth0 = np.median([[_wrap_i16(f["th"][k] - f["th"][0]) for k in range(1, K)] for f in F], 0).round().astype(int)
    med_a = np.median([f["a"] for f in F], 0).round().astype(int)
    med_c = np.median([f["c"] for f in F], 0).round().astype(int)
    res = {"n": [f["n"][k] - f["n"][k - 1] for f in F for k in range(1, K)],
           "th": [_wrap_i16(f["th"][k] - f["th"][0]) - int(med_dth0[k - 1]) for f in F for k in range(1, K)],
           "a": [f["a"][k] - int(med_a[k]) for f in F for k in range(K)],
           "c": [f["c"][k] - int(med_c[k]) for f in F for k in range(K)]}
    T = dict(name=name, K=K, fit_frames=len(F), source=src,
             med_dth0=[int(x) for x in med_dth0], med_a=[int(x) for x in med_a], med_c=[int(x) for x in med_c])
    for fld, r in res.items():
        cost = [float(np.mean([eg_len(v, k) for v in r])) for k in range(16)]
        k = int(np.argmin(cost))
        T[f"k_{fld}"] = k
        print(f"{name}: {fld} Exp-Golomb order {k}, {cost[k]:.2f} bits per value (raw 16)")
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["kitti", "nusc"], required=True)
    ap.add_argument("--stride", type=int, default=50)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.which == "kitti":
        from pcc.data import lidar
        from pcc.lattice.data import LatticeFrames
        seqs = ["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"]
        files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", seqs, a.stride)]
        for h, name in ((0.0, "kitti_hdl64_h0"), (0.026, "kitti_hdl64_h026")):
            ds = LatticeFrames(files, h_off=h)
            F = [x for x in (codes(ds[i], 64) for i in range(len(files))) if x is not None]
            T = fit(F, 64, name, f"SemanticKITTI 00-07, 09, 10 every {a.stride}th scan, h_off {h:g}")
            (OUT / f"{name}.json").write_text(json.dumps(T))
    else:
        from pcc.data import nuscenes
        from pcc.lattice.data_nuscenes import NuScenesLatticeFrames
        files = nuscenes.split_files(ROOT / "data/nuscenes", "train", True, a.stride)
        ds = NuScenesLatticeFrames(files)
        F = [x for x in (codes(ds[i], 32) for i in range(len(files))) if x is not None]
        T = fit(F, 32, "nusc_hdl32", f"nuScenes train keyframes every {a.stride}th")
        (OUT / "nusc_hdl32.json").write_text(json.dumps(T))


if __name__ == "__main__":
    main()
