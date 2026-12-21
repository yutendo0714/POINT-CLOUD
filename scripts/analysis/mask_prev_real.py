"""HB-208 (2026-12-21): the real coder's return-mask bytes on nuScenes val keyframes, LATN (intra masks) against LATM
(the previous sweep's masks as context, codec.code_steps_mask prev=), every --stride-th keyframe. Only the mask part is
coded (the geometry does not depend on it), with the encoder's own f0 / u; each LATM stream is decoded back and
compared. Reported per input point (bpp), as the 0205 real-byte records' steps_bpp.

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/mask_prev_real.py --stride 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import nuscenes  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.data_nuscenes import NuScenesLatticeFrames, previous_masks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--back", default="sweep", help="sweep: the previous sweep (0.05 s); keyframe: the previous keyframe (2 Hz)")
    ap.add_argument("--out", default="outputs/runs/ANA-HB208/mask_prev_real_val.json")
    a = ap.parse_args()
    root = ROOT / ("data/nuscenes_test" if a.split == "test" else "data/nuscenes")
    files = nuscenes.split_files(root, a.split, True, a.stride)
    rows = []
    for fi, f in enumerate(files):
        d = {k: v.numpy() for k, v in NuScenesLatticeFrames([f])[0].items()}
        laser = d["laser"]
        K = int(laser.max()) + 1
        idx = [np.where(laser == k)[0] for k in range(K)]
        th0 = np.array([d["th0"][ix[0]] if len(ix) else 0.0 for ix in idx])
        unit = float(np.float32(d["unit"][0]))
        f0 = codec.mask_offsets(codec.quant_side(th0, th0 * 0, th0 * 0)[0].astype(np.float64) * codec.Q_TH0, unit)
        ul = [d["u"][ix].astype(np.int64) for ix in idx]
        cn = [len(u) for u in ul]
        n = len(laser)
        e0 = codec.Enc()
        codec.code_steps_mask(e0, ul, cn, f0)
        b0 = e0.finish()
        pm = previous_masks(f, a.back)
        r = dict(frame=Path(f).name, n=n, first=pm is None, latn_bpp=8.0 * len(b0) / n)
        if pm is not None:
            e1 = codec.Enc()
            codec.code_steps_mask(e1, ul, cn, f0, pm)
            b1 = e1.finish()
            back = codec.code_steps_mask(codec.Dec(b1), None, cn, f0, pm)
            r.update(latm_bpp=8.0 * len(b1) / n, decoded=all(np.array_equal(x, y) for x, y in zip(ul, back)))
        else:
            r.update(latm_bpp=r["latn_bpp"], decoded=None)       # a scene's first sweep: LATN
        rows.append(r)
        if fi % 25 == 0:
            m0 = np.mean([x["latn_bpp"] for x in rows])
            m1 = np.mean([x["latm_bpp"] for x in rows])
            print(fi, f"LATN {m0:.4f} LATM {m1:.4f} ({100 * (m1 / m0 - 1):+.1f}%)", flush=True)
    N = sum(x["n"] for x in rows)
    t0 = sum(x["latn_bpp"] * x["n"] for x in rows) / N
    t1 = sum(x["latm_bpp"] * x["n"] for x in rows) / N
    dec = [x["decoded"] for x in rows if x["decoded"] is not None]
    lower = sum(x["latm_bpp"] < x["latn_bpp"] for x in rows)
    print(f"{len(rows)} frames ({sum(x['first'] for x in rows)} without a previous sweep): mask LATN {t0:.4f} bpp, "
          f"LATM {t1:.4f} bpp ({100 * (t1 / t0 - 1):+.1f}%, {t1 - t0:+.4f} bpp), lower on {lower}; decoded "
          f"{sum(dec)}/{len(dec)}")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(split=a.split, stride=a.stride, back=a.back, latn_bpp=t0, latm_bpp=t1, rows=rows),
                              indent=1))


if __name__ == "__main__":
    main()
