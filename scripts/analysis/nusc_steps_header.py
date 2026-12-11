"""Per-frame side costs of the lattice coder on nuScenes keyframes (ADR-0016, 2026-12-11): the step classes with the
real coder's nuScenes step coder (codec.code_steps_mask: the return mask with the laser above, HB-152; LAT2 for
reference)
and the header bytes (magic, posQ, K, per-laser counts, th0 / a / c as int16, motion, payload length). Added to the
lattice model's estimate (range + lateral) for the per-frame choice, as outputs/runs/ANA-steps-graph/lat2_test413.json
on KITTI.

  nice -n 19 python scripts/analysis/nusc_steps_header.py --split test --stride 20 --out outputs/runs/ANA-nusc/steps_test301.json
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import nuscenes  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.data_nuscenes import frame_inputs  # noqa: E402


def job(path: str) -> dict:
    d = frame_inputs(path)
    laser = d["laser"]
    K = int(laser.max()) + 1
    idx = [np.where(laser == k)[0] for k in range(K)]
    counts = [len(ix) for ix in idx]
    u_list = [d["u"][ix].astype(np.int64) for ix in idx]
    th0 = np.array([d["th0"][ix[0]] if len(ix) else 0.0 for ix in idx])
    a = np.array([d["a"][ix[0]] if len(ix) else 0.0 for ix in idx])
    c = np.array([d["c"][ix[0]] if len(ix) else 0.0 for ix in idx])
    codes = codec.quant_side(th0, a, c)
    t2, tm = codec.Enc(), codec.Enc()
    codec.code_steps(t2, u_list, counts)
    th0q = codes[0].astype(np.float64) * codec.Q_TH0
    codec.code_steps_mask(tm, u_list, counts, codec.mask_offsets(th0q, float(np.float32(d["unit"][0]))))
    n = len(laser)
    # + 4 bytes: the azimuth per firing (float32, pcc.lattice.data_nuscenes); LAT3 (the cross-laser beat) is not run:
    # in firing units every step is odd and its aligner is slow, and there is no beat to align
    hdr = 4 + 3 + 2 * K + 3 * 2 * K + 24 + 4 + 4
    b2, bm = t2.bits["steps"], tm.bits["steps"]
    return dict(file=path, n=n, lat2=b2 / n, mask=bm / n, steps=bm / n, header_bpp=8.0 * hdr / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = ROOT / ("data/nuscenes_test" if args.split == "test" else "data/nuscenes")
    files = nuscenes.split_files(root, args.split, True, args.stride)
    with Pool(args.workers) as pool:
        rows = pool.map(job, files)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for k in ("lat2", "mask", "steps", "header_bpp"):
        print(f"{k:10s} {np.mean([r[k] for r in rows]):.4f} bpp ({len(rows)} frames)")


if __name__ == "__main__":
    main()
