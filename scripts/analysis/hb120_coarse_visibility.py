"""HB-120 first pass (L11 / L19 / L10, 2026-12-08): coarse occupancy (sent first by an octree, cells of S metres) as a
visibility prior for the lattice range coder. One return per ray: the point is on the first surface along its ray, so
it should lie in the first occupied coarse cell the ray enters (or close behind it).

Per point (exact ray from the laser's cone apex, as the range-only part of ANA-0009 / 0012):
  - march along the ray (steps of S / 8) from 0.5 m and find the first sample inside an occupied coarse cell;
  - the interval [enter, leave) of the ray in that cell; is the true range inside? inside the first two occupied cells?
  - at depth edges (|r - r_L1| > 10 cm, the previous firing on another surface) versus smooth points;
  - the bits of a uniform code over the first cell's interval (log2(length / dr)) versus the L1 prediction's bits
    (exact adaptive coder, ANA-0012), per class; and the coarse octree's cost (EXP-0123's bits of the levels above S,
    cache_node_bits.py) per point.

  source env/activate.sh
  python scripts/analysis/hb120_coarse_visibility.py --frames 5 --stride 800 --posq 4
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
from cache_node_bits import load_node_bits  # noqa: E402
from pcc.lattice.sensor import read_lattice, redo_motion, tproxy, undo_motion  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

OFF_MM = 131072.0
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"


def frame(path, fi, posq, sizes, sens):
    p, laser = read_lattice(path)
    N = len(p)
    m, a, c = sens["m"][fi], sens["a"][fi], sens["c"][fi]
    K = int(np.isfinite(a).sum())
    c = np.nan_to_num(c[:K])
    laser = np.minimum(laser, K - 1)
    t = tproxy(np.arctan2(p[:, 1], p[:, 0]))
    q = undo_motion(m, p, t)
    apex = np.c_[np.zeros(N), np.zeros(N), c[laser]]
    v = q - apex
    r = np.linalg.norm(v, axis=1)
    u = v / r[:, None]
    dr = (posq / 1000.0) / np.abs(u).sum(1)
    ar = np.arange(N)
    okL1 = np.r_[False, laser[1:] == laser[:-1]]
    rL1 = np.r_[r[:1], r[:-1]]
    edge = okL1 & (np.abs(r - rL1) > 0.10)
    smooth = okL1 & (np.abs(r - rL1) < 0.02)
    eL1 = np.round((r - np.where(okL1, rL1, 10.0)) / dr).astype(np.int64)
    bitsL1 = lambda sel: adaptive_bits(np.clip(eL1[sel], -513, 513))   # noqa: E731
    nb = load_node_bits("EXP-0123", posq, Path(path).stem)
    out = dict(share_edge=float(edge.mean()), bits_L1_edge=bitsL1(edge), bits_L1_smooth=bitsL1(smooth),
               bits_L1_all=bitsL1(okL1))
    for S in sizes:
        cells = np.unique(np.floor(p / S).astype(np.int64), axis=0)
        ck = set(map(tuple, cells.tolist()))
        key = (cells[:, 0] << 42) ^ (cells[:, 1] << 21) ^ cells[:, 2]
        keys = np.sort(key)
        step = S / 8.0
        enter = np.full(N, np.nan)
        cell_first = np.zeros((N, 3), dtype=np.int64)
        lam = 0.5
        active = np.ones(N, dtype=bool)
        while active.any() and lam < 130:
            x = redo_motion(m, apex[active] + lam * u[active], t[active])
            cc = np.floor(x / S).astype(np.int64)
            kk = (cc[:, 0] << 42) ^ (cc[:, 1] << 21) ^ cc[:, 2]
            j = np.clip(np.searchsorted(keys, kk), 0, len(keys) - 1)
            hit = keys[j] == kk
            ids = np.where(active)[0][hit]
            enter[ids] = lam
            cell_first[ids] = cc[hit]
            active[ids] = False
            lam += step
        # leaving the first cell: march on until the cell changes
        leave = enter.copy()
        stay = np.isfinite(enter)
        lam2 = np.where(stay, enter, np.nan)
        while stay.any():
            lam2 = np.where(stay, lam2 + step, lam2)
            x = redo_motion(m, apex[stay] + lam2[stay, None] * u[stay], t[stay])
            cc = np.floor(x / S).astype(np.int64)
            same = (cc == cell_first[stay]).all(1)
            ids = np.where(stay)[0]
            leave[ids[~same]] = lam2[ids[~same]]
            stay[ids[~same]] = False
            stay &= lam2 < 140
        found = np.isfinite(enter)
        inside = found & (r >= enter - step) & (r < leave + step)
        behind = found & (r >= leave + step)
        length = np.where(found, leave - enter + 2 * step, np.nan)
        bits_uni = np.log2(np.maximum(length / dr, 1.0))
        # the coarse octree's cost: EXP-0123's bits of the levels coarser than S (per point)
        oct_bits = np.nan
        if nb is not None:
            nbd, B = nb
            br = B - int(round(np.log2(S * 1000.0 / posq)))
            oct_bits = sum(float(nbd[bb][1].sum()) for bb in nbd if bb < br) / N
        out[f"S{S:g}"] = dict(found=float(found.mean()), inside=float(inside.mean()), behind=float(behind.mean()),
                             inside_edge=float(inside[edge].mean()), inside_smooth=float(inside[smooth].mean()),
                             len_med_m=float(np.nanmedian(length)),
                             bits_uniform_inside_edge=float(np.mean(bits_uni[edge & inside])),
                             bits_uniform_inside_smooth=float(np.mean(bits_uni[smooth & inside])),
                             octree_bits_above=oct_bits)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--stride", type=int, default=800)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    z = np.load(CACHE / "08.npz")
    sens = dict(m=z["m"], a=z["a"], c=z["c"])
    rows = []
    for fi in sel:
        r = frame(str(files[fi]), fi, args.posq, args.sizes, sens)
        rows.append(r)
        print(files[fi].stem, json.dumps({k: (round(v, 3) if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()})
                                          for k, v in r.items()}), flush=True)
    summ = {}
    for k in rows[0]:
        if isinstance(rows[0][k], dict):
            summ[k] = {kk: float(np.nanmean([r[k][kk] for r in rows])) for kk in rows[0][k]}
        else:
            summ[k] = float(np.mean([r[k] for r in rows]))
    print("summary", json.dumps(summ), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(summary=summ, frames=rows), indent=1))


if __name__ == "__main__":
    main()
