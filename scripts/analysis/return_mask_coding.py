"""HB-116 first pass (L10 / G13, 2026-12-08): the step classes of the lattice coder (which 0.09-deg units of each
laser returned a point; 0.45 bpp with the previous class and the units since the last 1-unit step as context,
ANA-0010) coded as a binary map on the firing lattice with a 2-D causal template, as JBIG codes a bi-level image:
the target unit's neighbours on the same laser (the previous 6 units) and on the laser above around the same
azimuth (5 units, aligned by the nominal azimuth), plus the units since the last 1-unit step (the firing pattern's
half steps come every 10-12 units). Exact adaptive binary coder (KT counts in coding order), raster order.

Reported per input point: the step classes as in ANA-0010 (adaptive, prev + since) vs the binary map with the same-
laser template only / + the laser above / + since; the number of coded units per point.

  source env/activate.sh
  python scripts/analysis/return_mask_coding.py --frames 10 --stride 400
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

UNIT = math.radians(0.09)
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"


def frame(path, fi, sens):
    p, laser = read_lattice(path)
    N = len(p)
    m = sens["m"][fi]
    q = undo_motion(m, p, tproxy(np.arctan2(p[:, 1], p[:, 0])))
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2 * np.pi)
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], N]
    K = len(starts)
    maps, th0s = [], []
    cls, prev, since = [], [], []
    for s, e in zip(starts, ends):
        tk = np.unwrap(th[s:e])
        n = np.maximum(np.round(np.diff(tk) / UNIT), 1).astype(int)
        u = np.r_[0, np.cumsum(n)]
        r = np.zeros(int(u[-1]) + 1, dtype=np.int8)
        r[u] = 1
        maps.append(r)
        th0s.append(tk[0])
        sc, pv = 0, 0
        for nn in n:
            cls.append(min(nn, 40))
            prev.append(min(pv, 40))
            since.append(min(sc, 30))
            sc = 0 if nn % 2 == 1 else sc + nn
            pv = nn
    cls, prev, since = np.array(cls), np.array(prev), np.array(since)
    out = dict(step_classes=adaptive_bits(cls, np.c_[prev, since]) * len(cls) / N)
    # binary maps, raster order; contexts
    sym, c_same, c_up, c_since = [], [], [], []
    for k in range(K):
        r = maps[k]
        L = len(r)
        idx = np.arange(1, L)                       # unit 0 is the laser's first return (side information)
        same = np.stack([np.where(idx - j >= 0, r[np.maximum(idx - j, 0)], 0) for j in range(1, 7)], 1)
        if k > 0:
            ru = maps[k - 1]
            uu = np.round((th0s[k] + idx * UNIT - th0s[k - 1]) / UNIT).astype(int)
            up = np.stack([np.where((uu + j >= 0) & (uu + j < len(ru)), ru[np.clip(uu + j, 0, len(ru) - 1)], 2)
                           for j in range(-2, 3)], 1)
        else:
            up = np.full((len(idx), 5), 3)
        # units since the last 1-unit step (returns at consecutive units), causal
        ones = np.where(r[1:] & r[:-1])[0] + 1      # units u where a 1-unit step ended
        last = np.full(L, -100)
        last[ones] = ones
        last = np.maximum.accumulate(last)
        sn = np.clip(idx - np.r_[-100, last[:-1]][idx], 0, 14)
        # the previous interval between 1-unit steps (the beat's period: 10 or 12 units), causal
        prevlast = np.full(L, -100)
        if len(ones) > 1:
            gaps = np.r_[0, np.diff(ones)]
            pg = np.zeros(L, dtype=int)
            pg[ones] = gaps
            idx_last = np.maximum.accumulate(np.where(np.isin(np.arange(L), ones), np.arange(L), -1))
            pint = np.where(idx_last >= 0, pg[np.maximum(idx_last, 0)], 0)
        else:
            pint = np.zeros(L, dtype=int)
        pi_ = np.clip(np.r_[0, pint[:-1]][idx], 0, 16)
        sym.append(r[idx])
        c_same.append(same)
        c_up.append(up)
        c_since.append(np.c_[sn, pi_])
    sym = np.concatenate(sym)
    c_same, c_up, c_since = np.concatenate(c_same), np.concatenate(c_up), np.concatenate(c_since)
    c_period = c_since[:, 1]
    c_since = c_since[:, 0]
    out["units_per_point"] = len(sym) / N
    out["map_same6"] = adaptive_bits(sym, c_same) * len(sym) / N
    out["map_same6_since"] = adaptive_bits(sym, np.c_[c_same, c_since]) * len(sym) / N
    out["map_same6_up5"] = adaptive_bits(sym, np.c_[c_same, c_up]) * len(sym) / N
    out["map_same6_up5_since"] = adaptive_bits(sym, np.c_[c_same, c_up, c_since]) * len(sym) / N
    out["map_same4_up3_since"] = adaptive_bits(sym, np.c_[c_same[:, :4], c_up[:, 1:4], c_since]) * len(sym) / N
    out["map_same6_since_period"] = adaptive_bits(sym, np.c_[c_same, c_since, c_period]) * len(sym) / N
    out["map_same2_since_period"] = adaptive_bits(sym, np.c_[c_same[:, :2], c_since, c_period]) * len(sym) / N
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    z = np.load(CACHE / "08.npz")
    sens = dict(m=z["m"], a=z["a"], c=z["c"])
    rows = []
    for fi in sel:
        r = frame(str(files[fi]), fi, sens)
        rows.append(r)
        print(files[fi].stem, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
    summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print("summary (bits per input point)", json.dumps({k: round(v, 4) for k, v in summ.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(summary=summ, frames=rows), indent=1))


if __name__ == "__main__":
    main()
