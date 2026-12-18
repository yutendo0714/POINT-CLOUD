"""HB-178 first pass (2026-12-19): the step classes' gaps (missed firings) predicted from the previous scan.

The step classes cost 0.31-0.43 bpp on KITTI dev frames (10-13% of the bits at posQ 64); the gaps (a firing without a
return: sky, out of range, absorbing surfaces) are ~2% of the steps but ~40% of the step bits (HB-149), and today's
coder (LAT3) sees only the laser's own steps and the beat of the lasers above. The inter streams already carry the
previous scan (decoded at the same posQ, placed on this scan's lasers by prev_placement before any step is decoded):
where it has no return near the next firing of a laser, a gap is likely. Here, ideal code lengths (the codec's 16-bit
CDFs from adaptive counts, exactly LAT3's contexts and updates) with one more context index, the temporal bin of the
next firing (distance, in firings, from its azimuth to the nearest placed previous point of the same laser: < 1, < 3,
< 10, >= 10; or no placed points), from
  nominal: the decoder's azimuth before the geometry, th0 + UNIT * (u_{j-1} + P) (P = 1.845 units per firing; the
           units drift, ~14 mrad rms at the chain heads, HB-169)
  oracle:  the true azimuth of the previous return + P (the drift removed; diagnosis only)
Compared with LAT3 on the same frames (KITTI 08, every 400th from 400, the previous scan at posQ 16 and 64).

  nice -n 19 env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/temporal_gaps_firstpass.py --n 10
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import UNIT, prev_placement  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.sensor import read_lattice, tproxy, undo_motion  # noqa: E402

P0 = 1.845
EDGES = (1.0, 3.0, 10.0)


def sym_bits(c: np.ndarray, s: int) -> float:
    cum = np.concatenate([[0], np.cumsum(c)]).astype(np.int64)
    cdf = (cum * (65536 - 16)) // int(cum[-1]) + np.arange(17)
    cdf[16] = 65536
    return 16.0 - math.log2(int(cdf[s + 1] - cdf[s]))


def lat3_extra(ut_list, counts, a0, extra=None, nb: int = 1, R: int = 6):
    """codec.code_steps_xl_py's code lengths with one more context index extra(k, j) in [0, nb). Returns bits and the
    bits on gap steps (n >= 3)."""
    cnt_l = np.ones((nb, 16, 16, 16), dtype=np.int64)
    cnt_x = np.ones((nb, 23, 5, 16), dtype=np.int64)
    evs: list[np.ndarray] = []
    bits = gbits = 0.0
    for k, n_k in enumerate(counts):
        u = ut_list[k]
        refs = [codec._Aligner(evs[k - r]) for r in range(1, R + 1) if k - r >= 0 and len(evs[k - r]) > 3]
        A: list[int] = []
        since, period, pos, last_odd = 0, 0, 0, None
        for j in range(1, n_k):
            e = 0 if extra is None else extra(k, j)
            here = a0[k] + int(u[j - 1])
            best, bkey = None, None
            for al in refs:
                if al.pred is not None:
                    key = (sum(al.hits[-8:]), al.conf())
                    if bkey is None or key > bkey:
                        best, bkey = al, key
            if best is not None and best.conf() >= 2:
                c = cnt_x[e, int(np.clip(best.pred - here, -2, 20)) + 2, best.conf()]
            else:
                c = cnt_l[e, min(since, 15), period]
            n_j = int(u[j] - u[j - 1])
            s = min(n_j, 16) - 1
            b = sym_bits(c, s)
            if n_j >= 16:
                b += 4.0 * (1 + max(1, math.ceil(math.log2(n_j - 15) / 4)))
            bits += b
            if n_j >= 3:
                gbits += b
            c[s] += 24
            if c.sum() > 60000:
                np.maximum(c // 2, 1, out=c)
            pos += n_j
            if n_j % 2 == 1:
                if last_odd is not None:
                    period = min(pos - last_odd, 15)
                last_odd, since = pos, 0
                A.append(a0[k] + (int(u[j]) if n_j == 1 else int(u[j - 1]) + 1))
                for al in refs:
                    al.update(A)
            else:
                since += n_j
        evs.append(np.asarray(A, dtype=np.int64))
    return bits, gbits


def tbins(P: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Bin of the distance (firings) from each azimuth th to the nearest of the sorted azimuths P; len(EDGES) + 1 = none."""
    if len(P) == 0:
        return np.full(len(th), len(EDGES) + 1, dtype=np.int64)
    ix = np.clip(np.searchsorted(P, th), 1, len(P) - 1) if len(P) > 1 else np.zeros(len(th), dtype=np.int64)
    d = np.abs(P[ix] - th)
    if len(P) > 1:
        d = np.minimum(d, np.abs(P[ix - 1] - th))
    d = d / (P0 * UNIT)
    return np.searchsorted(np.asarray(EDGES), d, side="right").astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posqs", type=float, nargs="*", default=[16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0024/temporal_gaps_firstpass.json")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)]
    files = [f for f in files if int(Path(f).stem) > 0][: a.n]
    nb = len(EDGES) + 2
    keys = ["lat3"] + [f"{m}:{q:g}" for q in a.posqs for m in ("nominal", "oracle")]
    acc = {k: [0.0, 0.0] for k in keys}
    N = 0
    gap_hist = {}
    t0 = time.time()
    for i, fpath in enumerate(files):
        ds = LatticeFrames([fpath], temporal=True)
        item = ds[0]
        b = collate([item])
        laser, u = item["laser"].numpy(), item["u"].numpy().astype(np.int64)
        th0 = item["th0"].numpy()
        K = int(laser.max()) + 1
        idx = [np.where(laser == k)[0] for k in range(K)]
        counts = [len(ix) for ix in idx]
        ut = [u[ix] for ix in idx]
        th0k = np.array([th0[ix[0]] if len(ix) else 0.0 for ix in idx])
        a0 = codec.start_units(codec.quant_side(th0k, np.zeros(K), np.zeros(K))[0])
        # true sensor-frame azimuths (oracle), on each laser's branch from th0
        m, _, _ = ds.sensor(fpath)
        xyz, _ = read_lattice(fpath)
        q = undo_motion(m, xyz, tproxy(np.arctan2(xyz[:, 1], xyz[:, 0])))
        tht = np.arctan2(q[:, 1], q[:, 0])
        thk = [th0k[k] + np.unwrap(np.mod(tht[ix] - th0k[k], 2 * np.pi)) if len(ix) else np.zeros(0)
               for k, ix in enumerate(idx)]
        b_, gb_ = lat3_extra(ut, counts, a0)
        acc["lat3"][0] += b_
        acc["lat3"][1] += gb_
        for pq in a.posqs:
            with torch.no_grad():
                _, _, lpp, azpp, _, _ = prev_placement(b, pq)
            lpp, azpp = lpp.numpy(), azpp.numpy()
            Pk = [np.sort(azpp[lpp == k]) for k in range(K)]
            for mode in ("nominal", "oracle"):
                bins = []
                for k in range(K):
                    if counts[k] < 2:
                        bins.append(np.zeros(max(counts[k], 1), dtype=np.int64))
                        continue
                    if mode == "nominal":
                        thn = th0k[k] + UNIT * (ut[k][:-1] + P0)
                    else:
                        thn = thk[k][:-1] + UNIT * P0
                    bins.append(np.r_[0, tbins(Pk[k], thn)])
                b_, gb_ = lat3_extra(ut, counts, a0, lambda k, j: int(bins[k][j]), nb)
                acc[f"{mode}:{pq:g}"][0] += b_
                acc[f"{mode}:{pq:g}"][1] += gb_
                if mode == "oracle" and pq == a.posqs[0]:
                    for k in range(K):
                        if counts[k] < 2:
                            continue
                        n = np.diff(ut[k])
                        for bb in range(nb):
                            sel = bins[k][1:] == bb
                            h = gap_hist.setdefault(bb, [0, 0])
                            h[0] += int(sel.sum())
                            h[1] += int((n[sel] >= 3).sum())
        N += len(u)
        print(f"[{i + 1}/{len(files)}] {Path(fpath).stem} {time.time() - t0:.0f} s: " + ", ".join(
            f"{k} {acc[k][0] / N:.4f} (gaps {acc[k][1] / N:.4f})" for k in keys), flush=True)
    res = {"n_points": N, "frames": [Path(f).stem for f in files],
           "bits_per_point": {k: acc[k][0] / N for k in keys}, "gap_bits_per_point": {k: acc[k][1] / N for k in keys},
           "oracle_bins_steps_gaps": {str(k): v for k, v in gap_hist.items()}}
    print(json.dumps(res, indent=1))
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
