"""HB-201 first pass (2026-12-19): decode the laser rows interlaced - even rows first, then the odd rows with both the
row above and the row below decoded.

The raster order decodes the top laser first, so every row's vertical context is the rows above it. With two passes,
pass 1 codes the even lasers (0, 2, 4, ...; their vertical context: the even rows above, at distance 2, 4, 6) and pass
2 the odd lasers (the even rows above and below, at distance 1, and the odd rows above): half of the rows get a
two-sided (interpolating) vertical context, the other half a context at twice the distance.

Model-free proxies of the range bits per point, log2(1 + error / q) at q = 16 / 64 mm, true positions:
  best  - the best decodable match among the laser's previous 8 returns (the chain) and row windows (as
          order_dir_firstpass.py; the odd rows also get the mean of the nearest returns above and below, 3 x 3 pairs);
  fixed - the better of two fixed predictors: the previous return of the laser, and the vertical predictor (raster:
          the nearest-azimuth return of the row above; interlaced even rows: of the row two above; odd rows: the mean
          of the nearest-azimuth returns above and below).
A first look only: a model weighs the candidates differently, and the proxies favour more candidates (best).

  python scripts/analysis/interlace_firstpass.py --stride 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.data import LatticeFrames  # noqa: E402


def nearest(u, sa, s):
    """index into sa (a row's returns, u increasing) of the nearest u to each u[s]"""
    pos = np.clip(np.searchsorted(u[sa], u[s]), 0, len(sa) - 1)
    pm = np.clip(pos - 1, 0, len(sa) - 1)
    better = np.abs(u[sa[pm]] - u[s]) < np.abs(u[sa[pos]] - u[s])
    return np.where(better, pm, pos)


def window_best(laser, u, r, s, row, offs, best):
    sa = np.where(laser == row)[0]
    if len(sa) == 0:
        return best
    pos = np.clip(np.searchsorted(u[sa], u[s]), 0, len(sa) - 1)
    for k in offs:
        jj = sa[np.clip(pos + k, 0, len(sa) - 1)]
        best = np.minimum(best, np.abs(r[jj] - r[s]))
    return best


def adaptive(cand: np.ndarray, r: np.ndarray, prev_ok: np.ndarray) -> np.ndarray:
    """|error| of the candidate type that was best for the previous return of the same laser (causal selection); the
    first return of a laser (or a missing type) falls back to the first available candidate."""
    err = np.abs(cand - r[:, None])
    errf = np.where(np.isnan(err), np.inf, err)
    best_type = np.argmin(errf, 1)
    sel = np.zeros(len(r), np.int64)
    sel[1:] = np.where(prev_ok[1:], best_type[:-1], 0)
    out = errf[np.arange(len(r)), sel]
    fallback = np.min(np.where(np.isnan(cand), np.inf, 0.0) + np.where(np.isnan(err), np.inf, err), 1)
    first = np.argmax(~np.isnan(cand), 1)                  # the first available candidate
    out = np.where(np.isinf(out), errf[np.arange(len(r)), first], out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--seqs", default="08")
    a = ap.parse_args()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = LatticeFrames(files)
    acc = {k: [] for k in ("laser", "r", "best_raster", "best_inter", "fix_raster", "fix_inter", "chain1", "ada_raster",
                           "ada_inter")}
    W = {1: range(-6, 6), 2: range(-4, 4), 3: range(-2, 2)}
    for i in range(len(ds)):
        b = ds[i]
        p = b["p"].numpy() if hasattr(b["p"], "numpy") else np.asarray(b["p"])
        laser = np.asarray(b["laser"])
        u = np.asarray(b["u"], dtype=np.float64)
        n = len(p)
        r = np.linalg.norm(p, axis=1)
        ar = np.arange(n)
        chain = np.full(n, np.inf)
        for j in range(1, 9):
            idc = np.clip(ar - j, 0, n - 1)
            ok = (ar - j >= 0) & (laser[idc] == laser)
            chain = np.where(ok, np.minimum(chain, np.abs(r[idc] - r)), chain)
        idc = np.clip(ar - 1, 0, n - 1)
        chain1 = np.where((ar >= 1) & (laser[idc] == laser), np.abs(r[idc] - r), np.inf)
        best_r, best_i = chain.copy(), chain.copy()
        fix_r, fix_i = np.full(n, np.inf), np.full(n, np.inf)
        # adaptive (causal) selection: candidate predictions per point; each point uses the candidate type that was
        # best for the previous return of its laser (ties / first return: the previous return of the laser)
        cand_r = np.full((n, 2), np.nan)          # raster: previous return, nearest above
        cand_i = np.full((n, 4), np.nan)          # interlaced: previous return, nearest above (1 or 2), below, mean
        prev_ok = (ar >= 1) & (laser[np.clip(ar - 1, 0, n - 1)] == laser)
        cand_r[prev_ok, 0] = r[ar[prev_ok] - 1]
        cand_i[prev_ok, 0] = r[ar[prev_ok] - 1]
        K = int(laser.max()) + 1
        for l_ in range(K):
            s = np.where(laser == l_)[0]
            if len(s) == 0:
                continue
            # raster (top first): rows l-1, l-2, l-3
            for o in (1, 2, 3):
                if l_ - o >= 0:
                    best_r[s] = window_best(laser, u, r, s, l_ - o, W[o], best_r[s])
            if l_ >= 1 and (laser == l_ - 1).any():
                sa = np.where(laser == l_ - 1)[0]
                fix_r[s] = np.abs(r[sa[nearest(u, sa, s)]] - r[s])
                cand_r[s, 1] = r[sa[nearest(u, sa, s)]]
            if l_ % 2 == 0:              # interlaced pass 1: the even rows above at distance 2, 4, 6
                for o, w in ((2, W[1]), (4, W[2]), (6, W[3])):
                    if l_ - o >= 0:
                        best_i[s] = window_best(laser, u, r, s, l_ - o, w, best_i[s])
                if l_ >= 2 and (laser == l_ - 2).any():
                    sa = np.where(laser == l_ - 2)[0]
                    fix_i[s] = np.abs(r[sa[nearest(u, sa, s)]] - r[s])
                    cand_i[s, 1] = r[sa[nearest(u, sa, s)]]
            else:                        # pass 2: rows l-1 / l+1 (even, decoded), l-2 (odd, decoded), interpolation
                for row, w in ((l_ - 1, W[1]), (l_ + 1, W[1]), (l_ - 2, W[2])):
                    if 0 <= row < K:
                        best_i[s] = window_best(laser, u, r, s, row, w, best_i[s])
                ab = [np.where(laser == row)[0] for row in (l_ - 1, l_ + 1)]
                if all(len(x) for x in ab) and l_ + 1 < K:
                    ia, ib = nearest(u, ab[0], s), nearest(u, ab[1], s)
                    fix_i[s] = np.abs(0.5 * (r[ab[0][ia]] + r[ab[1][ib]]) - r[s])
                    cand_i[s, 1], cand_i[s, 2] = r[ab[0][ia]], r[ab[1][ib]]
                    cand_i[s, 3] = 0.5 * (r[ab[0][ia]] + r[ab[1][ib]])
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            ra = r[ab[0][np.clip(ia + da, 0, len(ab[0]) - 1)]]
                            rb = r[ab[1][np.clip(ib + db, 0, len(ab[1]) - 1)]]
                            best_i[s] = np.minimum(best_i[s], np.abs(0.5 * (ra + rb) - r[s]))
                elif len(ab[0]):         # the last odd row (no row below): the row above only
                    fix_i[s] = np.abs(r[ab[0][nearest(u, ab[0], s)]] - r[s])
                    cand_i[s, 1] = r[ab[0][nearest(u, ab[0], s)]]
        ada_r, ada_i = adaptive(cand_r, r, prev_ok), adaptive(cand_i, r, prev_ok)
        for k, v in (("laser", laser), ("r", r), ("best_raster", best_r), ("best_inter", best_i), ("fix_raster", fix_r),
                     ("fix_inter", fix_i), ("chain1", chain1), ("ada_raster", ada_r), ("ada_inter", ada_i)):
            acc[k].append(v)
        print(i, n, flush=True)
    c = {k: np.concatenate(v) for k, v in acc.items()}
    fr = np.minimum(c["chain1"], c["fix_raster"])
    fi = np.minimum(c["chain1"], c["fix_inter"])
    print(f"{len(c['r'])} points, {len(ds)} frames: raster (top first) -> interlaced (even rows, then odd rows)")
    for name, m in (("all", np.ones(len(fr), bool)), ("even lasers", c["laser"] % 2 == 0),
                    ("odd lasers", c["laser"] % 2 == 1), ("lasers 0-31", c["laser"] < 32), ("lasers 32-63", c["laser"] >= 32)):
        line = f"  {name:14s} {m.mean():6.1%} |"
        for q in (16, 64):
            for tag, x, y in (("best", c["best_raster"], c["best_inter"]), ("fixed", fr, fi),
                              ("adaptive", c["ada_raster"], c["ada_inter"])):
                px = np.log2(1.0 + np.minimum(x[m], 50.0) * 1000.0 / q).mean()
                py = np.log2(1.0 + np.minimum(y[m], 50.0) * 1000.0 / q).mean()
                line += f" q{q} {tag} {px:.3f} -> {py:.3f} ({py / px - 1:+.1%}) |"
        print(line)


if __name__ == "__main__":
    main()
