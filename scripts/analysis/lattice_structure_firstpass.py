"""First passes (ADR-0013) of G04 / G05 (plane constraints / patches), G01 (contraction along the scan) and G10 (repeated
local structure) on the range signal of the acquisition graph, learning-free, against the plain chain predictors.

Every point (laser k, firing j, native order) is coded as e = round((r - prediction) / dr), dr = posQ / |u|_1 (the
range-bin of ANA-0009, exact rays); neighbours contribute decoded (voxel-centre) positions only. Bits: exact adaptive
coder (ray_model.adaptive_bits, KT counts in coding order) on e clipped to +-512 with a small activity context, plus
14 bits per escape.
  P0  L1: previous firing of the same laser
  P1  LOCO-I median of L1, U (nearest of the laser above), L1 + U - UL (ANA-0009)
  P2  (G04 / G05) plane: least-squares plane through the decoded neighbours (3 previous firings, 3 nearest of the laser
      above, 2 of the one above that); if planar (decodable test: rms off-plane < voxel) and not grazing, the ray-plane
      intersection r = n.c / n.u, else P1
  P3  (G01) contraction along the scan: each laser's range profile cut greedily into linear segments (|residual| <=
      tau) by the encoder; costs: per segment its length (adaptive) and two line parameters (16 bits each), per point
      the residual to the line
  P4  (G10) self-similarity: among the 64 earlier firings of the same laser, the one whose 4 previous ranges (relative
      to its own L1) best match the target's; prediction = L1 + that firing's increment
  P0b linear extrapolation 2 L1 - L2 (the plain counterpart of P4)

  python scripts/analysis/lattice_structure_firstpass.py --frames 5 --stride 800 --posq 4 16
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
from pcc.lattice.sensor import read_lattice  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

OFF_MM = 131072.0


def code_bits(e: np.ndarray, act: np.ndarray) -> float:
    esc = np.abs(e) > 512
    sym = np.where(esc, 513, e)
    return adaptive_bits(sym, act) + 14.0 * esc.mean()


def segment_cost(r_true_bins: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
    """Greedy linear segmentation of one laser's range profile (in bins). Returns (parameter bits, residuals)."""
    n = len(r_true_bins)
    res = np.zeros(n)
    seg_lens = []
    i = 0
    while i < n:
        j = min(i + 2, n)
        best_j = j
        while j <= n:
            x = np.arange(j - i)
            y = r_true_bins[i:j]
            if j - i >= 2:
                A = np.c_[np.ones(j - i), x]
                co, *_ = np.linalg.lstsq(A, y, rcond=None)
                rr = y - A @ co
                if np.abs(rr).max() > tau:
                    break
            best_j = j
            j += 1 if j - i < 16 else 4
        x = np.arange(best_j - i)
        y = r_true_bins[i:best_j]
        if best_j - i >= 2:
            co, *_ = np.linalg.lstsq(np.c_[np.ones(best_j - i), x], y, rcond=None)
            res[i:best_j] = np.round(y - (co[0] + co[1] * x))
        else:
            res[i:best_j] = 0
        seg_lens.append(best_j - i)
        i = best_j
    seg_lens = np.array(seg_lens)
    len_bits = adaptive_bits(np.minimum(seg_lens, 300)) * len(seg_lens)
    return float(len_bits + 32.0 * len(seg_lens)), res


def frame(path, posq):
    p, laser = read_lattice(path)
    N = len(p)
    r = np.linalg.norm(p, axis=1)
    u = p / r[:, None]
    dr = (posq / 1000.0) / np.abs(u).sum(1)
    vox = np.round((p * 1000 + OFF_MM) / posq)
    cen = (vox * posq - OFF_MM) / 1000.0
    rd = np.linalg.norm(cen, axis=1)
    az = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
    ar = np.arange(N)
    same = lambda j: (j >= 0) & (j < N) & (laser[np.clip(j, 0, N - 1)] == laser)   # noqa: E731
    L1, L2, L3 = ar - 1, ar - 2, ar - 3
    okL1, okL2, okL3 = same(L1), same(L2), same(L3)
    key = laser * 10.0 + az
    order = np.argsort(key, kind="stable")
    ks = key[order]

    def nearest_rows(off, m):
        j0 = np.searchsorted(ks, (laser - off) * 10.0 + az)
        cands = []
        for a_ in range(-m, m):
            jj = np.clip(j0 + a_, 0, N - 1)
            idx = order[jj]
            ok = (laser[idx] == laser - off) & (np.abs(az[idx] - az) < 0.02)
            cands.append((idx, ok))
        return cands

    up = nearest_rows(1, 2)                       # 4 candidates of the laser above
    upd = np.stack([np.where(ok, np.abs(az[idx] - az), 9) for idx, ok in up], 1)
    ui = np.stack([idx for idx, _ in up], 1)[np.arange(N), upd.argmin(1)]
    okU = upd.min(1) < 9
    # UL: the laser-above point nearest to L1's azimuth
    j0 = np.searchsorted(ks, (laser - 1) * 10.0 + az[np.clip(L1, 0, N - 1)])
    ulc = [order[np.clip(j0 + a_, 0, N - 1)] for a_ in (-1, 0)]
    uld = np.stack([np.where(laser[c_] == laser - 1, np.abs(az[c_] - az[np.clip(L1, 0, N - 1)]), 9) for c_ in ulc], 1)
    uli = np.stack(ulc, 1)[np.arange(N), uld.argmin(1)]
    okUL = (uld.min(1) < 9) & okL1
    rL1, rL2, rU, rUL = rd[np.clip(L1, 0, N - 1)], rd[np.clip(L2, 0, N - 1)], rd[ui], rd[uli]
    act = np.clip(np.floor(np.log2(np.abs(rL1 - rUL) / 0.01 + np.abs(rU - rUL) / 0.01 + 1)), 0, 8).astype(int)
    act = np.where(okL1 & okU & okUL, act, 9 + okL1.astype(int))
    preds = {}
    preds["P0"] = np.where(okL1, rL1, np.where(okU, rU, 10.0))
    med = np.median(np.stack([rL1, rU, np.clip(rL1 + rU - rUL, 0.5, 150)], 1), 1)
    preds["P1"] = np.where(okL1 & okU & okUL, med, preds["P0"])
    preds["P0b"] = np.where(okL1 & okL2, 2 * rL1 - rL2, preds["P0"])
    # P2 planes from decoded neighbours
    up2 = nearest_rows(2, 1)
    pts, oks = [cen[np.clip(L1, 0, N - 1)], cen[np.clip(L2, 0, N - 1)], cen[np.clip(L3, 0, N - 1)]], [okL1, okL2, okL3]
    upd_sorted = np.argsort(upd, 1)[:, :3]
    ucand = np.stack([idx for idx, _ in up], 1)
    for t_ in range(3):
        sel = ucand[np.arange(N), upd_sorted[:, t_]]
        pts.append(cen[sel])
        oks.append(upd[np.arange(N), upd_sorted[:, t_]] < 9)
    for idx, ok in up2[:2]:
        pts.append(cen[idx])
        oks.append(ok)
    P = np.stack(pts, 1)
    W = np.stack(oks, 1).astype(np.float64)
    nw = W.sum(1)
    mu = (P * W[..., None]).sum(1) / np.maximum(nw, 1)[:, None]
    X = (P - mu[:, None, :]) * W[..., None]
    cov = np.einsum("nki,nkj->nij", X, X)
    ev, evec = np.linalg.eigh(cov)
    nrm = evec[:, :, 0]
    rms = np.sqrt(np.maximum(ev[:, 0], 0) / np.maximum(nw, 1))
    den = (nrm * u).sum(1)
    rp = (nrm * mu).sum(1) / np.where(np.abs(den) > 1e-9, den, 1e-9)
    planar = (nw >= 6) & (rms < posq / 1000.0) & (np.abs(den) > 0.2) & (rp > 0.5) & (rp < 150)
    preds["P2"] = np.where(planar, rp, preds["P1"])
    # P4 self-similarity along the laser (64 earlier firings)
    D = 4
    hist = np.stack([rd[np.clip(ar - 1 - t_, 0, N - 1)] for t_ in range(D)], 1)   # r_{j-1} .. r_{j-4}
    okh = np.stack([same(ar - 1 - t_) for t_ in range(D)], 1).all(1)
    tmpl = hist - hist[:, :1]                                                   # relative to L1
    best = np.full(N, np.inf)
    inc = np.zeros(N)
    for s_ in range(2, 66):
        cj = ar - s_
        okc = same(cj) & same(cj - D) & okh
        cjc = np.clip(cj, 0, N - 1)
        th = np.stack([rd[np.clip(cjc - 1 - t_, 0, N - 1)] for t_ in range(D)], 1)
        dist = ((th - th[:, :1]) - tmpl) ** 2
        dist = np.where(okc, dist.sum(1), np.inf)
        better = dist < best
        best = np.where(better, dist, best)
        inc = np.where(better, rd[cjc] - rd[np.clip(cjc - 1, 0, N - 1)], inc)
    preds["P4"] = np.where(np.isfinite(best), rL1 + inc, preds["P0"])
    out = {}
    for k_, pr in preds.items():
        e = np.round((r - pr) / dr).astype(np.int64)
        out[k_] = code_bits(e, act)
    out["planar_share"] = float(planar.mean())
    # P3 contraction (segments) per laser, on the true ranges in bins (encoder side); decoder needs the parameters
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], N]
    bits_par, resid = 0.0, np.zeros(N)
    for s, e_ in zip(starts, ends):
        rb = r[s:e_] / dr[s:e_]
        bp, rs = segment_cost(rb, tau=8.0 if posq <= 4 else 3.0)
        bits_par += bp
        resid[s:e_] = rs
    out["P3"] = code_bits(resid.astype(np.int64), act) + bits_par / N
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--stride", type=int, default=800)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::args.stride][: args.frames]
    summ = {}
    for q in args.posq:
        rows = [frame(str(f), q) for f in files]
        summ[f"{q:g}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"posQ {q:g}:", json.dumps({k: round(v, 3) for k, v in summ[f'{q:g}'].items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
