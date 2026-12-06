"""ANA-0009: how many bits would a LiDAR frame cost if each point were coded on the sensor's acquisition graph?

The acquisition graph: one vertex per laser firing (laser k, firing j), edges to the neighbouring firings of the same
laser and to the adjacent lasers. A return is a point on the firing's ray, so once the ray is known the point is one
number (where along the ray). This script estimates, without any learning, the bits of:

  range     where along the ray: the index of the voxel crossing, predicted with LOCO-I's median predictor from the
            decoded neighbours on the graph (previous firing of the same laser, the adjacent upper laser's firings);
            entropy of the rounded residual with a small activity context; residuals beyond +-512 steps (depth jumps)
            pay 14 bits as an escape
  mask      which firings returned a point (entropy given the previous firing's outcome), per return
  cross     where the ray passes, predicted from the decoded (quantized) neighbours only (no side information):
            elevation from the mean of 4 predecessors on the ring, azimuth from the previous point + the mean step;
            entropy of the rounded error in voxels, per axis. With an exact sensor model sent as side information
            this term would be near 0 (measured jitter: elevation 0.01-0.04 mrad, azimuth steps +-0.1 mrad)
  duplicates  returns that fall into an already occupied voxel (the lattice coder codes them; an octree does not)

This is a DIAGNOSTIC: the graph is taken from KITTI's point order (each laser's points in azimuth order, a new
laser where the azimuth wraps), which a decoder does not have. A codec would have to rebuild it from the decoded
coarse geometry and a few sensor parameters (rings are 7 mrad apart; the within-ring elevation jitter is ~0.02 mrad).

  python scripts/analysis/lattice_estimate.py --frames 10 --stride 400 --out outputs/runs/ANA-0009/lattice.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from ring_predictor import rings_from_order  # noqa: E402

OFF_MM = 131072.0
GAP = 0.0045          # rad; consecutive firings of one laser are ~3.0 mrad apart (half steps 1.6 mrad)


def ent(sym: np.ndarray, ctx: np.ndarray | None = None) -> float:
    """Empirical conditional entropy H(sym | ctx), bits per symbol (an ideal adaptive coder's rate)."""
    ctx = np.zeros(len(sym), dtype=np.int64) if ctx is None else ctx
    key = np.unique(np.c_[ctx, sym], axis=0, return_counts=True)
    (pairs, n) = key
    tot = np.zeros(pairs[:, 0].max() + 1 - min(0, pairs[:, 0].min()))
    c = pairs[:, 0] - min(0, pairs[:, 0].min())
    np.add.at(tot, c, n)
    return float(-(n * np.log2(n / tot[c])).sum() / len(sym))


def frame_stats(p: np.ndarray, posqs: list[float]) -> dict:
    ring = rings_from_order(p)
    keep = ring > 0                                   # segment 0 is the tail of a partial laser
    p, ring = p[keep], ring[keep] - 1
    n = len(p)
    rho = np.linalg.norm(p, axis=1)
    xy = np.hypot(p[:, 0], p[:, 1])
    az = np.arctan2(p[:, 1], p[:, 0])
    el = np.arctan2(p[:, 2], xy)
    nring = ring.max() + 1
    starts = np.r_[0, np.where(np.diff(ring) != 0)[0] + 1, n]
    out = dict(points=int(n), rings=int(nring))

    # sensor regularity: high-pass elevation jitter and azimuth steps along each ring
    hp, dphi = [], []
    for a, e in zip(starts[:-1], starts[1:]):
        E, R, A = el[a:e], rho[a:e], az[a:e]
        if e - a < 9:
            continue
        W = np.lib.stride_tricks.sliding_window_view(E, 7)
        Rw = np.lib.stride_tricks.sliding_window_view(R, 7)
        ok = (Rw.max(1) - Rw.min(1)) / Rw[:, 3] < 0.05
        hp.append((W[:, 3] - np.median(W, axis=1))[ok])
        d = np.diff(A)
        dphi.append(d[(d > 0) & (d < GAP)])
    hp, dphi = np.concatenate(hp), np.concatenate(dphi)
    out["el_jitter_mrad_iqr2"] = float(np.subtract(*np.percentile(hp, [75, 25])) / 2 * 1e3)
    out["el_jitter_mrad_p95"] = float(np.percentile(np.abs(hp), 95) * 1e3)
    out["dphi_mrad_median"] = float(np.median(dphi) * 1e3)
    out["dphi_half_step_share"] = float(np.mean(dphi < 0.0022))

    # return mask on the lattice (missing firings from the azimuth gaps)
    seqs, ctxs = [], []
    for a, e in zip(starts[:-1], starts[1:]):
        d = np.diff(az[a:e])
        st = np.median(d[(d > 0) & (d < GAP)]) if np.any((d > 0) & (d < GAP)) else 0.003
        g = np.clip(np.round(d / st).astype(np.int64) - 1, 0, 50)
        seq = np.zeros(1 + len(g) + int(g.sum()), dtype=np.int64)
        seq[np.r_[0, np.cumsum(g + 1)]] = 1            # first return, then g misses before each next return
        seqs.append(seq)
        ctxs.append(np.r_[1, seq[:-1]])
    seq, ctx = np.concatenate(seqs), np.concatenate(ctxs)
    out["return_rate"] = float(seq.mean())
    out["mask_bits_per_return"] = ent(seq, ctx) * len(seq) / max(seq.sum(), 1)

    # lattice neighbours: previous firing of the same laser (L), nearest firing of the laser above (U), and U's
    # nearest firing to L's azimuth (UL)
    L = np.full(n, -1)
    U = np.full(n, -1)
    UL = np.full(n, -1)
    for r in range(nring):
        a, e = starts[r], starts[r + 1]
        idx = np.arange(a, e)
        A = az[a:e]
        has_l = np.r_[False, (np.diff(A) > 0) & (np.diff(A) < GAP)]
        L[idx[has_l]] = idx[np.where(has_l)[0] - 1]
        if r == 0:
            continue
        pa, pe = starts[r - 1], starts[r]
        PA = az[pa:pe]
        order = np.argsort(PA)
        PAs = PA[order]

        def nearest(x):
            j = np.clip(np.searchsorted(PAs, x), 1, len(PAs) - 1)
            jj = np.where(np.abs(PAs[j - 1] - x) < np.abs(PAs[j] - x), j - 1, j)
            ok = np.abs(PAs[jj] - x) < GAP
            return np.where(ok, pa + order[jj], -1)

        U[idx] = nearest(A)
        lm = L[idx] >= 0
        UL[idx[lm]] = nearest(az[L[idx[lm]]])

    for posq in posqs:
        q = np.round((p * 1000.0 + OFF_MM) / posq).astype(np.int64)
        res = dict(duplicate_share=float(1 - len(np.unique(q, axis=0)) / n))
        pq = (q * posq - OFF_MM) / 1000.0              # what the decoder knows about a decoded neighbour
        rq = np.linalg.norm(pq, axis=1)
        step = posq / 1000.0 / (np.abs(p) / rho[:, None]).sum(1)   # spacing of voxel-boundary crossings on the ray
        two = (L >= 0) & (U >= 0) & (UL >= 0)
        one = ~two & ((L >= 0) | (U >= 0))
        pred = np.full(n, np.nan)
        if two.any():
            l, u, ul = rq[L[two]], rq[U[two]], rq[UL[two]]
            pred[two] = np.median(np.c_[l, u, l + u - ul], axis=1)
        pred[one] = np.where(L[one] >= 0, rq[np.maximum(L[one], 0)], rq[np.maximum(U[one], 0)])
        act = np.zeros(n)
        act[two] = np.abs(rq[L[two]] - rq[UL[two]]) + np.abs(rq[U[two]] - rq[UL[two]])
        kind = np.where(two, 2, np.where(one, 1, 0))
        e = np.round((rho - np.nan_to_num(pred)) / step)
        esc = (np.abs(e) > 512) | (kind == 0)
        sym = np.where(esc, 9999, e).astype(np.int64)
        c = kind * 16 + np.clip(np.log2(act / 0.01 + 1), 0, 8).astype(np.int64)
        res["range_bits"] = ent(sym, c) + float(esc.mean()) * 14.0
        res["escape_share"] = float(esc.mean())
        res["range_resid_median_steps"] = float(np.median(np.abs(e[~esc])))
        # cross-ray position from decoded neighbours only
        azq = np.arctan2(pq[:, 1], pq[:, 0])
        elq = np.arctan2(pq[:, 2], np.hypot(pq[:, 0], pq[:, 1]))
        l1 = L
        l2 = np.where(l1 >= 0, L[np.maximum(l1, 0)], -1)
        l3 = np.where(l2 >= 0, L[np.maximum(l2, 0)], -1)
        l4 = np.where(l3 >= 0, L[np.maximum(l3, 0)], -1)
        ok = l4 >= 0
        nb = np.c_[l1, l2, l3, l4][ok]
        smooth = (rho[nb].max(1) - rho[nb].min(1)) / rho[ok] < 0.05
        i = np.where(ok)[0][smooth]
        nb = nb[smooth]
        de = (el[i] - elq[nb].mean(1)) * rho[i] * 1000 / posq
        da = (az[i] - (azq[nb[:, 0]] + (azq[nb[:, 0]] - azq[nb[:, 3]]) / 3)) * xy[i] * 1000 / posq
        res["cross_el_err_vox_iqr2"] = float(np.subtract(*np.percentile(de, [75, 25])) / 2)
        res["cross_az_err_vox_iqr2"] = float(np.subtract(*np.percentile(da, [75, 25])) / 2)
        clip = lambda v: np.clip(np.round(v), -64, 64).astype(np.int64)  # noqa: E731
        res["cross_bits_decoded_nb"] = ent(clip(de)) + ent(clip(da))
        res["total_exact_rays"] = res["range_bits"] + out["mask_bits_per_return"]
        res["total_decoded_nb"] = res["total_exact_rays"] + res["cross_bits_decoded_nb"]
        # bits per distinct (decoded) point, the unit of the octree codecs' bpp
        res["total_exact_rays_per_distinct"] = res["total_exact_rays"] / (1 - res["duplicate_share"])
        out[f"posq{posq:g}"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default="outputs/runs/ANA-0009/lattice.json")
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[::args.stride]
    files = files[: args.frames]
    per = {}
    for f in files:
        p = np.fromfile(f, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        per[f.stem] = frame_stats(p, args.posq)
        s = per[f.stem]
        print(f"{args.seq}/{f.stem}: {s['points']} pts, el jitter {s['el_jitter_mrad_iqr2']:.3f} mrad, "
              f"mask {s['mask_bits_per_return']:.3f} b/ret, " + ", ".join(
                  f"Q{q:g}: range {s[f'posq{q:g}']['range_bits']:.2f} cross {s[f'posq{q:g}']['cross_bits_decoded_nb']:.2f}"
                  f" dup {s[f'posq{q:g}']['duplicate_share']:.1%}" for q in args.posq), flush=True)
    keys = [k for k in per[next(iter(per))] if not k.startswith("posq")]
    summ = {k: float(np.mean([v[k] for v in per.values()])) for k in keys}
    for q in args.posq:
        kq = f"posq{q:g}"
        summ[kq] = {k: float(np.mean([v[kq][k] for v in per.values()])) for k in per[next(iter(per))][kq]}
    print(json.dumps(summ, indent=1))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), summary=summ, frames=per), indent=1))


if __name__ == "__main__":
    main()
