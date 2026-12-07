"""ANA-0010: can the decoder rebuild every ray of a KITTI scan, and what does it cost on top of the range bits?

Sensor model, fitted per scan by the encoder (side information): KITTI's motion compensation (5 parameters, time
proxy cut at 180 deg) and one cone per laser (a_k, c_k); see pcc.lattice.sensor.fit_sensor.
Decoder-side ray of point (laser k, firing j), in the firing (native) order, laser by laser:
  - step classes: the number of 0.09-deg units between consecutive returns of the laser (side information); their
    entropy with the previous class and the units since the last odd step as context;
  - azimuth: median over the last M decoded points of the laser of (decoded sensor azimuth - unit * u) + unit * u_j
    (the start azimuth of every laser is side information);
  - the ray: the laser's cone at that azimuth, moved by the motion compensation at the firing's time.
The voxel is then coded as (a) the voxel of the predicted ray at the point's position along it (the range part:
EXP-0138's bits) and (b) a correction delta = true voxel - that voxel (3 integers, almost always 0). Reported: the
share of delta != 0 and the empirical conditional entropy H(delta | context), the context being decodable: the
position (per axis, 6 bins) at which the predicted ray crosses the middle of its voxel, and the range (6 bins).

  python scripts/analysis/ray_model.py --frames 10 --stride 400 --out outputs/runs/ANA-0010/ray_model.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.lattice.sensor import (cone_residual, fit_sensor, read_lattice, redo_motion, tproxy,  # noqa: E402
                                undo_motion)

OFF_MM = 131072.0
UNIT = np.radians(0.09)


def ent(sym, ctx=None):
    """Empirical (conditional) entropy in bits per symbol."""
    sym = np.asarray(sym).reshape(len(sym), -1)
    if ctx is None:
        _, c = np.unique(sym, axis=0, return_counts=True)
        pr = c / c.sum()
        return float(-(pr * np.log2(pr)).sum())
    ctx = np.asarray(ctx).reshape(len(sym), -1)
    _, cj = np.unique(np.c_[ctx, sym], axis=0, return_counts=True)
    _, cc = np.unique(ctx, axis=0, return_counts=True)
    return float((-(cj * np.log2(cj)).sum() + (cc * np.log2(cc)).sum()) / len(sym))


def adaptive_bits(sym, ctx=None, alpha=0.5):
    """Code length (bits per symbol) of an adaptive context model: per context, counts updated after every symbol
    (KT / Laplace estimator with pseudo-count alpha over the observed alphabet), symbols in the given order -
    what a real adaptive arithmetic coder pays, learning cost included."""
    return float(adaptive_codelen(sym, ctx, alpha).mean())


def adaptive_codelen(sym, ctx=None, alpha=0.5):
    """Per-symbol code lengths (bits) of adaptive_bits, in the given order."""
    sym = np.asarray(sym).reshape(len(sym), -1)
    _, s_id = np.unique(sym, axis=0, return_inverse=True)
    A = int(s_id.max()) + 1
    if ctx is None:
        c_id = np.zeros(len(sym), dtype=np.int64)
    else:
        _, c_id = np.unique(np.asarray(ctx).reshape(len(sym), -1), axis=0, return_inverse=True)
    key = c_id.astype(np.int64) * A + s_id
    # count of (ctx, sym) and of ctx seen before each position
    order = np.argsort(key, kind="stable")
    seen_cs = np.empty(len(key), dtype=np.int64)
    ks = key[order]
    start = np.r_[0, np.where(np.diff(ks) != 0)[0] + 1]
    rank = np.arange(len(ks)) - np.repeat(start, np.diff(np.r_[start, len(ks)]))
    seen_cs[order] = rank
    order_c = np.argsort(c_id, kind="stable")
    cs_ = c_id[order_c]
    start_c = np.r_[0, np.where(np.diff(cs_) != 0)[0] + 1]
    rank_c = np.arange(len(cs_)) - np.repeat(start_c, np.diff(np.r_[start_c, len(cs_)]))
    seen_c = np.empty(len(c_id), dtype=np.int64)
    seen_c[order_c] = rank_c
    p = (seen_cs + alpha) / (seen_c + alpha * A)
    return -np.log2(p)


def slab(o, d, vmin, vmax):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (vmin - o) / d
        t2 = (vmax - o) / d
    lo = np.nanmax(np.where(d == 0, -np.inf, np.minimum(t1, t2)), axis=1)
    hi = np.nanmin(np.where(d == 0, np.inf, np.maximum(t1, t2)), axis=1)
    return lo, hi


def kalman_offsets(off, rng, posq, q_mrad=0.05, j_mrad=0.02):
    """2026-12-08: the lattice's local phase as a random walk (drift q per return) observed through each decoded
    return (noise: firing jitter j + the voxel quantisation at the decoded range); the prediction for return j uses
    returns < j (decodable). Better than the median of 8 far away (azimuth_predictors.py)."""
    n = len(off)
    Q = (q_mrad * 1e-3) ** 2
    x, P = np.nan, 1.0
    out = np.full(n, np.nan)
    for j in range(n):
        out[j] = x
        R = (j_mrad * 1e-3) ** 2 + (posq / 1000.0 / np.sqrt(12) / max(rng[j], 0.5)) ** 2
        if not np.isfinite(off[j]):
            continue
        if not np.isfinite(x):
            x, P = off[j], R
            continue
        Pm = P + Q
        K = Pm / (Pm + R)
        x = x + K * (off[j] - x)
        P = (1 - K) * Pm
    return out


def frame_analysis(path, posqs, M, order="raster", per_point=False, azpred="median"):
    """per_point: also return per-point code lengths (bits) of the realistic ray tax in out["per_point"]: the step
    class (0 for the first return of a laser, whose azimuth is side information) and, per posQ, the per-axis lateral
    correction; plus the side information per point (a scalar)."""
    p, laser = read_lattice(path)
    K = int(laser.max()) + 1
    m, a, c = fit_sensor(p, laser, sub=24)
    t = tproxy(np.arctan2(p[:, 1], p[:, 0]))
    q = undo_motion(m, p, t)
    res_el = np.abs(cone_residual(q, laser, a, c)) * 1e3
    out = dict(n_points=int(len(p)), n_lasers=K, motion=m.tolist(),
               elev_resid_mrad=dict(zip(["p50", "p75", "p90", "p99"], np.percentile(res_el, [50, 75, 90, 99]).tolist())))
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(p)]
    th_true = np.zeros(len(p))
    u = np.zeros(len(p))
    cls, prev, since = [], [], []
    for s, e in zip(starts, ends):
        tk = np.unwrap(np.mod(np.arctan2(q[s:e, 1], q[s:e, 0]), 2 * np.pi))
        th_true[s:e] = tk
        n = np.maximum(np.round(np.diff(tk) / UNIT), 1).astype(int)
        u[s:e] = np.r_[0, np.cumsum(n)]
        sc, pv = 0, 0
        for nn in n:
            cls.append(min(nn, 40))
            prev.append(min(pv, 40))
            since.append(min(sc, 30))
            sc = 0 if nn % 2 == 1 else sc + nn
            pv = nn
    cls, prev, since = np.array(cls), np.array(prev), np.array(since)
    n_first = len(starts)
    out["step_class_bits"] = dict(h0=ent(cls) * len(cls) / len(p), h_prev=ent(cls, prev) * len(cls) / len(p),
                                  h_prev_since=ent(cls, np.c_[prev, since]) * len(cls) / len(p),
                                  adaptive_prev_since=adaptive_bits(cls, np.c_[prev, since]) * len(cls) / len(p))
    out["side_info_bits_per_point"] = float((5 * 16 + n_first * (16 + 2 * 16)) / len(p))   # motion, th0, cones
    if per_point:
        first = np.zeros(len(p), dtype=bool)
        first[starts] = True
        step_pp = np.zeros(len(p))
        step_pp[~first] = adaptive_codelen(cls, np.c_[prev, since])
        out["per_point"] = dict(step=step_pp, side=out["side_info_bits_per_point"], lateral={})
    out["posq"] = {}
    for posq in posqs:
        vox = np.round((p * 1000 + OFF_MM) / posq)
        cen = (vox * posq - OFF_MM) / 1000
        qd = undo_motion(m, cen, tproxy(np.arctan2(cen[:, 1], cen[:, 0])))
        pred = np.zeros(len(p))
        spr = np.ones(len(p))
        for s, e in zip(starts, ends):
            tk = th_true[s:e]
            nom = tk[0] + UNIT * u[s:e]
            td = nom + np.angle(np.exp(1j * (np.arctan2(qd[s:e, 1], qd[s:e, 0]) - nom)))
            off = td - UNIT * u[s:e]
            n_ = e - s
            if order == "raster":
                win = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(M, np.nan), off], M)[:n_]
            else:   # interleave_fire2: even returns first (previous even ones), odd returns see both sides
                pad = np.r_[np.full(M, np.nan), off, np.full(M, np.nan)]
                win = np.lib.stride_tricks.sliding_window_view(pad, 2 * M + 1)[:n_].copy()
                j = np.arange(n_)[:, None] + np.arange(-M, M + 1)[None]
                par_t = (np.arange(n_) % 2)[:, None]
                par_n = j % 2
                dec = (par_n < par_t) | ((par_n == par_t) & (j < np.arange(n_)[:, None]))
                win[~dec] = np.nan
            med = np.nanmedian(win, axis=1)
            if azpred == "kalman" and order == "raster":
                med = kalman_offsets(off, np.linalg.norm(cen[s:e], axis=1), posq)
            pr = med + UNIT * u[s:e]
            pr[0] = tk[0]
            pr = np.where(np.isfinite(pr), pr, tk[0] + UNIT * u[s:e])
            pred[s:e] = pr
            spr[s:e] = np.nan_to_num(np.nanmedian(np.abs(win - med[:, None]), axis=1), nan=1.0)
        err_az = np.angle(np.exp(1j * (pred - th_true)))
        dsen = np.c_[np.cos(pred), np.sin(pred), a[laser]]
        dsen /= np.linalg.norm(dsen, axis=1, keepdims=True)
        osen = np.c_[np.zeros(len(p)), np.zeros(len(p)), c[laser]]
        o = redo_motion(m, osen, t)
        d = redo_motion(np.r_[np.zeros(3), m[3:6]], dsen, t)              # rotate only
        s_true = ((p - o) * d).sum(1)
        xp = o + s_true[:, None] * d
        vp = np.round((xp * 1000 + OFF_MM) / posq)
        delta = np.clip(vox - vp, -2, 2).astype(int)
        vmin = (vp * posq - posq / 2 - OFF_MM) / 1000
        vmax = (vp * posq + posq / 2 - OFF_MM) / 1000
        lo, hi = slab(o, d, vmin, vmax)
        mid = o + (0.5 * (lo + hi))[:, None] * d
        frac = (mid * 1000 + OFF_MM) / posq - vp                         # in [-0.5, 0.5]
        fbin = np.clip(np.floor((frac + 0.5) * 6), 0, 5).astype(int)
        rbin = np.clip(np.floor(np.log2(np.maximum(s_true, 1.0))), 0, 5).astype(int)
        h = ent(delta, np.c_[fbin, rbin])
        # realistic: adaptive coder, delta factorised per axis (clipped to +-1 - see the 2026-12-08 correction below:
        # 5% of the points at posQ 4 need more; lateral_bits_full is the cost without clipping),
        # contexts: the axis's crossing bin, range bin, the spread of the decoded azimuth offsets in voxel units
        d1 = np.clip(vox - vp, -1, 1).astype(int)
        ubin = np.clip(np.floor(np.log2(np.maximum(spr / ((posq / 1000) / np.maximum(s_true, 0.5)), 1e-3) * 8)), 0, 4).astype(int)
        lat_pp = (adaptive_codelen(d1[:, 0], np.c_[fbin[:, 0], rbin, ubin]) +
                  adaptive_codelen(d1[:, 1], np.c_[fbin[:, 1], rbin, ubin, d1[:, 0] != 0]) +
                  adaptive_codelen(d1[:, 2], np.c_[fbin[:, 2], rbin, ubin, (d1[:, 0] != 0) | (d1[:, 1] != 0)]))
        h_fact = float(lat_pp.mean())
        # 2026-12-08 correction: d1 clips the correction to +-1, but 5% of the points at posQ 4 (16% beyond 20 m) have
        # a larger one on some axis (the earlier note "+-2 is < 0.1%" was wrong); those points cannot be rebuilt from
        # d1. The full cost codes each axis in +-15 with the same contexts (beyond: 16-bit escape, negligible).
        dfull = np.clip(vox - vp, -15, 15).astype(int)
        nz0, nz01 = dfull[:, 0] != 0, (dfull[:, 0] != 0) | (dfull[:, 1] != 0)
        lat_full_pp = (adaptive_codelen(dfull[:, 0], np.c_[fbin[:, 0], rbin, ubin]) +
                       adaptive_codelen(dfull[:, 1], np.c_[fbin[:, 1], rbin, ubin, nz0]) +
                       adaptive_codelen(dfull[:, 2], np.c_[fbin[:, 2], rbin, ubin, nz01]) +
                       16.0 * (np.abs(vox - vp) > 15).sum(1))
        h_full = float(lat_full_pp.mean())
        esc1 = float((np.abs(vox - vp) > 1).any(1).mean())
        if per_point:
            out["per_point"]["lateral"][f"{posq:g}"] = lat_full_pp
        # L04 in the lattice coder (2026-12-08): the previous firing's correction of the same laser as extra context
        first_l = np.zeros(len(p), dtype=bool)
        first_l[starts] = True
        pd = np.where(first_l[:, None], 2, np.r_[np.zeros((1, 3), dtype=int), d1[:-1]])        # 2 = no previous
        h_prev = (adaptive_bits(d1[:, 0], np.c_[fbin[:, 0], rbin, ubin, pd[:, 0]]) +
                  adaptive_bits(d1[:, 1], np.c_[fbin[:, 1], rbin, ubin, d1[:, 0] != 0, pd[:, 1]]) +
                  adaptive_bits(d1[:, 2], np.c_[fbin[:, 2], rbin, ubin, (d1[:, 0] != 0) | (d1[:, 1] != 0), pd[:, 2]]))
        anyprev = (pd != 0).any(1).astype(int)
        h_prev_any = (adaptive_bits(d1[:, 0], np.c_[fbin[:, 0], rbin, ubin, anyprev]) +
                      adaptive_bits(d1[:, 1], np.c_[fbin[:, 1], rbin, ubin, d1[:, 0] != 0, anyprev]) +
                      adaptive_bits(d1[:, 2], np.c_[fbin[:, 2], rbin, ubin, (d1[:, 0] != 0) | (d1[:, 1] != 0), anyprev]))
        same_sign = float(np.mean((d1[1:] != 0).any(1) & (d1[:-1] != 0).any(1) & ~first_l[1:]))
        out["posq"][f"{posq:g}"] = dict(
            az_err_mrad=dict(zip(["p50", "p90"], np.percentile(np.abs(err_az) * 1e3, [50, 90]).tolist())),
            delta_nonzero=float((delta != 0).any(1).mean()), lateral_bits=h,
            lateral_bits_no_ctx=ent(delta), lateral_bits_adaptive=adaptive_bits(delta, np.c_[fbin, rbin]),
            lateral_bits_fact=h_fact, lateral_bits_fact_prev=h_prev, lateral_bits_fact_prevany=h_prev_any,
            lateral_nonzero_consecutive=same_sign, lateral_bits_full=h_full, lateral_beyond1=esc1)
    return out


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--order", default="raster", choices=["raster", "interleave_fire2"])
    ap.add_argument("--azpred", default="median", choices=["median", "kalman"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[::args.stride][: args.frames]
    res = {}
    for f in files:
        r = frame_analysis(str(f), args.posq, args.M, args.order, azpred=args.azpred)
        res[f.stem] = r
        print(f.stem, json.dumps(dict(elev50=round(r["elev_resid_mrad"]["p50"], 4), cls=round(r["step_class_bits"]["h_prev_since"], 3),
                                      side=round(r["side_info_bits_per_point"], 4),
                                      **{f"q{k}": dict(az50=round(v["az_err_mrad"]["p50"], 4), nz=round(v["delta_nonzero"], 3),
                                                       lat=round(v["lateral_bits"], 3)) for k, v in r["posq"].items()})), flush=True)
    R = list(res.values())
    summ = dict(elev_p50=float(np.mean([r["elev_resid_mrad"]["p50"] for r in R])),
                step_class_bits=float(np.mean([r["step_class_bits"]["h_prev_since"] for r in R])),
                step_class_bits_adaptive=float(np.mean([r["step_class_bits"]["adaptive_prev_since"] for r in R])),
                step_class_bits_h0=float(np.mean([r["step_class_bits"]["h0"] for r in R])),
                side_info_bits=float(np.mean([r["side_info_bits_per_point"] for r in R])))
    for k in R[0]["posq"]:
        summ[f"q{k}"] = {mm: float(np.mean([r["posq"][k][mm] for r in R])) for mm in ["delta_nonzero", "lateral_bits", "lateral_bits_no_ctx", "lateral_bits_adaptive", "lateral_bits_fact", "lateral_bits_fact_prev", "lateral_bits_fact_prevany", "lateral_nonzero_consecutive", "lateral_bits_full", "lateral_beyond1"]}
        summ[f"q{k}"]["az_err_p50"] = float(np.mean([r["posq"][k]["az_err_mrad"]["p50"] for r in R]))
    print("summary", json.dumps(summ), flush=True)
    if args.out:
        o = ROOT / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(dict(frames=res, summary=summ, M=args.M, order=args.order), indent=1))


if __name__ == "__main__":
    main()
