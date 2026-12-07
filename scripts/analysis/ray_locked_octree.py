"""ANA-0010 (4): the octree's fine levels with a ray prior reconstructed from the level's own decoded nodes.

When level b's children are coded, every node of level b is known - including the nodes of the *later* firings
of the same laser. So the decoder can rebuild each node's ray from decoded data only:
  - laser: the cone passing closest to the node centre (side information: the 64 cones + motion);
  - azimuth: the firing grid of that laser, locked to the neighbouring nodes on both sides: median over the
    W nodes before and after (excluding the node itself) of (node-centre sensor azimuth - unit * u) + unit * u_j.
    (u = the 0.09-deg unit count; here taken from the true points as the step classes. The decoder could infer most
    of them from the fine nodes themselves when a node is narrower than half a unit; not counted.)
The predicted ray crosses the node; the children it passes through (8-bit mask) and the child of the segment's
midpoint are the feature. Reported per level: H(child occupancy) | cone bin (cone_prior.py) and | ray crossing
(mask, midpoint child) for the same nodes, in bits per node (nodes of one point; empirical entropies per frame).

  python scripts/analysis/ray_locked_octree.py --frames 10 --stride 400 --posq 4
  --mode phase: no step classes, the nearest lattice point to the node centre (phase from the neighbours' centres);
  --mode soft (L10, 2026-12-07): no step classes, every lattice azimuth inside the node's angular extent is a
  candidate; context = the union of the children the candidates' rays cross + the candidate count.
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.sensor import fit_sensor, read_lattice, redo_motion, tproxy, undo_motion  # noqa: E402
from ray_model import ent, slab  # noqa: E402

OFF_MM = 131072.0
UNIT = np.radians(0.09)


def frame(path, posq, levels, B, W, mode="classes"):
    p, laser = read_lattice(path)
    m, a, c = fit_sensor(p, laser, sub=24)
    t = tproxy(np.arctan2(p[:, 1], p[:, 0]))
    q = undo_motion(m, p, t)
    starts = np.r_[0, np.where(np.diff(laser) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(p)]
    u = np.zeros(len(p))
    th_true = np.zeros(len(p))
    for s, e in zip(starts, ends):
        tk = np.unwrap(np.mod(np.arctan2(q[s:e, 1], q[s:e, 0]), 2 * np.pi))
        th_true[s:e] = tk
        u[s:e] = np.r_[0, np.cumsum(np.maximum(np.round(np.diff(tk) / UNIT), 1))]
    vox = np.round((p * 1000 + OFF_MM) / posq).astype(np.int64)
    out = {}
    for b in levels:
        sh = B - b
        node = vox >> sh
        key = (node[:, 0] << 42) | (node[:, 1] << 21) | node[:, 2]
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        child = (vox >> (sh - 1)) & 1
        oct_ = child[:, 0] * 4 + child[:, 1] * 2 + child[:, 2]
        occ = np.zeros(len(uk), dtype=np.int64)
        np.bitwise_or.at(occ, inv, (1 << oct_).astype(np.int64))
        size = (1 << sh) * posq / 1000.0
        lo = (node.astype(np.float64) * (1 << sh) * posq - posq / 2 - OFF_MM) / 1000.0      # per point: its node
        cen = lo + size / 2
        tc = tproxy(np.arctan2(cen[:, 1], cen[:, 0]))
        qc = undo_motion(m, cen, tc)
        rc = np.hypot(qc[:, 0], qc[:, 1])
        # laser of the node from the nearest cone (decodable); keep points whose nearest cone is their own laser
        g = np.abs(qc[:, 2:3] - (a[None] * rc[:, None] + c[None]))
        kc = g.argmin(1)
        # azimuth from the neighbouring nodes of the same laser, both sides, excluding the point's own node
        pred = np.full(len(p), np.nan)
        phase_all = np.full(len(p), np.nan)
        thn_all = np.full(len(p), np.nan)
        for s, e in zip(starts, ends):
            ref = th_true[s] + UNIT * u[s:e]
            thn = ref + np.angle(np.exp(1j * (np.arctan2(qc[s:e, 1], qc[s:e, 0]) - ref)))
            off = thn - UNIT * u[s:e]
            n = e - s
            pad = np.r_[np.full(W, np.nan), off, np.full(W, np.nan)]
            win = np.lib.stride_tricks.sliding_window_view(pad, 2 * W + 1)[:n].copy()
            win[:, W] = np.nan                                                  # exclude the node itself
            same_node = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(W, -1), inv[s:e], np.full(W, -1)], 2 * W + 1)[:n]
            win[same_node == inv[s:e, None]] = np.nan                          # and other points of the same node
            if mode == "classes":
                pred[s:e] = np.nanmedian(win, axis=1) + UNIT * u[s:e]
            else:   # "phase" / "soft": no step classes - the unit lattice's local phase from the neighbours' centres
                ph = np.exp(2j * np.pi * thn / UNIT)
                padp = np.r_[np.full(W, np.nan + 0j), ph, np.full(W, np.nan + 0j)]
                wp = np.lib.stride_tricks.sliding_window_view(padp, 2 * W + 1)[:n].copy()
                wp[:, W] = np.nan
                wp[same_node == inv[s:e, None]] = np.nan
                z = np.nansum(np.where(np.isnan(wp), 0, wp), axis=1)
                phase = np.angle(z) / (2 * np.pi) * UNIT                     # lattice offset in [-unit/2, unit/2)
                k_ = np.round((thn - phase) / UNIT)
                pred[s:e] = np.where(np.abs(z) > 0, phase + k_ * UNIT, np.nan)
                if mode == "soft":
                    phase_all[s:e] = np.where(np.abs(z) > 0, phase, np.nan)
                    thn_all[s:e] = thn
        okp = np.isfinite(pred) & (kc == laser)
        d_s = np.c_[np.cos(pred), np.sin(pred), a[laser]]
        d_s /= np.linalg.norm(d_s, axis=1, keepdims=True)
        o_s = np.c_[np.zeros(len(p)), np.zeros(len(p)), c[laser]]
        o = redo_motion(m, o_s, t)
        d = redo_motion(np.r_[np.zeros(3), m[3:6]], d_s, t)
        tin, tout = slab(o, d, lo, lo + size)
        hit = okp & (tout > tin)
        # children crossed: sample the segment at 9 points
        mask = np.zeros(len(p), dtype=np.int64)
        for f in np.linspace(0.05, 0.95, 9):
            x = o + (tin + f * (tout - tin))[:, None] * d
            rel = np.clip(((x - lo) / size >= 0.5).astype(int), 0, 1)
            mask |= np.where(hit, 1 << (rel[:, 0] * 4 + rel[:, 1] * 2 + rel[:, 2]), 0)
        xm = o + (0.5 * (tin + tout))[:, None] * d
        relm = ((xm - lo) / size >= 0.5).astype(int)
        midc = np.where(hit, relm[:, 0] * 4 + relm[:, 1] * 2 + relm[:, 2], 8)
        soft = {}
        if mode == "soft":
            # every lattice azimuth inside the node's angular extent is a candidate firing (no side information);
            # context = the union of the children their rays cross + the number of candidates
            hw = (size / 2) * (np.abs(np.sin(thn_all)) + np.abs(np.cos(thn_all))) / np.maximum(rc, 0.5)
            k0 = np.round((thn_all - phase_all) / UNIT)
            umask = np.zeros(len(p), dtype=np.int64)
            ncand = np.zeros(len(p), dtype=np.int64)
            truth_in = np.zeros(len(p), dtype=bool)
            for dk in range(-4, 5):
                az_c = phase_all + (k0 + dk) * UNIT
                inside = np.isfinite(az_c) & (np.abs(az_c - thn_all) <= hw + 0.15 * UNIT)
                d_c = np.c_[np.cos(az_c), np.sin(az_c), a[laser]]
                d_c /= np.linalg.norm(d_c, axis=1, keepdims=True)
                d_c = redo_motion(np.r_[np.zeros(3), m[3:6]], np.nan_to_num(d_c), t)
                ti, to = slab(o, d_c, lo, lo + size)
                hc = inside & (to > ti) & (kc == laser)
                for f in np.linspace(0.05, 0.95, 9):
                    x = o + (ti + f * (to - ti))[:, None] * d_c
                    rel = np.clip(((x - lo) / size >= 0.5).astype(int), 0, 1)
                    umask |= np.where(hc, 1 << (rel[:, 0] * 4 + rel[:, 1] * 2 + rel[:, 2]), 0)
                ncand += hc
                truth_in |= hc & (np.abs(np.angle(np.exp(1j * (az_c - th_true)))) < 0.25 * UNIT)
            soft = dict(umask=umask, ncand=np.minimum(ncand, 4), truth_in=truth_in)
        # cone bin as in cone_prior.py (height of the laser's cone at the node centre column)
        fcone = np.clip(((a[kc] * rc + c[kc]) - (qc[:, 2] - size / 2)) / size, -0.01, 1.01)
        cbin = np.clip((fcone * 8).astype(int), 0, 7)
        # one sample per node: its first point; nodes with a single point
        first = np.zeros(len(uk), dtype=np.int64)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        sel = first[cnt == 1]
        sym = occ[inv[sel]]
        out[b] = dict(n=int(len(sel)), hit=float(hit[sel].mean()),
                      crossed=float(np.mean([bin(v).count("1") for v in mask[sel][:20000]])),
                      H_cone=ent(sym, cbin[sel]), H_ray=ent(sym, np.c_[mask[sel], midc[sel]]),
                      H_ray_cone=ent(sym, np.c_[mask[sel], midc[sel], cbin[sel]]),
                      az_err50=float(np.nanmedian(np.abs(np.angle(np.exp(1j * (pred - th_true))))[sel]) * 1e3))
        if soft:
            out[b].update(H_soft=ent(sym, np.c_[soft["umask"][sel], soft["ncand"][sel]]),
                          H_soft_cone=ent(sym, np.c_[soft["umask"][sel], soft["ncand"][sel], cbin[sel]]),
                          ncand=float(soft["ncand"][sel].mean()), cand1=float((soft["ncand"][sel] == 1).mean()),
                          truth_in=float(soft["truth_in"][sel].mean()),
                          crossed_soft=float(np.mean([bin(v).count("1") for v in soft["umask"][sel][:20000]])))
    return out


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--W", type=int, default=8)
    ap.add_argument("--mode", default="classes", choices=["classes", "phase", "soft"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    B = {4.0: 16, 16.0: 14, 64.0: 12}[args.posq]
    levels = [b for b in (12, 13, 14, 15) if b < B]
    files = sorted((ROOT / "data/semantickitti/sequences" / args.seq / "velodyne").glob("*.bin"))[::args.stride][: args.frames]
    acc = {}
    for f in files:
        for b, v in frame(str(f), args.posq, levels, B, args.W, args.mode).items():
            acc.setdefault(b, []).append(v)
        print(f.stem, " ".join(f"b{b}: cone {v['H_cone']:.2f} ray {v['H_ray']:.2f} both {v['H_ray_cone']:.2f}" for b, v in
                               ((b, acc[b][-1]) for b in levels)), flush=True)
    summ = {}
    for b, vs in acc.items():
        w = np.array([v["n"] for v in vs], dtype=np.float64)
        summ[b] = {k: float(np.average([v[k] for v in vs], weights=w)) for k in vs[0] if k != "n"}
        d = summ[b]
        print(f"b{b}: single-point nodes, ray hits its node {d['hit']:.2f}, children crossed {d['crossed']:.2f}, "
              f"azimuth error p50 {d['az_err50']:.3f} mrad; H(child) | cone {d['H_cone']:.3f} | ray {d['H_ray']:.3f} "
              f"| ray + cone {d['H_ray_cone']:.3f} bits/node" +
              (f" | soft {d['H_soft']:.3f} soft + cone {d['H_soft_cone']:.3f} (candidates {d['ncand']:.2f}, single "
               f"{d['cand1']:.2f}, truth among them {d['truth_in']:.3f}, children crossed {d['crossed_soft']:.2f})"
               if "H_soft" in d else ""), flush=True)
    if args.out:
        o = ROOT / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
