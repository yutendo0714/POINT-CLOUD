"""L10 first pass (proposal 2026-12-07, HB-103): can the decoder infer which firing each octree node holds (the ray
prior's side information, 0.45-0.62 bit / point when sent up front, ANA-0010 / EXP-0147) by matching the decoded nodes
of one level to the firing lattice jointly along each laser, and what does correcting the inference cost?

Setting (parallel octree, as EXP-0147): every node at level B-k is decoded (cells of s = 2^k voxels); the decoder
knows the sensor model (motion, cones; side information) and the node cells only. Per laser (the nearest cone to the
node centre), nodes ordered by sensor azimuth:
  phase     the firing lattice's phase per node: circular mean of the node centres' azimuth modulo the 0.09-deg
            unit over +-W nodes (all decoded at this level, both sides; unweighted)
  candidates  lattice azimuths inside the node's angular extent (+- tol)
  indep     each node alone: the candidate nearest to its centre
  joint     Viterbi along the laser: consecutive nodes' firings strictly increase (one return per firing), the gap in
            units with the empirical prior of the frame (a small table, side information)
  cost      the correction (true firing - inferred, clipped to +-3) with an adaptive coder, context = candidate count
            (bits per node), over the 1-to-1 nodes; multi-voxel nodes take part in the matching as one return
  accuracy  "acc": the lattice point nearest to the true azimuth was chosen (lenient: any phase has one within half a
            unit); "within025": the chosen firing is within 0.25 units of the true azimuth (the ray is right)
Reference: the same information sent up front (step classes, absolute rounding as fire_keys): 0.62 bit / point
(ANA-0010); sequential decoding with the previous point exact (l04_phase.py P5L): 0.21 / 0.50 bit / cell (k = 1 / 2).

  source env/activate.sh
  python scripts/analysis/l10_joint_matching.py --frames 10 --stride 400 --posq 4 16 --k 1 2 \
      --out outputs/runs/FIRSTPASS/l10_joint_matching.json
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

OFF_MM = 131072.0
UNIT = math.radians(0.09)
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"
RBINS = np.array([5.0, 10.0, 20.0, 40.0])
DMAX = 4                                   # candidates d in [-DMAX, DMAX] around the centre's nearest lattice point


def to_sensor(m, x):
    return undo_motion(m, x, tproxy(np.arctan2(x[:, 1], x[:, 0])))


def viterbi(cand_az, valid, logp_gap, gmax):
    """cand_az: (L, n, C) candidate azimuths (rad, unwrapped along each laser), valid: (L, n, C); nodes padded
    (valid all False = no node). Returns the chosen candidate index (L, n)."""
    Lz, n, C = cand_az.shape
    score = np.where(valid[:, 0], 0.0, -np.inf)
    back = np.zeros((Lz, n, C), dtype=np.int64)
    last_score = score.copy()
    has_prev = valid[:, 0].any(1)
    prev_az = cand_az[:, 0]
    for i in range(1, n):
        vi = valid[:, i]
        node = vi.any(1)
        gap = np.round((cand_az[:, i][:, None, :] - prev_az[:, :, None]) / UNIT).astype(np.int64)   # (L, Cprev, C)
        tr = np.where((gap >= 1) & (gap <= gmax), logp_gap[np.clip(gap, 0, gmax)], np.where(gap > gmax, logp_gap[gmax] - 0.5 * (gap - gmax), -1e3))
        tot = last_score[:, :, None] + tr                                                          # (L, Cprev, C)
        best = tot.argmax(1)
        new = np.take_along_axis(tot, best[:, None, :], 1)[:, 0]
        new = np.where(vi, new, -np.inf)
        new = np.where(has_prev[:, None], new, np.where(vi, 0.0, -np.inf))
        back[:, i] = best
        # lasers without a node at i keep their state
        last_score = np.where(node[:, None], new, last_score)
        prev_az = np.where(node[:, None], cand_az[:, i], prev_az)
        has_prev |= node
        back[:, i] = np.where(node[:, None], best, -1)
    # backtrack
    choice = np.zeros((Lz, n), dtype=np.int64)
    cur = last_score.argmax(1)
    for i in range(n - 1, -1, -1):
        node = valid[:, i].any(1)
        choice[:, i] = np.where(node, cur, 0)
        b = back[:, i][np.arange(Lz), cur]
        cur = np.where(node & (b >= 0), b, cur)
    return choice


def frame_stats(path, fi, posq, k, sens, W, tol):
    p, laser_true = read_lattice(path)
    m, a, c = sens["m"][fi], sens["a"][fi], sens["c"][fi]
    K = int(np.isfinite(a).sum())
    a, c = np.nan_to_num(a[:K]), np.nan_to_num(c[:K])
    s = 1 << k
    q = np.round((p * 1000 + OFF_MM) / posq).astype(np.int64)
    cell = q >> k
    ck = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
    uc, first, inv = np.unique(ck, return_index=True, return_inverse=True)
    nvox = np.array([len(np.unique((q[inv == i, 0] << 42) | (q[inv == i, 1] << 21) | q[inv == i, 2])) for i in []])
    vkey = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, vfirst = np.unique(vkey, return_index=True)
    vox_cell = inv[vfirst]
    nv = np.bincount(vox_cell, minlength=len(uc))                 # distinct voxels per node
    one = nv == 1
    cells = np.stack([(uc >> 42) & ((1 << 21) - 1), (uc >> 21) & ((1 << 21) - 1), uc & ((1 << 21) - 1)], 1)
    n = len(uc)
    cen = ((cells.astype(np.float64) * s + (s - 1) / 2.0) * posq - OFF_MM) / 1000.0
    qs = to_sensor(m, cen)
    rho = np.hypot(qs[:, 0], qs[:, 1])
    las = np.abs(qs[:, 2:3] - (a[None] * rho[:, None] + c[None])).argmin(1)
    phc = np.arctan2(qs[:, 1], qs[:, 0])
    # angular extent of each node (sensor frame), relative to its centre
    dl, dh = np.full(n, np.inf), np.full(n, -np.inf)
    for cn in np.array([[i, j, l] for i in (0, 1) for j in (0, 1) for l in (0, 1)], dtype=np.float64):
        xc = (((cells.astype(np.float64) * s) + cn * s - 0.5) * posq - OFF_MM) / 1000.0
        qc = to_sensor(m, xc)
        dd = np.angle(np.exp(1j * (np.arctan2(qc[:, 1], qc[:, 0]) - phc)))
        dl, dh = np.minimum(dl, dd), np.maximum(dh, dd)
    hw = 0.5 * (dh - dl) / UNIT                                    # half-width in units
    # truth: the sensor azimuth of the node's (first) return
    pt = p[first]
    qt = to_sensor(m, pt)
    pht = np.arctan2(qt[:, 1], qt[:, 0])
    # order: per laser by azimuth in [0, 2 pi) (the sweep starts at the forward direction)
    az = np.mod(phc, 2 * np.pi)
    order = np.lexsort((az, las))
    Ls = las[order]
    starts = np.r_[0, np.where(np.diff(Ls) != 0)[0] + 1]
    ends = np.r_[starts[1:], n]
    nmax = int((ends - starts).max())
    Lz = len(starts)
    # unwrapped centre azimuth along each laser
    phu = np.zeros(n)
    for st, en in zip(starts, ends):
        idx = order[st:en]
        phu[idx] = np.unwrap(az[idx])
    # phase: weighted circular mean over +-W nodes of the same laser
    wgt = np.ones(n)                 # unweighted (down-weighting wide nodes leaves near nodes without a phase)
    z = wgt * np.exp(1j * 2 * np.pi * phu / UNIT)
    theta = np.zeros(n)
    for st, en in zip(starts, ends):
        idx = order[st:en]
        cs = np.r_[0, np.cumsum(z[idx])]
        j = np.arange(len(idx))
        lo, hi = np.maximum(j - W, 0), np.minimum(j + W + 1, len(idx))
        theta[idx] = np.angle(cs[hi] - cs[lo]) / (2 * np.pi) * UNIT
    # candidates d in [-DMAX, DMAX] around the centre's nearest lattice point
    Nc = np.round((phu - theta) / UNIT)
    base = theta + Nc * UNIT
    d = np.arange(-DMAX, DMAX + 1)
    cand = base[:, None] + d[None] * UNIT                          # (n, C)
    rel = cand - phu[:, None]
    valid = (rel >= dl[:, None] - tol * UNIT) & (rel <= dh[:, None] + tol * UNIT)
    nocand = ~valid.any(1)
    valid[nocand, DMAX] = True                                     # keep the nearest lattice point
    ncand = valid.sum(1)
    # truth in the same frame of reference
    pht_u = phu + np.angle(np.exp(1j * (pht - phc)))
    d_true = np.round((pht_u - base) / UNIT).astype(np.int64)
    # independent: the candidate nearest to the centre
    dist = np.where(valid, np.abs(rel), np.inf)
    d_ind = d[dist.argmin(1)]
    # joint: Viterbi with the frame's empirical gap prior (between consecutive nodes of a laser, true firings)
    true_az = base + d_true * UNIT
    gaps = []
    for st, en in zip(starts, ends):
        idx = order[st:en]
        gaps.append(np.round(np.diff(true_az[idx]) / UNIT).astype(np.int64))
    gaps = np.concatenate(gaps)
    gmax = 12
    hist = np.bincount(np.clip(gaps, 0, gmax), minlength=gmax + 1).astype(np.float64)[: gmax + 1] + 0.5
    hist[0] = 1e-3
    logp_gap = np.log(hist / hist.sum())
    CA = np.zeros((Lz, nmax, len(d)))
    VA = np.zeros((Lz, nmax, len(d)), dtype=bool)
    slot = np.zeros(n, dtype=np.int64)
    lid = np.zeros(n, dtype=np.int64)
    for li, (st, en) in enumerate(zip(starts, ends)):
        idx = order[st:en]
        CA[li, : len(idx)] = cand[idx]
        VA[li, : len(idx)] = valid[idx]
        slot[idx] = np.arange(len(idx))
        lid[idx] = li
    ch = viterbi(CA, VA, logp_gap, gmax)
    d_joint = d[ch[lid, slot]]
    out = dict(n_nodes=int(n), share_one=float(one.mean()), laser_right=float((las == laser_true[first]).mean()),
               cand_mean=float(ncand[one].mean()), cand1=float((ncand[one] == 1).mean()),
               true_in_cand=float(valid[np.arange(n), np.clip(d_true + DMAX, 0, 2 * DMAX)][one].mean()),
               gap_hist=(hist / hist.sum()).round(4).tolist())
    ctxc = np.minimum(ncand, 4)
    # the phase itself: is the true azimuth within 0.2 units of the estimated lattice?
    ph_err = np.abs(np.angle(np.exp(1j * 2 * np.pi * (pht_u - base) / UNIT))) / (2 * np.pi)
    out["phase_ok"] = float((ph_err < 0.2)[one].mean())
    out["phase_err_p50_units"] = float(np.median(ph_err[one]))
    for name, dh_ in (("indep", d_ind), ("joint", d_joint)):
        e = np.clip(d_true - dh_, -3, 3)
        sel = one[order]
        az_err = np.abs(pht_u - (base + dh_ * UNIT)) / UNIT                # chosen firing vs the true azimuth (units)
        out[f"{name}_acc"] = float((e == 0)[one].mean())                  # nearest lattice point chosen (lenient)
        out[f"{name}_within025"] = float((az_err < 0.25)[one].mean())     # strict: the chosen ray is right
        out[f"{name}_azerr_p50_mrad"] = float(np.median(az_err[one]) * UNIT * 1e3)
        out[f"{name}_bits"] = adaptive_bits(e[order][sel], ctxc[order][sel])
    # by range
    rb = np.searchsorted(RBINS, np.linalg.norm(cen, axis=1))
    az_ok = lambda dh_: np.abs(pht_u - (base + dh_ * UNIT)) / UNIT < 0.25     # noqa: E731
    out["by_range"] = {str(g): dict(share=float(((rb == g) & one).sum() / one.sum()),
                                    cand=float(ncand[(rb == g) & one].mean()),
                                    phase_ok=float((ph_err < 0.2)[(rb == g) & one].mean()),
                                    indep_within025=float(az_ok(d_ind)[(rb == g) & one].mean()),
                                    joint_within025=float(az_ok(d_joint)[(rb == g) & one].mean()))
                       for g in range(len(RBINS) + 1) if ((rb == g) & one).sum() > 100}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--W", type=int, default=8)
    ap.add_argument("--tol", type=float, default=0.15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    z = np.load(CACHE / "08.npz")
    sens = dict(m=z["m"], a=z["a"], c=z["c"])
    res = {}
    for q in args.posq:
        for k in args.k:
            rows = [frame_stats(str(files[fi]), fi, q, k, sens, args.W, args.tol) for fi in sel]
            keys = [kk for kk in rows[0] if kk not in ("by_range", "gap_hist")]
            summ = {kk: float(np.mean([r[kk] for r in rows])) for kk in keys}
            summ["by_range"] = {g: {kk: float(np.mean([r["by_range"][g][kk] for r in rows if g in r["by_range"]]))
                                    for kk in rows[0]["by_range"][g]} for g in rows[0]["by_range"]}
            summ["gap_hist_frame0"] = rows[0]["gap_hist"]
            res[f"q{q:g}_k{k}"] = summ
            print(f"posQ {q:g} k {k} (s {1 << k}):", json.dumps({kk: round(v, 3) for kk, v in summ.items()
                                                              if not isinstance(v, (dict, list))}), flush=True)
            for g, v in summ["by_range"].items():
                print(f"   r{g}:", json.dumps({kk: round(x, 3) for kk, x in v.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(W=args.W, tol=args.tol, results=res), indent=1))


if __name__ == "__main__":
    main()
