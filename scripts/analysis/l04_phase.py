"""L04 first pass (proposal 2026-12-07, HB-97; with L05 / L13 / L10): is the fine quantisation phase inside coarse
cells cheaper to code as a periodic signal on a graph, and does a phase advance corrected by the sensor geometry
(d_ij) predict it?

Setup as EXP-A (ANA-0011): voxels at posQ; coarse cells = octree nodes k levels up (s = 2^k voxels per axis: 2, 4,
8, 16). The decoder knows every coarse cell. Cells holding exactly one voxel ("1-to-1") carry a phase
delta = voxel - s * cell in [0, s)^3. The 1-to-1 flag is chosen from the truth here (diagnostic); its cost over all
cells is reported separately ("flag"). Phases are coded in scan order (laser = the nearest cone to the cell centre,
then the sensor azimuth of the cell centre: both from the coarse cells, decodable). Every scheme is counted with the
same exact adaptive coder (ray_model.adaptive_bits: KT counts in coding order, learning cost included), axes in turn
with the earlier axes as context.
  P0          independent
  P1 / P2 / P2c   Euclidean graph (nearest earlier 1-to-1 cell): ordinary difference / periodic difference (mod s) /
                  the neighbour's phase as context (conditioning generalises any difference)
  P3 / P3p / P3c  scanline graph (previous 1-to-1 cell of the same laser), same three
  P4 / P4p / P4c  cross-ring graph (nearest cell of the laser above), same three
  PMp / PRp   controls: periodic DPCM in Morton order, periodic difference to a random earlier cell
  P5p / P5c   phase predicted by the geometry-corrected advance d_ij: the previous scan point (decoded exactly), moved
              along laser k's cone by the whole number of 0.09-deg firing units nearest to cell j's azimuth, at the
              same range; periodic difference / as context
  P5r         ray coding (L10 / L13, sequential): the ray of P5 through cell j; the index of the true voxel among the
              voxels the ray traverses inside the cell (context: the index predicted from the previous point's range
              and the number of traversed voxels) + the per-axis lateral correction
  P6p         lifting on the scanline with periodic arithmetic (even cells DPCM, odd cells from both chain neighbours)
  flag        the 1-to-1 flag over all cells (context: range bin), in bits per 1-to-1 cell
Reference: the bits EXP-0123 spends on the subtree of the same cells (its levels B-k .. B-1), --model; read
from the cache of cache_node_bits.py (run it first).

  source env/activate.sh
  python scripts/analysis/l04_phase.py --frames 10 --stride 400 --posq 4 --k 1 2 3 4 --model EXP-0123 \
      --out outputs/runs/FIRSTPASS/l04_phase_q4.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.lattice.sensor import read_lattice, redo_motion, tproxy, undo_motion  # noqa: E402
from cache_node_bits import load_node_bits, subtree_bits  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

OFF_MM = 131072.0
UNIT = math.radians(0.09)
CACHE = ROOT / "outputs" / "cache" / "kitti_sensor"
RBINS = np.array([5.0, 10.0, 20.0, 40.0])


def per_axis_bits(sym, ctx_extra=None, shift=0):
    """Bits per cell, axes coded in turn, context = earlier axes (their top bits: >> shift, to keep the number of
    contexts small for s >= 8) + one extra context array per axis."""
    total = 0.0
    for a in range(3):
        ctx = [sym[:, b] >> shift for b in range(a)]
        if ctx_extra is not None:
            ctx.append(ctx_extra[a])
        total += adaptive_bits(sym[:, a], np.stack(ctx, 1) if ctx else None)
    return total


def morton_key(v):
    x = v.astype(np.uint64)
    out = np.zeros(len(v), dtype=np.uint64)
    for bit in range(21):
        for ax in range(3):
            out |= ((x[:, ax] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + (2 - ax))
    return out


def to_sensor(m, x):
    """File frame (metres) -> sensor frame (motion undone, time from the file azimuth)."""
    return undo_motion(m, x, tproxy(np.arctan2(x[:, 1], x[:, 0])))


def to_file(m, q, iters=3):
    """Sensor frame -> file frame; the time depends on the file azimuth of the result (fixed point)."""
    t = tproxy(np.arctan2(q[:, 1], q[:, 0]))
    for _ in range(iters):
        x = redo_motion(m, q, t)
        t = tproxy(np.arctan2(x[:, 1], x[:, 0]))
    return redo_motion(m, q, t)


def gspace(x, posq):
    """Metres -> voxel coordinates in which voxel v covers [v, v + 1) (as pcc.lattice.traversal)."""
    return (x * 1000.0 + OFF_MM) / posq + 0.5


def ray_code(o, D, lo, s, vstar, idx_hint):
    """Ray coding of the true voxel inside its cell (all in g-space; ray g(t) = o + t D, D unit).
    Returns (index among the traversed voxels, number of traversed voxels, lateral correction (n, 3), ok,
    predicted index)."""
    n = len(o)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / D
        t2 = (lo + s - o) / D
        tin = np.nanmax(np.where(D == 0, -np.inf, np.minimum(t1, t2)), 1)
        tout = np.nanmin(np.where(D == 0, np.inf, np.maximum(t1, t2)), 1)
        ok = tout > tin + 1e-6
        eps = 1e-7
        f_in = np.floor(o + (tin + eps)[:, None] * D)
        f_out = np.floor(o + (tout - eps)[:, None] * D)
        L = np.abs(f_out - f_in).sum(1).astype(np.int64) + 1
        # the true voxel: where the ray passes through it (if it does), else the projection of its centre
        a1 = (vstar - o) / D
        a2 = (vstar + 1 - o) / D
        vin = np.nanmax(np.where(D == 0, -np.inf, np.minimum(a1, a2)), 1)
        vout = np.nanmin(np.where(D == 0, np.inf, np.maximum(a1, a2)), 1)
        through = vout > vin
        tproj = ((vstar + 0.5 - o) * D).sum(1)
        ts = np.where(through, 0.5 * (vin + vout), tproj)
        ts = np.clip(ts, tin + eps, tout - eps)
        f_s = np.floor(o + ts[:, None] * D)
        idx = np.abs(f_s - f_in).sum(1).astype(np.int64)
        lat = (vstar - f_s).astype(np.int64)
        th = np.clip(idx_hint, tin + eps, tout - eps)
        f_h = np.floor(o + th[:, None] * D)
        idx_h = np.abs(f_h - f_in).sum(1).astype(np.int64)
    return idx, L, lat, ok, idx_h


def frame_stats(path, fi, posq, k, sens, run, rng):
    p, laser_true = read_lattice(path)
    m, a, c = sens["m"][fi], sens["a"][fi], sens["c"][fi]
    K = int(np.isfinite(a).sum())
    a, c = np.nan_to_num(a[:K]), np.nan_to_num(c[:K])
    s = 1 << k
    q = np.round((p * 1000 + OFF_MM) / posq).astype(np.int64)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, first = np.unique(key, return_index=True)
    vox = q[first]
    cell = vox >> k
    ck = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
    uc, inv, cnt = np.unique(ck, return_inverse=True, return_counts=True)
    cells_all = np.stack([(uc >> 42) & ((1 << 21) - 1), (uc >> 21) & ((1 << 21) - 1), uc & ((1 << 21) - 1)], 1)
    one_all = cnt == 1
    # 1-to-1 flag over all cells, context = range bin of the cell centre (decodable)
    cen_all = ((cells_all.astype(np.float64) * s + (s - 1) / 2.0) * posq - OFF_MM) / 1000.0
    rb_all = np.searchsorted(RBINS, np.linalg.norm(cen_all, axis=1))
    flag_bits_total = adaptive_bits(one_all.astype(int), rb_all) * len(uc)
    one = cnt[inv] == 1
    v1, c1 = vox[one], cell[one]
    delta = v1 - (c1 << k)
    n = len(delta)
    cen = ((c1.astype(np.float64) * s + (s - 1) / 2.0) * posq - OFF_MM) / 1000.0
    qs = to_sensor(m, cen)
    rho = np.hypot(qs[:, 0], qs[:, 1])
    las = np.abs(qs[:, 2:3] - (a[None] * rho[:, None] + c[None])).argmin(1)
    az = np.mod(np.arctan2(qs[:, 1], qs[:, 0]), 2 * np.pi)
    scan = np.lexsort((az, las))                                     # the coding order of the phases
    rank = np.empty(n, dtype=np.int64)
    rank[scan] = np.arange(n)
    rbin = np.searchsorted(RBINS, np.linalg.norm(cen, axis=1))
    res, aux = {}, {}

    shift = max(k - 2, 0)

    def code(sym, ctx=None):                                         # in scan order
        sym = sym[scan]
        ctx = None if ctx is None else [cc[scan] for cc in ctx]
        return per_axis_bits(sym, ctx, shift)

    def periodic(e):
        return np.mod(e, s)

    res["P0"] = code(delta)
    # scanline graph: previous 1-to-1 cell of the laser
    prev = np.full(n, -1)
    same = las[scan][1:] == las[scan][:-1]
    prev[scan[1:][same]] = scan[:-1][same]
    hp = prev >= 0
    dp = delta[np.maximum(prev, 0)]
    res["P3"] = code(np.where(hp[:, None], delta - dp, delta), [hp.astype(int)] * 3)
    res["P3p"] = code(np.where(hp[:, None], periodic(delta - dp), delta), [hp.astype(int)] * 3)
    res["P3c"] = code(delta, [np.where(hp, dp[:, ax], -1) for ax in range(3)])
    # Euclidean graph: nearest earlier (scan order) 1-to-1 cell among the 12 nearest
    tree = cKDTree(c1.astype(np.float64))
    _, nn = tree.query(c1.astype(np.float64), k=13)
    nn = nn[:, 1:]
    valid = (nn < n) & (rank[np.minimum(nn, n - 1)] < rank[:, None])
    first_ok = valid.argmax(1)
    he = valid.any(1)
    ne = np.where(he, nn[np.arange(n), first_ok], 0)
    de = delta[ne]
    res["P1"] = code(np.where(he[:, None], delta - de, delta), [he.astype(int)] * 3)
    res["P2"] = code(np.where(he[:, None], periodic(delta - de), delta), [he.astype(int)] * 3)
    res["P2c"] = code(delta, [np.where(he, de[:, ax], -1) for ax in range(3)])
    # cross-ring graph: nearest (azimuth) 1-to-1 cell of the laser above (earlier in scan order)
    keyA = las.astype(np.float64) * 10 + az
    sa = np.argsort(keyA)
    j0 = np.searchsorted(keyA[sa], (las - 1) * 10 + az)
    cand = np.stack([np.clip(j0 - 1, 0, n - 1), np.clip(j0, 0, n - 1)], 1)
    cidx = sa[cand]
    okc = las[cidx] == (las - 1)[:, None]
    dist = np.abs(az[cidx] - az[:, None]) + (~okc) * 9.0
    up = cidx[np.arange(n), dist.argmin(1)]
    hu = okc.any(1) & (dist.min(1) < 4 * UNIT)
    du = delta[up]
    res["P4"] = code(np.where(hu[:, None], delta - du, delta), [hu.astype(int)] * 3)
    res["P4p"] = code(np.where(hu[:, None], periodic(delta - du), delta), [hu.astype(int)] * 3)
    res["P4c"] = code(delta, [np.where(hu, du[:, ax], -1) for ax in range(3)])
    # controls: periodic DPCM in Morton order (coded in Morton order), random earlier cell
    mort = np.argsort(morton_key(c1), kind="stable")
    pm = np.empty(n, dtype=np.int64)
    pm[mort] = np.r_[-1, mort[:-1]]
    em = np.where((pm >= 0)[:, None], periodic(delta - delta[np.maximum(pm, 0)]), delta)
    res["PMp"] = per_axis_bits(em[mort], None, shift)
    rnd = scan[np.maximum(rank - 1 - rng.integers(0, 1000, n), 0)]
    hr = rank > 0
    res["PRp"] = code(np.where(hr[:, None], periodic(delta - delta[rnd]), delta), [hr.astype(int)] * 3)
    # geometry-corrected phase advance from the previous scan point (decoded exactly)
    P_prev = ((v1[np.maximum(prev, 0)].astype(np.float64)) * posq - OFF_MM) / 1000.0
    qp = to_sensor(m, P_prev)
    phi_p = np.arctan2(qp[:, 1], qp[:, 0])
    rho_p = np.hypot(qp[:, 0], qp[:, 1])
    phi_c = np.arctan2(qs[:, 1], qs[:, 0])
    dphi = np.angle(np.exp(1j * (phi_c - phi_p)))
    nstep = np.maximum(np.round(dphi / UNIT), 1)
    phi_hat = phi_p + nstep * UNIT
    # true firing step (diagnostic: how often the decodable choice is right)
    vt = (v1.astype(np.float64) * posq - OFF_MM) / 1000.0
    qt = to_sensor(m, vt)
    n_true = np.round(np.angle(np.exp(1j * (np.arctan2(qt[:, 1], qt[:, 0]) - phi_p))) / UNIT)
    aux["step_right"] = float((nstep == n_true)[hp].mean())
    aux["laser_right"] = float((las == laser_true[first[one]]).mean())
    qhat = np.stack([rho_p * np.cos(phi_hat), rho_p * np.sin(phi_hat), a[las] * rho_p + c[las]], 1)
    xhat = to_file(m, qhat)
    vhat = np.floor(gspace(xhat, posq)).astype(np.int64)
    dhat = vhat - (c1 << k)
    res["P5p"] = code(np.where(hp[:, None], periodic(delta - dhat), delta), [hp.astype(int)] * 3)
    res["P5c"] = code(delta, [np.where(hp, np.clip(dhat[:, ax], -1, s), -2) for ax in range(3)])
    # cells without a usable ray: coded with the cone context (T6 of EXP-A)
    zc = a[las] * rho + c[las]
    size = s * posq / 1000.0
    fz = np.clip(((zc - (qs[:, 2] - size / 2)) / size * s).astype(int), -1, s)
    aux["T6_cone"] = code(delta, [fz] * 3)

    def ray_bits(phi_ray, usable, rho_hint, tag):
        """Ray coding of the usable cells (scan order): index among the voxels the ray traverses in the cell
        (context: traversed count, where the range hint falls) + per-axis lateral correction (escape: raw phase if
        any |correction| > 3); the other cells with the cone context. Bits per 1-to-1 cell."""
        def on_ray(lam):
            return to_file(m, np.stack([lam * np.cos(phi_ray), lam * np.sin(phi_ray), a[las] * lam + c[las]], 1))
        go, gf = gspace(on_ray(rho - 0.3), posq), gspace(on_ray(rho + 0.3), posq)
        D = gf - go
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        t_hint = ((gspace(on_ray(rho_hint), posq) - go) * D).sum(1)
        idx, L, lat, okr, idx_h = ray_code(go, D, (c1 << k).astype(np.float64), float(s), v1.astype(np.float64),
                                           t_hint)
        use = (usable & okr)[scan]
        idx, L, lat, idx_h = idx[scan], L[scan], lat[scan], idx_h[scan]
        Lq = np.floor(np.log2(np.minimum(L, 3 * s)) * 2).astype(int)
        hpos = np.where(idx_h <= 0, 0, np.where(idx_h >= L - 1, 2, 1))
        b_idx = adaptive_bits((idx - idx_h)[use], np.stack([Lq[use], hpos[use]], 1)) if use.any() else 0.0
        lu = np.clip(lat[use], -3, 3)
        b_lat = sum(adaptive_bits(lu[:, ax], None if ax == 0 else lu[:, :ax]) for ax in range(3)) if use.any() else 0.0
        b_esc = float((np.abs(lat[use]) > 3).any(1).mean()) * 3 * k if use.any() else 0.0
        rest = ~use
        b_rest = per_axis_bits(delta[scan][rest], [fz[scan][rest]] * 3, shift) if rest.any() else 0.0
        aux[f"{tag}_use"] = float(use.mean())
        aux[f"{tag}_lat0"] = float((np.abs(lat[use]).sum(1) == 0).mean()) if use.any() else float("nan")
        aux[f"{tag}_L"] = float(L[use].mean()) if use.any() else float("nan")
        aux[f"{tag}_idx"] = float(b_idx)
        aux[f"{tag}_lat"] = float(b_lat + b_esc)
        return float(((b_idx + b_lat + b_esc) * use.sum() + b_rest * rest.sum()) / n), use

    # P5r: the ray at the naive step (from the previous point's own azimuth)
    res["P5r"], _ = ray_bits(phi_hat, hp, rho_p, "P5r")
    # P5L (L10, sequential matching without side information): the firing lattice's phase from the previous M
    # decoded points of the laser (circular mean of the sensor azimuth modulo the 0.09-deg unit); candidate firings
    # = lattice azimuths whose ray can cross cell j, minus the previous point's firing (one return per firing); the
    # step n to the true firing is coded (context: the candidate range), then the ray coding as P5r
    M = 8
    qv = to_sensor(m, vt)
    phv = np.arctan2(qv[:, 1], qv[:, 0])
    zs = np.exp(1j * 2 * np.pi * phv[scan] / UNIT)
    csum = np.r_[0, np.cumsum(zs)]
    pos = np.arange(n)
    seg0 = np.maximum.accumulate(np.where(np.r_[True, ~same], pos, 0))
    lo_w = np.maximum(pos - M, seg0)
    theta = np.empty(n)
    theta[scan] = np.angle(csum[pos] - csum[lo_w]) / (2 * np.pi) * UNIT
    e_p = np.angle(np.exp(1j * 2 * np.pi * (phi_p - theta) / UNIT)) / (2 * np.pi) * UNIT
    phi0 = phi_p - e_p                                                   # the previous point's lattice azimuth
    corners = np.array([[i, j, l] for i in (0, 1) for j in (0, 1) for l in (0, 1)], dtype=np.float64) * s - 0.5
    dl = np.full(n, np.inf)
    dh = np.full(n, -np.inf)
    for cn in corners:
        xc = (((c1 << k).astype(np.float64) + cn) * posq - OFF_MM) / 1000.0
        qc = to_sensor(m, xc)
        dd = np.angle(np.exp(1j * (np.arctan2(qc[:, 1], qc[:, 0]) - phi0)))
        dl, dh = np.minimum(dl, dd), np.maximum(dh, dd)
    tol = 0.15
    n_lo = np.ceil(dl / UNIT - tol).astype(np.int64)
    n_hi = np.floor(dh / UNIT + tol).astype(np.int64)
    n_cand = np.maximum(n_hi - n_lo + 1 - ((n_lo <= 0) & (n_hi >= 0)), 0)
    n_star = np.round(np.angle(np.exp(1j * (np.arctan2(qt[:, 1], qt[:, 0]) - phi0))) / UNIT).astype(np.int64)
    aux["P5L_cand_mean"] = float(n_cand[hp].mean())
    aux["P5L_cand1"] = float((n_cand[hp] == 1).mean())
    aux["P5L_in_cand"] = float(((n_star >= n_lo) & (n_star <= n_hi) & (n_star != 0))[hp].mean())
    ctx_step = np.stack([np.clip(n_lo, -3, 6), np.clip(n_hi - n_lo, 0, 6)], 1)
    b_step = adaptive_bits(np.clip(n_star, -8, 40)[scan][hp[scan]], ctx_step[scan][hp[scan]])
    aux["P5L_step"] = float(b_step)
    r5, use5 = ray_bits(phi0 + n_star * UNIT, hp, rho_p, "P5L")
    res["P5L"] = float(r5 + b_step * hp.sum() / n)
    # P5Lo (oracle, diagnostic only): the same with the true firing given for free (the step's cost removed)
    aux["P5L_without_step_oracle"] = float(r5)
    # lifting on the scanline with periodic arithmetic
    nxt = np.full(n, -1)
    nxt[scan[:-1][same]] = scan[1:][same]
    seg_start = np.r_[True, ~same]
    idx_in = np.arange(n) - np.maximum.accumulate(np.where(seg_start, np.arange(n), 0))
    odd = np.zeros(n, dtype=bool)
    odd[scan] = idx_in % 2 == 1
    prev2 = np.where(hp, prev[np.maximum(prev, 0)], -1)
    he2 = prev2 >= 0
    e_even = np.where(he2[:, None], periodic(delta - delta[np.maximum(prev2, 0)]), delta)
    both = hp & (nxt >= 0)
    # circular mean of the two chain neighbours' phases
    ang = 2 * np.pi / s
    zsum = np.exp(1j * ang * dp) + np.exp(1j * ang * delta[np.maximum(nxt, 0)])
    cm = np.mod(np.round(np.angle(zsum) / ang), s).astype(np.int64)
    pred_odd = np.where(both[:, None], cm, np.where(hp[:, None], dp, 0))
    e_odd = periodic(delta - pred_odd)
    ev = ~odd
    b_ev = per_axis_bits(e_even[scan][ev[scan]], [he2[scan][ev[scan]].astype(int)] * 3, shift) if ev.any() else 0.0
    b_od = per_axis_bits(e_odd[scan][odd[scan]], [both[scan][odd[scan]].astype(int)] * 3, shift) if odd.any() else 0.0
    res["P6p"] = float((b_ev * ev.sum() + b_od * odd.sum()) / n)
    res["flag"] = float(flag_bits_total / n)
    # per range bin: P0, P3c, P5r-equivalent per cell is not separable (adaptive); report P0 and P5c by bin
    by_bin = {}
    for rbk in range(len(RBINS) + 1):
        sel = rbin == rbk
        if sel.sum() < 200:
            continue
        sub = scan[np.isin(scan, np.where(sel)[0])]
        by_bin[str(rbk)] = dict(n=int(sel.sum()), P0=per_axis_bits(delta[sub], None, shift),
                                P5c=per_axis_bits(delta[sub], [np.where(hp[sub], np.clip(dhat[sub, ax], -1, s), -2)
                                                               for ax in range(3)], shift),
                                step_right=float((nstep == n_true)[sub][hp[sub]].mean()) if hp[sub].any() else float("nan"))
    out = dict(n_points=int(len(p)), n_voxels=int(len(vox)), n_cells=int(len(uc)), n_one=int(n),
               share_one=float(n / len(uc)), bits=res, aux=aux, by_range=by_bin)
    nbc = load_node_bits(run, posq, Path(path).stem) if run else None
    if nbc is not None:
        mb = subtree_bits(nbc[0], nbc[1], k, v1)
        okm = np.isfinite(mb)
        out["model_bits"] = float(mb[okm].mean())
        out["model_ok"] = float(okm.mean())
        out["model_by_range"] = {str(rbk): float(mb[okm & (rbin == rbk)].mean()) for rbk in range(len(RBINS) + 1)
                                 if (okm & (rbin == rbk)).sum() >= 200}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    z = np.load(CACHE / "08.npz")
    sens = dict(m=z["m"], a=z["a"], c=z["c"])
    allres = {}
    for k in args.k:
        rows = []
        rng = np.random.default_rng(0)
        for fi in sel:
            r = frame_stats(str(files[fi]), fi, args.posq, k, sens, args.model, rng)
            rows.append(r)
            print(f"k={k} {files[fi].stem} one {r['share_one']:.3f}", {kk: round(v, 3) for kk, v in r["bits"].items()},
                  {kk: round(v, 3) for kk, v in r["aux"].items()},
                  f"model {r.get('model_bits', float('nan')):.3f}" if args.model else "", flush=True)
        w = np.array([r["n_one"] for r in rows], dtype=np.float64)
        summ = {kk: float(np.average([r["bits"][kk] for r in rows], weights=w)) for kk in rows[0]["bits"]}
        summ.update({f"aux_{kk}": float(np.nanmean([r["aux"][kk] for r in rows])) for kk in rows[0]["aux"]})
        if args.model:
            summ["model"] = float(np.average([r["model_bits"] for r in rows], weights=w))
        summ["share_one"] = float(np.average([r["share_one"] for r in rows], weights=[r["n_cells"] for r in rows]))
        allres[str(k)] = dict(summary=summ, frames=rows)
        print(f"summary k={k} (s={1 << k}, raw {3 * k} bit / 1-to-1 cell):",
              json.dumps({kk: round(v, 3) for kk, v in summ.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(posq=args.posq, results=allres), indent=1))


if __name__ == "__main__":
    main()
