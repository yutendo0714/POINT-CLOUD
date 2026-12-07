"""EXP-A (ADR-0013 first pass for G02 / G03 / G06 / G11): is the fine residual on a coarse grid cheaper to code with
graph prediction / lifting than independently, and on which graph?

Setup (posQ 4, sparse LiDAR, lossless): coarse cells = the octree nodes k levels above the voxels (k = 2: 16 mm cells).
The decoder knows every cell. For the cells that hold exactly one voxel ("1-to-1", the bulk at fine levels), the
residual is delta = voxel - (cell << k), k bits per axis. All schemes code delta per axis with the same exact adaptive
coder (ray_model.adaptive_bits: KT counts in coding order, learning cost included), context = the axes coded before.
  T0  independent (no neighbour)
  T1  DPCM in Morton order (previous 1-to-1 cell)
  T1s DPCM along the scan (previous cell of the same laser; laser from the nearest cone = decodable, ANA-0010)
  T2  graph mean, Euclidean kNN among cells (6 nearest), causal in Morton order
  T2s graph mean on the acquisition graph (previous cell on the laser + nearest cell on the laser above), scan order
  T3s conditional (not subtractive): delta with the previous scan cell's delta as context
  T4s lifting along the scan chain: even cells by DPCM among themselves, odd cells from both chain neighbours
  T6  sensor frame (G11 / G13): delta with the predicted position of the laser's cone in the cell as context
Reference: the per-cell bits EXP-0123 spends on the same cells (its levels b14 and b15 for k = 2), --model.

  python scripts/analysis/exp_a_residual.py --frames 10 --stride 400 --k 2 --model EXP-0123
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
from pcc.lattice.sensor import fit_sensor, read_lattice, tproxy, undo_motion  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402

OFF_MM = 131072.0


def per_axis_bits(sym: np.ndarray, ctx_extra: list[np.ndarray] | None = None, order=None) -> float:
    """Bits per cell: the three axes coded in turn, context = earlier axes (+ extra context per axis)."""
    if order is not None:
        sym = sym[order]
        ctx_extra = None if ctx_extra is None else [c[order] for c in ctx_extra]
    total = 0.0
    for a in range(3):
        ctx = [sym[:, b] for b in range(a)]
        if ctx_extra is not None:
            ctx.append(ctx_extra[a])
        c = np.stack(ctx, 1) if ctx else None
        total += adaptive_bits(sym[:, a], c)
    return total


def model_cell_bits(run: str, path: str, posq: float, k: int):
    """Per-node bits of a trained octree model at the levels that code the k levels below the coarse cells."""
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    from split_group_bits import load_run
    from pcc.engine.evaluate import frame_bxyz

    if not hasattr(model_cell_bits, "cache"):
        torch.cuda.set_per_process_memory_fraction(0.25)
        model_cell_bits.cache = load_run(run, "final")
    cfg, model, which = model_cell_bits.cache
    with torch.no_grad():
        o = model(frame_bxyz(path, posq, False, "cuda"), posq=posq, return_details=True)
    B = int(o["total_bitdepth"])
    out = {}
    for lv in o["levels"]:
        b = int(lv["bitdepth"])
        if b >= B - k:
            c = lv["coords"].long().cpu().numpy()
            bits = (lv["bits_s0"] + lv["bits_s1"]).double().cpu().numpy()
            key = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
            out[b] = dict(zip(key.tolist(), bits.tolist()))
    return out, B


def frame_stats(path: str, posq: float, k: int, run: str | None):
    p, laser = read_lattice(path)
    m, a, c = fit_sensor(p, laser, sub=24)
    q = np.round((p * 1000 + OFF_MM) / posq).astype(np.int64)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    uk, first = np.unique(key, return_index=True)
    vox = q[first]                                                    # distinct voxels
    cell = vox >> k
    ck = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
    uc, inv, cnt = np.unique(ck, return_inverse=True, return_counts=True)
    one = cnt[inv] == 1
    v1, c1 = vox[one], cell[one]
    delta = v1 - (c1 << k)                                            # (n, 3) in [0, 2^k)
    n = len(delta)
    size = (1 << k) * posq / 1000.0
    lo = (c1.astype(np.float64) * (1 << k) * posq - posq / 2 - OFF_MM) / 1000.0
    cen = lo + size / 2
    # decodable laser of each cell (nearest cone) and its sensor azimuth
    t = tproxy(np.arctan2(cen[:, 1], cen[:, 0]))
    qs = undo_motion(m, cen, t)
    rho = np.hypot(qs[:, 0], qs[:, 1])
    g = np.abs(qs[:, 2:3] - (a[None] * rho[:, None] + c[None]))
    las = g.argmin(1)
    az = np.mod(np.arctan2(qs[:, 1], qs[:, 0]), 2 * np.pi)
    # orders
    def morton_key(v):
        x = v.astype(np.uint64)
        out = np.zeros(len(v), dtype=np.uint64)
        for bit in range(21):
            for ax in range(3):
                out |= ((x[:, ax] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + (2 - ax))
        return out
    mort = np.argsort(morton_key(c1), kind="stable")
    scan = np.lexsort((az, las))
    res = {}
    res["T0"] = per_axis_bits(delta, order=mort)
    prev_m = np.r_[0, mort[:-1]]
    d_m = np.empty_like(delta)
    d_m[mort] = delta[mort] - delta[prev_m]
    d_m[mort[0]] = delta[mort[0]]
    res["T1"] = per_axis_bits(d_m, order=mort)
    pos = np.empty(n, dtype=np.int64)
    pos[scan] = np.arange(n)
    prev_s = np.full(n, -1)
    same = las[scan][1:] == las[scan][:-1]
    prev_s[scan[1:][same]] = scan[:-1][same]
    has_p = prev_s >= 0
    d_s = np.where(has_p[:, None], delta - delta[np.maximum(prev_s, 0)], delta)
    res["T1s"] = per_axis_bits(d_s, [has_p.astype(int)] * 3, order=scan)
    res["T3s"] = per_axis_bits(delta, [np.where(has_p, delta[np.maximum(prev_s, 0), ax], -1) for ax in range(3)], order=scan)
    # T2: Euclidean kNN among cells, causal in Morton order (neighbours earlier in Morton order)
    from scipy.spatial import cKDTree
    tree = cKDTree(c1.astype(np.float64))
    _, nn = tree.query(c1.astype(np.float64), k=13)
    rank_m = np.empty(n, dtype=np.int64)
    rank_m[mort] = np.arange(n)
    pred = np.zeros((n, 3))
    cntp = np.zeros(n)
    for j in range(1, 13):
        nb = nn[:, j]
        ok = (nb < n) & (rank_m[np.minimum(nb, n - 1)] < rank_m) & (cntp < 6)
        pred[ok] += delta[nb[ok]]
        cntp[ok] += 1
    havek = cntp > 0
    e2 = np.where(havek[:, None], delta - np.round(pred / np.maximum(cntp, 1)[:, None]).astype(int), delta)
    res["T2"] = per_axis_bits(e2, [havek.astype(int)] * 3, order=mort)
    # T2s: acquisition graph - previous cell on the laser + nearest cell of the laser above (scan order is causal)
    keyA = las.astype(np.float64) * 10 + az
    sa = np.argsort(keyA)
    j0 = np.searchsorted(keyA[sa], (las - 1) * 10 + az)
    cand = np.stack([np.clip(j0 - 1, 0, n - 1), np.clip(j0, 0, n - 1)], 1)
    cidx = sa[cand]
    okc = las[cidx] == (las - 1)[:, None]
    dist = np.abs(az[cidx] - az[:, None]) + (~okc) * 9.0
    up = cidx[np.arange(n), dist.argmin(1)]
    has_u = okc.any(1) & (dist.min(1) < 0.01)
    num = np.where(has_p[:, None], delta[np.maximum(prev_s, 0)], 0) + np.where(has_u[:, None], delta[up], 0)
    den = has_p.astype(int) + has_u.astype(int)
    e2s = np.where(den[:, None] > 0, delta - np.round(num / np.maximum(den, 1)[:, None]).astype(int), delta)
    res["T2s"] = per_axis_bits(e2s, [den] * 3, order=scan)
    # T4s: lifting along the scan chain - even positions (within the laser) by DPCM, odd from both chain neighbours
    seg_start = np.r_[True, las[scan][1:] != las[scan][:-1]]
    idx_in = np.arange(n) - np.maximum.accumulate(np.where(seg_start, np.arange(n), 0))
    is_odd = np.zeros(n, dtype=bool)
    is_odd[scan] = idx_in % 2 == 1
    nxt_s = np.full(n, -1)
    nxt_s[scan[:-1][same]] = scan[1:][same]
    has_n = nxt_s >= 0
    # even cells: DPCM against the previous even cell of the laser (two back)
    prev2 = np.where(has_p, prev_s, -1)
    prev2 = np.where(prev2 >= 0, prev_s[np.maximum(prev2, 0)], -1)
    he = prev2 >= 0
    e_even = np.where(he[:, None], delta - delta[np.maximum(prev2, 0)], delta)
    both = has_p & has_n
    avg = np.where(both[:, None], np.round((delta[np.maximum(prev_s, 0)] + delta[np.maximum(nxt_s, 0)]) / 2.0).astype(int),
                   np.where(has_p[:, None], delta[np.maximum(prev_s, 0)], 0))
    e_odd = delta - avg
    ev, od = ~is_odd, is_odd
    bits_even = per_axis_bits(e_even[ev], [he[ev].astype(int)] * 3, order=None) * ev.sum()
    bits_odd = per_axis_bits(e_odd[od], [both[od].astype(int) * 2 + has_p[od].astype(int)] * 3, order=None) * od.sum()
    res["T4s"] = float((bits_even + bits_odd) / n)
    # T6: the laser's cone height in the cell (sensor frame) as context (z-ish) - G11 / G13
    zc = a[las] * rho + c[las]
    fz = np.clip(((zc - (qs[:, 2] - size / 2)) / size * (1 << k)).astype(int), -1, (1 << k))
    res["T6"] = per_axis_bits(delta, [fz] * 3, order=scan)
    # T7 (G03 / G11): the surface from the neighbouring cells - plane through the 12 nearest cell centres (all cells
    # are decoded), the cell centre projected on it = predicted fine position -> predicted voxel per axis as context
    allc = uc_cells = None
    cells_all = np.stack([(uc >> 42) & ((1 << 21) - 1), (uc >> 21) & ((1 << 21) - 1), uc & ((1 << 21) - 1)], 1)
    tree_all = cKDTree(cells_all.astype(np.float64))
    _, nn_all = tree_all.query(c1.astype(np.float64), k=13)
    P = cells_all[nn_all[:, 1:]].astype(np.float64)                   # (n, 12, 3) neighbour cell centres (cell units)
    mu = P.mean(1)
    X = P - mu[:, None, :]
    cov = np.einsum("nki,nkj->nij", X, X)
    w_, v_ = np.linalg.eigh(cov)
    nrm = v_[:, :, 0]                                                 # smallest eigenvector = plane normal
    cc = c1.astype(np.float64)
    proj = cc - ((cc - mu) * nrm).sum(1, keepdims=True) * nrm         # cell centre projected on the plane
    rel = (proj - c1) * (1 << k)                                      # in voxels from the cell's corner (0 .. 2^k)
    pv = np.clip(np.floor(rel).astype(int), -1, 1 << k)
    planar = (w_[:, 0] / np.maximum(w_[:, 1], 1e-9) < 0.1).astype(int)  # how planar the neighbourhood is
    res["T7"] = per_axis_bits(delta, [pv[:, ax] * 2 + planar for ax in range(3)], order=scan)
    res["T8"] = per_axis_bits(delta, [(pv[:, ax] * 2 + planar) * 8 + np.clip(fz, -1, 6) for ax in range(3)], order=scan)
    out = dict(n_points=int(len(p)), n_voxels=int(len(vox)), n_cells=int(len(uc)), n_one=int(n),
               share_one=float(n / len(uc)), bits=res)
    if run:
        mb, B = model_cell_bits(run, path, posq, k)
        # bits of the coarse cell's subtree in the model: its own node (level B - k codes its children) and, for
        # k = 2, the single child node at level B - 1
        tot = np.zeros(n)
        okm = np.ones(n, dtype=bool)
        for b in range(B - k, B):
            sh = B - b
            nodes = v1 >> sh
            kk = (nodes[:, 0] << 42) | (nodes[:, 1] << 21) | nodes[:, 2]
            d = mb.get(b, {})
            vals = np.array([d.get(int(x), np.nan) for x in kk])
            okm &= np.isfinite(vals)
            tot += np.nan_to_num(vals)
        out["model_bits"] = float(tot[okm].mean())
        out["model_ok"] = float(okm.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::args.stride][: args.frames]
    rows = []
    for f in files:
        r = frame_stats(str(f), args.posq, args.k, args.model)
        rows.append(r)
        print(f.stem, f"1-to-1 cells {r['share_one']:.3f}", {kk: round(v, 3) for kk, v in r["bits"].items()},
              f"model {r.get('model_bits', float('nan')):.3f}" if args.model else "", flush=True)
    w = np.array([r["n_one"] for r in rows], dtype=np.float64)
    summ = {kk: float(np.average([r["bits"][kk] for r in rows], weights=w)) for kk in rows[0]["bits"]}
    if args.model:
        summ["model"] = float(np.average([r["model_bits"] for r in rows], weights=w))
    summ["share_one"] = float(np.average([r["share_one"] for r in rows], weights=[r["n_cells"] for r in rows]))
    print("summary (bits per 1-to-1 cell, raw =", 3 * args.k, "):", json.dumps({kk: round(v, 3) for kk, v in summ.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(k=args.k, posq=args.posq, frames=rows, summary=summ), indent=1))


if __name__ == "__main__":
    main()
