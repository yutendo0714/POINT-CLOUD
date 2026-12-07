"""L03 first pass (proposal 2026-12-07, HB-96): inverse-range prediction with direction-reproducing weights.

On a plane n.p = d (not through the origin), q = 1/r = (n/d).u is linear in the ray direction u. Weights with
sum_j w_j u_j = u_i therefore predict q_i exactly on a plane: q_hat = sum_j w_j q_j. With 3 neighbours w is unique
(it equals the ray-plane intersection with the plane through the three points); with more neighbours the minimum-norm
w equals the least-squares plane in inverse-range space, min_a sum_j (a.u_j - q_j)^2 (errors along the rays, ~ dr/r^2),
unlike the PCA plane of ANA-0012 (orthogonal distances in Cartesian space).

Setup as lattice_structure_firstpass.py (ANA-0012): every point coded as e = round((r - r_hat) / dr) along its exact
ray (the ray tax is counted separately, ANA-0010), the same exact adaptive coder and activity context. Neighbours
(decoded before in the raster order): L1, L2, L3 (previous firings), the 3 nearest firings of the laser above (U),
2 of the laser two above. A decoded neighbour is its voxel centre ("vox", as ANA-0012) or its exact ray with the range
rounded to its bin ("ray", what the lattice decoder knows): --view.
  R0   L1                                      R0b  2 L1 - L2 (range)          Q0b  1 / (2 q_L1 - q_L2)
  R1   LOCO-I median of L1, U, L1 + U - UL      Q1   the same in inverse range
  R2   PCA plane (ANA-0012 P2), fallback R1
  Q3   L03 with three neighbours (L1, U, UL): exact weights
  Q4   L03 minimum-norm over all valid neighbours (= LSQ plane in inverse range); Q4r ridge-regularised
  Q5   Q4 with fallback to R1 when the inverse-range fit is poor (rms residual > tau bins) or the prediction is odd
  Q5s  per point, R1 or Q4 by which predicted the previous firing better (decodable switch)

  source env/activate.sh
  python scripts/analysis/l03_inverse_range.py --frames 10 --stride 400 --posq 4 16 --view ray \
      --out outputs/runs/FIRSTPASS/l03_inverse_range_ray.json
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
RBINS = np.array([5.0, 10.0, 20.0, 40.0])


def code_bits(e: np.ndarray, act: np.ndarray) -> float:
    esc = np.abs(e) > 512
    return adaptive_bits(np.where(esc, 513, e), act) + 14.0 * esc.mean()


def minnorm_q(Uj, qj, W, ui, lam):
    """q_hat = w.q with w = argmin |w|^2 s.t. sum_j w_j u_j = u_i (ridge lam), over the valid neighbours (W)."""
    Um = Uj * W[..., None]                                     # (N, M, 3)
    G = np.einsum("nmi,nmj->nij", Um, Um) + lam * np.eye(3)[None]
    y = np.linalg.solve(G, ui[..., None])[..., 0]              # (N, 3)
    w = np.einsum("nmi,ni->nm", Um, y)                         # (N, M)
    a = np.linalg.solve(G, np.einsum("nmi,nm->ni", Um, qj * W)[..., None])[..., 0]   # LSQ plane in q (diagnostic)
    res = (np.einsum("nmi,ni->nm", Uj, a) - qj) * W             # fit residual in q
    return (w * qj * W).sum(1), w, res


def frame(path, posq, view, tau, lam, tau_m=0.02):
    p, laser = read_lattice(path)
    N = len(p)
    r = np.linalg.norm(p, axis=1)
    u = p / r[:, None]
    dr = (posq / 1000.0) / np.abs(u).sum(1)
    vox = np.round((p * 1000 + OFF_MM) / posq)
    cen = (vox * posq - OFF_MM) / 1000.0
    if view == "vox":
        rd = np.linalg.norm(cen, axis=1)
        ud = cen / rd[:, None]
    else:
        rd = np.round(r / dr) * dr
        ud = u
    az = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
    ar = np.arange(N)
    same = lambda j: (j >= 0) & (j < N) & (laser[np.clip(j, 0, N - 1)] == laser)   # noqa: E731
    L1, L2, L3 = ar - 1, ar - 2, ar - 3
    okL1, okL2, okL3 = same(L1), same(L2), same(L3)
    key = laser * 10.0 + az
    order = np.argsort(key, kind="stable")
    ks = key[order]

    def nearest_rows(off, m_):
        j0 = np.searchsorted(ks, (laser - off) * 10.0 + az)
        cands = []
        for a_ in range(-m_, m_):
            jj = np.clip(j0 + a_, 0, N - 1)
            idx = order[jj]
            ok = (laser[idx] == laser - off) & (np.abs(az[idx] - az) < 0.02)
            cands.append((idx, ok))
        return cands

    up = nearest_rows(1, 2)
    upd = np.stack([np.where(ok, np.abs(az[idx] - az), 9) for idx, ok in up], 1)
    ucand = np.stack([idx for idx, _ in up], 1)
    ui_ = ucand[np.arange(N), upd.argmin(1)]
    okU = upd.min(1) < 9
    j0 = np.searchsorted(ks, (laser - 1) * 10.0 + az[np.clip(L1, 0, N - 1)])
    ulc = [order[np.clip(j0 + a_, 0, N - 1)] for a_ in (-1, 0)]
    uld = np.stack([np.where(laser[c_] == laser - 1, np.abs(az[c_] - az[np.clip(L1, 0, N - 1)]), 9) for c_ in ulc], 1)
    uli = np.stack(ulc, 1)[np.arange(N), uld.argmin(1)]
    okUL = (uld.min(1) < 9) & okL1
    cL1 = np.clip(L1, 0, N - 1)
    rL1, rL2, rU, rUL = rd[cL1], rd[np.clip(L2, 0, N - 1)], rd[ui_], rd[uli]
    act = np.clip(np.floor(np.log2(np.abs(rL1 - rUL) / 0.01 + np.abs(rU - rUL) / 0.01 + 1)), 0, 8).astype(int)
    act = np.where(okL1 & okU & okUL, act, 9 + okL1.astype(int))
    preds = {}
    out_share = {}
    R0 = np.where(okL1, rL1, np.where(okU, rU, 10.0))
    preds["R0"] = R0
    preds["R0b"] = np.where(okL1 & okL2, 2 * rL1 - rL2, R0)
    qL1, qL2, qU, qUL = 1 / rL1, 1 / rL2, 1 / rU, 1 / rUL
    q0b = 2 * qL1 - qL2
    preds["Q0b"] = np.where(okL1 & okL2 & (q0b > 1 / 150), 1 / np.maximum(q0b, 1e-6), R0)
    all3 = okL1 & okU & okUL
    med = np.median(np.stack([rL1, rU, np.clip(rL1 + rU - rUL, 0.5, 150)], 1), 1)
    R1 = np.where(all3, med, R0)
    preds["R1"] = R1
    qpar = np.clip(qL1 + qU - qUL, 1 / 150, 2.0)
    qmed = np.median(np.stack([qL1, qU, qpar], 1), 1)
    preds["Q1"] = np.where(all3, 1 / qmed, R0)
    # neighbour sets
    idxs = [cL1, np.clip(L2, 0, N - 1), np.clip(L3, 0, N - 1)]
    oks = [okL1, okL2, okL3]
    srt = np.argsort(upd, 1)[:, :3]
    for t_ in range(3):
        idxs.append(ucand[np.arange(N), srt[:, t_]])
        oks.append(upd[np.arange(N), srt[:, t_]] < 9)
    for idx, ok in nearest_rows(2, 1)[:2]:
        idxs.append(idx)
        oks.append(ok)
    I = np.stack(idxs, 1)
    W = np.stack(oks, 1).astype(np.float64)
    nw = W.sum(1)
    # R2: PCA plane (ANA-0012 P2) on the decoded points of this view
    P = ud[I] * rd[I][..., None]
    mu = (P * W[..., None]).sum(1) / np.maximum(nw, 1)[:, None]
    X = (P - mu[:, None, :]) * W[..., None]
    ev, evec = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
    nrm = evec[:, :, 0]
    rms = np.sqrt(np.maximum(ev[:, 0], 0) / np.maximum(nw, 1))
    den = (nrm * u).sum(1)
    rp = (nrm * mu).sum(1) / np.where(np.abs(den) > 1e-9, den, 1e-9)
    planar = (nw >= 6) & (rms < posq / 1000.0) & (np.abs(den) > 0.2) & (rp > 0.5) & (rp < 150)
    preds["R2"] = np.where(planar, rp, R1)
    # Q3: L03 with (L1, U, UL), exact weights
    U3 = np.stack([ud[cL1], ud[ui_], ud[uli]], 2)                 # (N, 3, 3) columns = directions
    det = np.linalg.det(U3)
    ok3 = all3 & (np.abs(det) > 1e-12)
    w3 = np.linalg.solve(np.where(ok3[:, None, None], U3, np.eye(3)[None]), u[..., None])[..., 0]
    q3 = (w3 * np.stack([qL1, qU, qUL], 1)).sum(1)
    good3 = ok3 & (q3 > 1 / 150) & (q3 < 2.0) & (np.abs(w3).sum(1) < 50)
    preds["Q3"] = np.where(good3, 1 / np.where(good3, q3, 1.0), R1)
    # Q4: minimum-norm over all valid neighbours
    Uj = ud[I]
    qj = 1 / rd[I]
    ok4 = nw >= 3
    q4, w4, res4 = minnorm_q(Uj, qj, W, u, 1e-12)
    q4r, _, _ = minnorm_q(Uj, qj, W, u, 1e-6)
    good4 = ok4 & (q4 > 1 / 150) & (q4 < 2.0)
    preds["Q4"] = np.where(good4, 1 / np.where(good4, q4, 1.0), R1)
    good4r = ok4 & (q4r > 1 / 150) & (q4r < 2.0)
    preds["Q4r"] = np.where(good4r, 1 / np.where(good4r, q4r, 1.0), R1)
    # fit residual in range bins (dq * r^2 / dr), decodable
    rbin_res = np.sqrt((((res4 * rd[I] ** 2) / dr[I]) ** 2 * W).sum(1) / np.maximum(nw - 3, 1))
    fit_ok = good4 & (rbin_res < tau) & (np.abs(1 / np.where(good4, q4, 1.0) - R1) < 0.5)
    preds["Q5"] = np.where(fit_ok, 1 / np.where(good4, q4, 1.0), R1)
    # Q5s: switch by which of R1 / Q4 predicted the previous firing better (both known once L1 is decoded)
    rq4 = preds["Q4"]
    err_R1_prev = np.abs(r[cL1] - R1[cL1]) if view == "ray" else np.abs(rd[cL1] - R1[cL1])
    err_Q4_prev = np.abs(r[cL1] - rq4[cL1]) if view == "ray" else np.abs(rd[cL1] - rq4[cL1])
    use_q = okL1 & (err_Q4_prev < err_R1_prev)
    preds["Q5s"] = np.where(use_q, rq4, R1)
    # Q6 family (the L03 relation with an estimated normal): on a plane with normal n, q_j / (n.u_j) = 1/d is the same
    # for every point, so q_hat_i = (n.u_i) * (1/d), with the normal from the neighbourhood (PCA) and the offset 1/d
    # from the anchors - Q6: L1 alone (geometry-corrected L1); Q6m: mean over all valid anchors (noise averaged);
    # Q6d: median. Fallback R0 when the plane is not consistent (offsets of the anchors disagree by > tau_m).
    nu_i = (nrm * u).sum(1)
    nu_j = np.einsum("nmi,ni->nm", ud[I], nrm)
    okn = np.abs(nu_i) > 0.05
    inv_d = np.where(np.abs(nu_j) > 0.05, qj / np.where(np.abs(nu_j) > 0.05, nu_j, 1.0), np.nan)
    Wn = (W > 0) & np.isfinite(inv_d)
    def as_range(qq, g):
        return 1 / np.where(g, qq, 1.0)

    q6 = nu_i * np.where(Wn[:, 0], inv_d[:, 0], np.nan)
    good6 = okL1 & okn & Wn[:, 0] & np.isfinite(q6) & (q6 > 1 / 150) & (q6 < 2.0)
    good6 &= np.abs(as_range(q6, good6) - rL1) < 0.5
    preds["Q6"] = np.where(good6, as_range(q6, good6), R0)
    out_share["share_Q6"] = float(good6.mean())
    Wf = np.where(Wn, inv_d, np.nan)
    nW = Wn.sum(1)
    with np.errstate(invalid="ignore"):
        inv_m = np.nanmean(np.where(nW[:, None] > 0, Wf, 0.0), 1)
        inv_md = np.nanmedian(np.where(nW[:, None] > 0, Wf, 0.0), 1)
        # consistency of the anchors' offsets, as a range spread (m) along the target ray
        spread = np.nanstd(np.where(nW[:, None] > 0, Wf, 0.0), 1) / np.maximum(np.abs(inv_m), 1e-9) * R0
    for name, inv_ in (("Q6m", inv_m), ("Q6d", inv_md)):
        qq = nu_i * inv_
        g = okn & (nW >= 3) & np.isfinite(qq) & (qq > 1 / 150) & (qq < 2.0)
        g &= np.abs(as_range(qq, g) - R0) < 0.5
        g &= spread < tau_m
        preds[name] = np.where(g, as_range(qq, g), R0)
        out_share[f"share_{name}"] = float(g.mean())
    out = dict(out_share)
    for k_, pr in preds.items():
        out[k_] = code_bits(np.round((r - pr) / dr).astype(np.int64), act)
    # diagnostics: median |error| (mm) and bits by incidence (from the PCA normal) and range
    for k_ in ("R0", "R1", "R2", "Q3", "Q4", "Q5", "Q6", "Q6m", "Q6d"):
        out[f"mae_{k_}_mm"] = float(np.median(np.abs(r - preds[k_])) * 1000)
    inc = np.where(nw >= 3, np.abs(den), -1)
    groups = {"grazing": (inc >= 0) & (inc < 0.2), "oblique": (inc >= 0.2) & (inc < 0.6), "frontal": inc >= 0.6}
    rb = np.searchsorted(RBINS, r)
    for g in range(len(RBINS) + 1):
        groups[f"r{g}"] = rb == g
    by = {}
    for gname, sel in groups.items():
        if sel.sum() < 500:
            continue
        by[gname] = dict(share=float(sel.mean()), **{k_: code_bits(np.round((r - preds[k_]) / dr).astype(np.int64)[sel],
                                                                    act[sel]) for k_ in ("R0", "R1", "R2", "Q3", "Q4", "Q5", "Q6", "Q6m", "Q6d")})
    out["by"] = by
    out["share_Q5_used"] = float(fit_ok.mean())
    out["share_Q5s_used"] = float(use_q.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0])
    ap.add_argument("--view", default="ray", choices=["ray", "vox"])
    ap.add_argument("--tau", type=float, default=2.0, help="fallback when the inverse-range fit rms exceeds tau bins")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))
    sel = list(range(0, len(files), args.stride))[: args.frames]
    summ = {}
    for q in args.posq:
        rows = [frame(str(files[i]), q, args.view, args.tau, 1e-6) for i in sel]
        keys = [k_ for k_ in rows[0] if k_ != "by"]
        s_ = {k_: float(np.mean([r_[k_] for r_ in rows])) for k_ in keys}
        by = {}
        for g in rows[0]["by"]:
            by[g] = {k_: float(np.mean([r_["by"][g][k_] for r_ in rows if g in r_["by"]])) for k_ in rows[0]["by"][g]}
        s_["by"] = by
        summ[f"{q:g}"] = s_
        print(f"posQ {q:g} ({args.view}):", json.dumps({k_: round(v, 3) for k_, v in s_.items() if k_ != "by"}), flush=True)
        for g, d in by.items():
            print(f"   {g}:", json.dumps({k_: round(v, 3) for k_, v in d.items()}), flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(dict(view=args.view, tau=args.tau, results=summ), indent=1))


if __name__ == "__main__":
    main()
