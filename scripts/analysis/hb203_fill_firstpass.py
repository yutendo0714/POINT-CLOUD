"""HB-203 first pass (2026-12-20): the octree part decoded first, its voxels filling the lattice part's context gaps.

HB-200 (per-sector split) codes the top L_s lasers of sector s by the lattice and the rest by the octree; where L_s
changes, a lattice row starts or stops mid-scan and its context (its own history, the rows-above windows across the
border) misses the octree part's returns: on dev (0254, the adopted lambda 45) 0.40% / 0.85% of the total at posQ 32 / 64
(the exact recomputation against the whole frame's context). If the octree part is decoded first, the decoder has its
voxels; with the cones and the motion (side information) each voxel can be put on a laser and a firing as a pseudo
return - a point of the same kind as the lattice's own decoded points (voxel centres). Here, per frame and rate, the
lattice part's bits (its returns only) with four contexts:
  sub   the lattice part alone (as HB-200's exact recomputation);
  one   + one pseudo return per octree voxel: the laser of the nearest cone among the octree part's lasers of the voxel's
        sector (L_s and below), the firing from the row's previous lattice return in azimuth (its decoded azimuth and
        unit count; before a row's first lattice return, from that return: the re-based codec sends its start azimuth),
        only inside a gap of the row (> 8 units between its lattice returns);
  fill  + pseudo returns at every firing (2 units) of the voxel's azimuth extent on that laser (the lattice's own rows
        hold one return per firing, several per voxel at coarse posQ);
  full  the whole frame's context (the octree part's true returns; the upper bound).
Everything the pseudo returns use is decodable (the octree part's voxels, the cones, the motion, L_s, the lattice part's
steps and the decoded azimuths of its earlier returns); bits are the model's estimate (the steps and the octree part do
not change). Diagnostics: how often the voxel's laser is right (the majority laser of the voxel's octree returns).

  python scripts/analysis/hb203_fill_firstpass.py --run EXP-0254 --config EXP-0254_lattice_dev_messages_h_off.yaml \
      --stride 20 --every 2 --posq 32 64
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
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from laser_split_sectors import NB, OUT, az_bin, files_for, load_lattice, out_tag  # noqa: E402
from pcc.lattice.context import UNIT, build_context  # noqa: E402
from pcc.lattice.data import collate, h_offsets  # noqa: E402
from pcc.lattice.sensor import tproxy, undo_motion  # noqa: E402

OFF_MM = 131072.0
GAP_UNITS = 8           # a pseudo return goes only into a gap of its row wider than this (not between two firings)
KNOWN = ("p", "laser", "u", "th0", "m", "a", "c", "h", "fid")
# mode -> (fill, laser source, unit source); one / fill are decodable, d1 / d3 / d3f diagnostics (true returns)
MODES = {"one": (False, "cone", "est"), "fill": (True, "cone", "est"),
         "d3": (False, "true", "est"), "d3f": (True, "true", "est"), "d1": (False, "true", "true"),
         "oner": (False, "cone", "est_r"), "fillr": (True, "cone", "est_r"), "d3r": (False, "true", "est_r"),
         "onep": (False, "cone", "est"), "fillp": (True, "cone", "est"),
         "phfull": None, "phrs8": None}
# phase-free modes: the lattice returns' predicted azimuths from the lattice part alone (as HB-200), the pseudo returns'
# rays through their own voxels - the pseudo returns enter the slots only (decodable: the codec's phase would skip them)
PHASE_FREE = ("onep", "fillp")
# phase-only modes (no pseudo returns; diagnostics - the true phase from the whole frame's context): phfull = every
# lattice return's predicted azimuth from the whole frame's context; phrs8 = only the first 8 returns of each restarted
# lattice segment of a row (after a gap of > GAP_UNITS, or a row whose lattice part starts mid-scan)
PHASE_ONLY = ("phfull", "phrs8")


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def firing_az(qd: np.ndarray, h: np.ndarray | None) -> np.ndarray:
    th = np.arctan2(qd[:, 1], qd[:, 0])
    if h is None:
        return th
    rho2 = qd[:, 0] ** 2 + qd[:, 1] ** 2
    return th - np.arctan2(h, np.sqrt(np.maximum(rho2 - h * h, 1e-6)))


def sensor_frame(m: np.ndarray, cen: np.ndarray) -> np.ndarray:
    return undo_motion(m, cen, tproxy(np.arctan2(cen[:, 1], cen[:, 0])))


def pseudo_returns(b: dict, keep: np.ndarray, Ls: np.ndarray, ns: int, q: float, A: np.ndarray, C: np.ndarray,
                   m: np.ndarray, h_off: float, fill: bool, laser_src: str = "cone", u_src: str = "est"):
    """The pseudo returns (dict of per-point arrays, KNOWN keys) built from the octree part's voxels, and diagnostics.
    laser_src / u_src (diagnostics only, they read the true returns): "true" = one pseudo return per (voxel, true laser
    of its octree returns) instead of one per voxel on the nearest cone; u "true" = the median true unit count of those
    returns instead of the placement from the row's previous lattice return."""
    p = b["p"].numpy()
    laser = b["laser"].numpy()
    u = b["u"].numpy()
    th0 = b["th0"].numpy()
    K = len(A)
    w = NB // ns
    Lmax = int(Ls.max())
    # the octree part's voxels (the decoder's view) and, for the diagnostics, the majority laser of each
    vo = np.round((p[~keep] * 1000.0 + OFF_MM) / q).astype(np.int64)
    uv, inv = np.unique(vo, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    lo = laser[~keep]
    uo = u[~keep]
    cnt = np.zeros((len(uv), K), np.int32)
    np.add.at(cnt, (inv, lo), 1)
    maj = cnt.argmax(1)
    cen = (uv * q - OFF_MM) / 1000.0
    qd = sensor_frame(m, cen)
    rho = np.hypot(qd[:, 0], qd[:, 1])
    sec = az_bin(cen[:, 0], cen[:, 1]) // w
    Lv = Ls[sec]                                             # the voxel's sector: its octree part has lasers >= Lv
    g = np.abs(qd[:, 2:3] - (A[None, :] * rho[:, None] + C[None, :]))
    g[:, ~(np.isfinite(A) & np.isfinite(C))] = np.inf
    gt = g.copy()
    g[np.arange(K)[None, :] < Lv[:, None]] = np.inf
    kb = g.argmin(1)
    gb = g[np.arange(len(kb)), kb]
    use = (kb < Lmax) & np.isfinite(gb)
    diag = dict(n_vox=int(len(uv)), n_vox_rows=int(use.sum()),
                laser_ok=float((kb[use] == maj[use]).mean()) if use.any() else float("nan"))
    if laser_src == "cone":
        cv, ck, cg, cut = np.where(use)[0], kb[use], gb[use], np.full(int(use.sum()), np.nan)
    else:                                                    # one candidate per (voxel, true laser)
        pair = inv.astype(np.int64) * K + lo
        up, pinv = np.unique(pair, return_inverse=True)
        cv, ck = up // K, up % K
        cut = np.array([np.sort(x)[(len(x) - 1) // 2] for x in np.split(uo[np.argsort(pinv, kind="stable")],
                                                         np.cumsum(np.bincount(pinv))[:-1])])
        cg = gt[cv, ck]
        sel_ = ck < Lmax
        cv, ck, cg, cut = cv[sel_], ck[sel_], cg[sel_], cut[sel_]
    hk = h_offsets(ck, h_off) if h_off else None
    thp = firing_az(qd[cv], hk)
    out = {k: [] for k in KNOWN + ("_thp",)}
    n_drop = 0
    anc = []
    for k in np.unique(ck):
        sel = np.where(ck == k)[0]
        li = np.where(keep & (laser == k))[0]                 # the row's lattice returns (array order = u order)
        if not len(li):
            n_drop += len(sel)
            continue
        t0 = th0[li[0]]
        ul = u[li]
        if u_src == "true":
            uh = cut[sel].copy()
            pos = np.searchsorted(ul, uh, side="left")
            prv = np.where(pos > 0, ul[np.maximum(pos - 1, 0)], -np.inf)
            nx = np.where(pos < len(ul), ul[np.minimum(pos, len(ul) - 1)], np.inf)
            ok = (uh > prv) & (uh < nx) & ((nx - prv > GAP_UNITS) | ~np.isfinite(nx - prv))
        else:
            nom = t0 + UNIT * ul
            vl = np.round((p[li] * 1000.0 + OFF_MM) / q)
            cl = (vl * q - OFF_MM) / 1000.0
            thl = firing_az(sensor_frame(m, cl), h_offsets(np.full(len(li), k), h_off) if h_off else None)
            thd = nom + wrap(thl - nom)                      # decoded firing azimuth on the row's branch
            # the pseudo returns' azimuths on the same branch
            tp = t0 - 0.05 + np.mod(thp[sel] - t0 + 0.05, 2 * np.pi)
            order = np.argsort(thd, kind="stable")
            j = np.searchsorted(thd[order], tp, side="right") - 1   # the previous lattice return in azimuth
            uh, ok = np.zeros(len(sel)), np.zeros(len(sel), bool)
            gi = np.where(j >= 0, order[np.maximum(j, 0)], -1)  # the gap after lattice return gi (-1: before the first)
            right = {}
            if u_src == "est_r":                             # the last pseudo return of each middle gap
                for t in range(len(sel)):
                    if 0 <= gi[t] < len(ul) - 1:
                        right[gi[t]] = max(right.get(gi[t], -np.inf), tp[t])
            for i_, tr in right.items():                      # diagnostics: the anchor's error and the drift (units)
                anc.append(((tr + 2 * UNIT - thd[i_ + 1]) / UNIT,
                            (thd[i_] + (ul[i_ + 1] - ul[i_]) * UNIT - thd[i_ + 1]) / UNIT, int(k), float(ul[i_ + 1] - ul[i_])))
            for t, jj in enumerate(j):
                if jj >= 0:
                    i = gi[t]
                    nxt = ul[i + 1] if i + 1 < len(ul) else np.inf
                    if i in right:
                        # HB-203 right-anchored: the gap's last pseudo return is the firing before the next lattice
                        # return (its unit count is in the steps), so the row's history before that return is in its
                        # own unit frame (the drift across the gap does not reach it)
                        uh[t] = ul[i + 1] - 2 - np.round((right[i] - tp[t]) / UNIT)
                    else:
                        uh[t] = ul[i] + np.round((tp[t] - thd[i]) / UNIT)
                    ok[t] = (uh[t] > ul[i]) and (uh[t] < nxt) and (nxt - ul[i] > GAP_UNITS)
                else:                                        # before the row's first lattice return
                    uh[t] = ul[0] - np.round((thd[0] - tp[t]) / UNIT)
                    ok[t] = uh[t] < ul[0]
        n_drop += int((~ok).sum())
        sel, uh = sel[ok], uh[ok]
        gsel = cg[sel]
        if fill and len(sel):
            hw = (q / 2000.0) / np.maximum(rho[cv[sel]], 1e-3) / UNIT     # the voxel's half extent in units
            J = np.floor(hw / 2.0).astype(np.int64)
            reps = 2 * J + 1
            base = np.repeat(np.arange(len(sel)), reps)
            offs = np.concatenate([2 * np.arange(-jj, jj + 1) for jj in J])
            sel, uh, gsel = sel[base], uh[base] + offs, gsel[base]
            # stay inside the gap of the row (not on or across a lattice return)
            pos = np.searchsorted(ul, uh, side="left")
            prv = np.where(pos > 0, ul[np.maximum(pos - 1, 0)], -np.inf)
            nx = np.where(pos < len(ul), ul[np.minimum(pos, len(ul) - 1)], np.inf)
            good = (uh > prv) & (uh < nx) & ((nx - prv > GAP_UNITS) | ~np.isfinite(nx - prv))
            sel, uh, gsel = sel[good], uh[good], gsel[good]
        if not len(sel):
            continue
        # one pseudo return per firing: the voxel nearest its cone
        o = np.lexsort((gsel, uh))
        sel, uh = sel[o], uh[o]
        first = np.r_[True, uh[1:] != uh[:-1]]
        sel, uh = sel[first], uh[first]
        n = len(sel)
        out["p"].append(cen[cv[sel]])
        out["laser"].append(np.full(n, k))
        out["u"].append(uh)
        out["th0"].append(np.full(n, t0))
        out["m"].append(np.broadcast_to(m, (n, 6)))
        out["a"].append(np.full(n, A[k]))
        out["c"].append(np.full(n, C[k]))
        if h_off:
            out["h"].append(h_offsets(np.full(n, k), h_off))
        out["fid"].append(np.zeros(n, np.int64))
        out["_thp"].append(thp[sel])
    diag["n_dropped"] = n_drop
    diag["anchors"] = anc
    res = {}
    for key, v in out.items():
        if v:
            res[key] = np.concatenate(v)
    diag["n_pseudo"] = int(len(res.get("laser", [])))
    return res, diag


def merged(bk: dict, ps: dict) -> tuple[dict, torch.Tensor]:
    """The lattice part's batch with the pseudo returns, sorted by (laser, u); and the mask of the coded returns."""
    n0 = len(bk["laser"])
    if not ps:
        return bk, torch.ones(n0, dtype=torch.bool), torch.arange(n0)
    out = {}
    for k, v in bk.items():
        if torch.is_tensor(v) and v.shape[:1] == (n0,) and k not in ("pp", "fid_pp"):
            assert k in KNOWN, f"per-point key {k} has no pseudo value"
            out[k] = torch.cat([v, torch.as_tensor(np.ascontiguousarray(ps[k]), dtype=v.dtype)])
        else:
            out[k] = v
    coded = torch.cat([torch.ones(n0, dtype=torch.bool), torch.zeros(len(ps["laser"]), dtype=torch.bool)])
    key = out["laser"].double() * 1e6 + out["u"].double()
    o = torch.argsort(key, stable=True)
    for k in list(out):
        if torch.is_tensor(out[k]) and out[k].shape[:1] == coded.shape and k not in ("pp", "fid_pp"):
            out[k] = out[k][o]
    return out, coded[o], o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--config", default="EXP-0254_lattice_dev_messages_h_off.yaml")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--dataset", default="dev", choices=["dev"])
    ap.add_argument("--tag", default="_lam45_fr300")
    ap.add_argument("--n-sec", type=int, default=16)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["one", "fill"], choices=list(MODES))
    ap.add_argument("--out-tag", default="")
    a = ap.parse_args()
    tl, model, ctx_kw, fb = load_lattice(a)
    h_off = float(ctx_kw.get("h_off", 0.0))
    choice = json.loads((OUT / f"sec_choice_{a.run}_{out_tag(a)}{a.tag}.json").read_text())
    files = [f for f in files_for(a.stride, a.dataset) if f in choice][:: a.every]
    if a.limit:
        files = files[: a.limit]
    ds = tl.frames_for(files, ctx_kw)
    rows = []
    t_start = time.time()
    for i, f in enumerate(files):
        b = collate([ds[i]])
        extra = [k for k, v in b.items() if torch.is_tensor(v) and v.shape[:1] == b["laser"].shape and k not in KNOWN]
        assert not extra, f"unexpected per-point keys {extra}"
        laser = b["laser"].numpy()
        p = b["p"].numpy()
        bins = az_bin(p[:, 0], p[:, 1])
        m, A, C = ds.sensor(f)
        m = np.asarray(m, np.float64)
        A = np.asarray(A, np.float64)[:64].copy()
        C = np.asarray(C, np.float64)[:64].copy()
        row = dict(file=f, n=int(len(laser)))

        def bits_of(bt: dict, q: float) -> np.ndarray:
            bd = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in bt.items()}
            with torch.no_grad():
                ctx = tl.with_messages(tl.with_feedback(build_context(bd, q, **ctx_kw), fb, bd, q, ctx_kw), model)
                return model(ctx).double().cpu().numpy()

        for q in a.posq:
            qs = f"{q:g}"
            Ls = np.array(choice[f][f"{qs}_{a.n_sec}"]["Ls"])
            keep = laser < Ls[bins // (NB // a.n_sec)]
            res = dict(Ls=Ls.tolist(), n_lat=int(keep.sum()),
                       interruptions=int(np.abs(np.diff(np.r_[Ls, Ls[0]])).sum()))
            if keep.all() or not keep.any():
                res["skip"] = True
                row[qs] = res
                continue
            kt = torch.from_numpy(keep)
            bk = {k: (v[kt] if torch.is_tensor(v) and v.shape[:1] == kt.shape and k not in ("pp", "fid_pp") else v)
                  for k, v in b.items()}
            res["full"] = float(bits_of(b, q)[keep].sum())
            res["sub"] = float(bits_of(bk, q).sum())
            th_sub = None
            if any(md in PHASE_FREE for md in a.modes):
                bd_ = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in bk.items()}
                with torch.no_grad():
                    th_sub = build_context(bd_, q, return_internal=True, **ctx_kw)["int"]["th_pred"].double().cpu()
            if any(md in PHASE_ONLY for md in a.modes):
                bf_ = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in b.items()}
                with torch.no_grad():
                    th_full = build_context(bf_, q, return_internal=True, **ctx_kw)["int"]["th_pred"].double().cpu()
                th_full = th_full[torch.from_numpy(keep)]
                lk_, uk_ = bk["laser"].numpy(), bk["u"].numpy()
                ul_all = b["u"].numpy()
                # restarted segments: the first lattice return of a row that is not the row's first return, or after a gap
                new_row = np.r_[True, lk_[1:] != lk_[:-1]]
                row_first = np.array([ul_all[b["laser"].numpy() == k_].min() for k_ in lk_[new_row]])
                start = np.zeros(len(lk_), bool)
                start[np.where(new_row)[0]] = uk_[new_row] > row_first
                start[1:] |= (~new_row[1:]) & (np.diff(uk_) > GAP_UNITS)
                # the first 8 returns from each restart (within the same row)
                near = np.zeros(len(lk_), bool)
                for st in np.where(start)[0]:
                    e = st
                    while e < len(lk_) and e < st + 8 and lk_[e] == lk_[st]:
                        near[e] = True
                        e += 1
                res["n_restarts"] = int(start.sum())
            for mode in a.modes:
                if mode in PHASE_ONLY:
                    ovr = th_full.clone() if mode == "phfull" else torch.where(torch.from_numpy(near), th_full,
                                                                                torch.full_like(th_full, float("nan")))
                    res[mode] = float(bits_of(dict(bk, th_pred_ovr=ovr), q).sum())
                    continue
                fill_, lsrc, usrc = MODES[mode]
                ps, dg = pseudo_returns(b, keep, Ls, a.n_sec, q, A, C, m, h_off, fill_, lsrc, usrc)
                bt, coded, o = merged(bk, ps)
                assert int(coded.sum()) == int(keep.sum())
                if mode in PHASE_FREE and ps:
                    thp = torch.cat([torch.full((len(bk["laser"]),), float("nan"), dtype=torch.float64),
                                     torch.as_tensor(ps["_thp"], dtype=torch.float64)])[o]
                    nom = bt["th0"].double() + UNIT * bt["u"].double()
                    ovr = nom + torch.remainder(thp - nom + math.pi, 2 * math.pi) - math.pi   # on the row's branch
                    ovr[coded] = th_sub                       # the coded rows keep their order in the merge
                    bt = dict(bt, th_pred_ovr=ovr)
                res[mode] = float(bits_of(bt, q)[coded.numpy()].sum())
                res[f"diag_{mode}"] = dg
            row[qs] = res
        rows.append(row)
        msg = {qs: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row[qs].items()
                    if k in ("sub", "full", "interruptions") or k in MODES} for qs in (f"{q:g}" for q in a.posq)}
        print(f"  {i + 1} / {len(files)} {Path(f).stem} {json.dumps(msg)} ({time.time() - t_start:.0f} s)", flush=True)
    out = OUT / f"hb203_fill_{a.run}_{out_tag(a)}{a.tag}_n{a.n_sec}{a.out_tag}.json"
    out.write_text(json.dumps(rows))
    # summary: the lattice part's bits against the frame's total (HB-200's exact bpp x n)
    ex = {r["file"]: r for r in json.loads((OUT / f"sec_exact_{a.run}_{out_tag(a)}{a.tag}.json").read_text())}
    for q in a.posq:
        qs = f"{q:g}"
        rr = [r for r in rows if not r[qs].get("skip")]
        tot = np.array([ex[r["file"]][f"{qs}_{a.n_sec}"]["bpp"] * r["n"] for r in rr])
        d = {k: np.array([r[qs][k] for r in rr]) for k in ("sub", "full", *a.modes)}
        gap = (d["sub"] - d["full"]).sum()
        print(f"posQ {qs}: {len(rr)} frames with an octree part; against the total: full {100 * ((d['full'] - d['sub']) / tot).mean():+.3f}%"
              + "".join(f", {md} {100 * ((d[md] - d['sub']) / tot).mean():+.3f}%" for md in a.modes)
              + "; recovered share of the border loss: " + ", ".join(f"{md} {(d['sub'] - d[md]).sum() / gap:.2f}" for md in a.modes))
        for mode in a.modes:
            if mode in PHASE_ONLY:
                continue
            lo = np.nanmean([r[qs][f"diag_{mode}"]["laser_ok"] for r in rr])
            npd = np.mean([r[qs][f"diag_{mode}"]["n_pseudo"] for r in rr])
            print(f"   {mode}: pseudo returns / frame {npd:.0f}, laser right {100 * lo:.1f}%")


if __name__ == "__main__":
    main()
