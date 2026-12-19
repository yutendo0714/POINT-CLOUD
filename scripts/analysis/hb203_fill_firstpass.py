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
                   m: np.ndarray, h_off: float, fill: bool):
    """The pseudo returns (dict of per-point arrays, KNOWN keys) built from the octree part's voxels, and diagnostics."""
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
    maj = np.full(len(uv), -1)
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
    g[np.arange(K)[None, :] < Lv[:, None]] = np.inf
    kb = g.argmin(1)
    gb = g[np.arange(len(kb)), kb]
    use = (kb < Lmax) & np.isfinite(gb)
    diag = dict(n_vox=int(len(uv)), n_vox_rows=int(use.sum()),
                laser_ok=float((kb[use] == maj[use]).mean()) if use.any() else float("nan"))
    hk = h_offsets(kb, h_off) if h_off else None
    thp = firing_az(qd, hk)
    out = {k: [] for k in KNOWN}
    n_drop = 0
    for k in np.unique(kb[use]):
        sel = np.where(use & (kb == k))[0]
        li = np.where(keep & (laser == k))[0]                 # the row's lattice returns (array order = u order)
        if not len(li):
            n_drop += len(sel)
            continue
        t0 = th0[li[0]]
        nom = t0 + UNIT * u[li]
        vl = np.round((p[li] * 1000.0 + OFF_MM) / q)
        cl = (vl * q - OFF_MM) / 1000.0
        thl = firing_az(sensor_frame(m, cl), h_offsets(np.full(len(li), k), h_off) if h_off else None)
        thd = nom + wrap(thl - nom)                          # decoded firing azimuth on the row's branch
        # the pseudo returns' azimuths on the same branch: the nominal azimuth nearest to them in the row
        tp = t0 - 0.05 + np.mod(thp[sel] - t0 + 0.05, 2 * np.pi)
        order = np.argsort(thd, kind="stable")
        j = np.searchsorted(thd[order], tp, side="right") - 1   # the previous lattice return in azimuth
        ul = u[li]
        uh, ok = np.zeros(len(sel)), np.zeros(len(sel), bool)
        for t, (s, jj) in enumerate(zip(sel, j)):
            if jj >= 0:
                i = order[jj]
                uh[t] = ul[i] + np.round((tp[t] - thd[i]) / UNIT)
                nxt = ul[i + 1] if i + 1 < len(ul) else np.inf
                ok[t] = (uh[t] > ul[i]) and (uh[t] < nxt) and (nxt - ul[i] > GAP_UNITS)
            else:                                            # before the row's first lattice return
                uh[t] = ul[0] - np.round((thd[0] - tp[t]) / UNIT)
                ok[t] = uh[t] < ul[0]
        n_drop += int((~ok).sum())
        sel, uh, gsel = sel[ok], uh[ok], gb[sel[ok]]
        if fill and len(sel):
            hw = (q / 2000.0) / np.maximum(rho[sel], 1e-3) / UNIT     # the voxel's half extent in units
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
        # one pseudo return per firing: the voxel nearest its cone
        o = np.lexsort((gsel, uh))
        sel, uh = sel[o], uh[o]
        first = np.r_[True, uh[1:] != uh[:-1]]
        sel, uh = sel[first], uh[first]
        n = len(sel)
        out["p"].append(cen[sel])
        out["laser"].append(np.full(n, k))
        out["u"].append(uh)
        out["th0"].append(np.full(n, t0))
        out["m"].append(np.broadcast_to(m, (n, 6)))
        out["a"].append(np.full(n, A[k]))
        out["c"].append(np.full(n, C[k]))
        if h_off:
            out["h"].append(h_offsets(np.full(n, k), h_off))
        out["fid"].append(np.zeros(n, np.int64))
    diag["n_dropped"] = n_drop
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
        return bk, torch.ones(n0, dtype=torch.bool)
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
    return out, coded[o]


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
            for mode in ("one", "fill"):
                ps, dg = pseudo_returns(b, keep, Ls, a.n_sec, q, A, C, m, h_off, fill=(mode == "fill"))
                bt, coded = merged(bk, ps)
                assert int(coded.sum()) == int(keep.sum())
                res[mode] = float(bits_of(bt, q)[coded.numpy()].sum())
                res[f"diag_{mode}"] = dg
            row[qs] = res
        rows.append(row)
        msg = {qs: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row[qs].items()
                    if k in ("sub", "one", "fill", "full", "interruptions")} for qs in (f"{q:g}" for q in a.posq)}
        print(f"  {i + 1} / {len(files)} {Path(f).stem} {json.dumps(msg)} ({time.time() - t_start:.0f} s)", flush=True)
    out = OUT / f"hb203_fill_{a.run}_{out_tag(a)}{a.tag}_n{a.n_sec}.json"
    out.write_text(json.dumps(rows))
    # summary: the lattice part's bits against the frame's total (HB-200's exact bpp x n)
    ex = {r["file"]: r for r in json.loads((OUT / f"sec_exact_{a.run}_{out_tag(a)}{a.tag}.json").read_text())}
    for q in a.posq:
        qs = f"{q:g}"
        rr = [r for r in rows if not r[qs].get("skip")]
        tot = np.array([ex[r["file"]][f"{qs}_{a.n_sec}"]["bpp"] * r["n"] for r in rr])
        d = {k: np.array([r[qs][k] for r in rr]) for k in ("sub", "one", "fill", "full")}
        gap = (d["sub"] - d["full"]).sum()
        print(f"posQ {qs}: {len(rr)} frames with an octree part; against the total: full {100 * ((d['full'] - d['sub']) / tot).mean():+.3f}%"
              f", one {100 * ((d['one'] - d['sub']) / tot).mean():+.3f}%, fill {100 * ((d['fill'] - d['sub']) / tot).mean():+.3f}%"
              f"; recovered share of the border loss: one {(d['sub'] - d['one']).sum() / gap:.2f}, fill {(d['sub'] - d['fill']).sum() / gap:.2f}")
        for mode in ("one", "fill"):
            lo = np.nanmean([r[qs][f"diag_{mode}"]["laser_ok"] for r in rr])
            npd = np.mean([r[qs][f"diag_{mode}"]["n_pseudo"] for r in rr])
            print(f"   {mode}: pseudo returns / frame {npd:.0f}, laser right {100 * lo:.1f}%")


if __name__ == "__main__":
    main()
