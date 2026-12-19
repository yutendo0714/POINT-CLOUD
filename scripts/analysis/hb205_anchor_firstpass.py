"""HB-205 first pass (2026-12-20): send the phase where a lattice chain restarts, as a confident observation.

The lattice aims each return's ray at its laser's phase (decoded firing azimuth - 0.09 deg x the unit count) filtered
over the previous <= 32 returns of the row (pcc.lattice.context.build_context, azpred "kalman": steady-state gains
K = Pm / (Pm + R), R from each return's voxel blur, weights K_j prod (1 - K_k)). After a gap (HB-200's hybrid: a row
that stops at a sector border and starts again later, or starts mid-scan) the phase is stale or nominal, and at coarse
posQ (small gains) the error stays for many returns: HB-203's diagnostics put ~80% of the hybrid's lattice-context
border loss there.

Here the encoder sends, at every restart (decodable from the lattice part's steps: a row's first lattice return and
every return after a gap of more than G units), the residual between the true phase (the return's own true firing
azimuth on the row's branch, minus 0.09 deg x its units) and the decoder's prediction there, quantised with step D. The
decoder's phase for the next 32 returns of the row is the same filter with the stale observations replaced by one
observation of the sent phase just before the restart (gain Pm / (Pm + D^2 / 12 + jitter^2) at the restart's own Pm).
Per frame and rate: the lattice part's bits (model estimate) without and with the anchors, and the anchors' cost (the
empirical entropy of the quantised residuals over all frames' restarts, per rate and D).

  hybrid   the lattice part of HB-200's choices (0254, lambda 45, dev): its restarts;
  full     the whole frame (no hybrid): the rows' first returns and the natural gaps (e.g. 0254 at posQ 4 / 16 / 64).

  python scripts/analysis/hb205_anchor_firstpass.py hybrid --every 4 --posq 32 64
  python scripts/analysis/hb205_anchor_firstpass.py full --every 8 --posq 4 16 64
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
from laser_split_sectors import NB, OUT as OUT199, az_bin, files_for, load_lattice, out_tag  # noqa: E402
from pcc.lattice.context import UNIT, build_context, undo_motion  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM, wrap_pi  # noqa: E402

OUT = ROOT / "outputs/runs/ANA-HB205"
WK = 32
QK = (0.05e-3) ** 2
JIT = (0.02e-3) ** 2


def phase_parts(b: dict, q: float):
    """Per return (the batch's order): decoded offset (phase observation), steady-state gain, its prior variance, the
    cumulative log(1 - K), the nominal azimuth and the true phase (from the true point) - as build_context."""
    p, m, u, th0 = b["p"].double(), b["m"].double(), b["u"].double(), b["th0"].double()
    nom = th0 + UNIT * u
    hk = b.get("h")

    def fire_az(pts):
        qd = undo_motion(m, pts)
        th = torch.atan2(qd[:, 1], qd[:, 0])
        if hk is not None:
            th = th - torch.atan2(hk.double(), torch.sqrt((qd[:, 0] ** 2 + qd[:, 1] ** 2 - hk.double() ** 2).clamp_min(1e-6)))
        return qd, nom + wrap_pi(th - nom)

    vox = torch.round((p * 1000.0 + OFF_MM) / q)
    cen = (vox * q - OFF_MM) / 1000.0
    qd, thd = fire_az(cen)
    off = thd - UNIT * u
    Rk = JIT + (q / 1000.0 / math.sqrt(12.0) / qd.norm(dim=1).clamp_min(0.5)) ** 2
    Pm = 0.5 * (QK + torch.sqrt(QK * QK + 4.0 * QK * Rk))
    Kg = Pm / (Pm + Rk)
    Cl = torch.cumsum(torch.log1p(-Kg.clamp(max=1 - 1e-9)), 0)
    _, tht = fire_az(p)
    return off.numpy(), Kg.numpy(), Pm.numpy(), Cl.numpy(), nom.numpy(), (tht - UNIT * u).numpy()


def builtin_phase(off, Kg, Cl, laser):
    """The built-in Kalman phase for every return with an earlier return of its row in the window (NaN otherwise)."""
    N = len(off)
    est = np.full(N, np.nan)
    num = np.zeros(N)
    den = np.zeros(N)
    for s in range(1, WK + 1):
        t = np.arange(s, N)
        j = t - s
        ok = laser[j] == laser[t]
        w = np.where(ok, Kg[j] * np.exp(Cl[t - 1] - Cl[j]), 0.0)
        num[t] += w * off[j]
        den[t] += w
    est[den > 0] = num[den > 0] / den[den > 0]
    return est


def restarts(laser: np.ndarray, u: np.ndarray, gap: float) -> np.ndarray:
    """The chains' restarts: a return after a gap of more than `gap` units in its row, and a row's first return if it
    lies more than `gap` units after the row's start (u counts from the whole row's first return: a lattice part that
    starts mid-scan; the decoder knows it from the sectors' splits)."""
    first = np.r_[True, laser[1:] != laser[:-1]]
    return (first & (u > gap)) | np.r_[False, (laser[1:] == laser[:-1]) & (np.diff(u) > gap)]


def anchored_phase(off, Kg, Pm, Cl, laser, starts, phi_a, D):
    """The phase of the returns within WK of each restart: the sent phase phi_a (one observation just before the
    restart, gain Pm / (Pm + D^2/12 + jitter)) and the returns since the restart (built-in weights). NaN elsewhere."""
    N = len(off)
    est = np.full(N, np.nan)
    Ra = D * D / 12.0 + JIT
    for a in np.where(starts)[0]:
        Ka = Pm[a] / (Pm[a] + Ra)
        cl_before = Cl[a - 1] if a > 0 else 0.0
        e = a
        while e < N and e < a + WK and laser[e] == laser[a] and (e == a or not starts[e]):
            t = e
            j = np.arange(a, t)
            w = Kg[j] * np.exp(Cl[t - 1] - Cl[j]) if t > a else np.zeros(0)
            wa = Ka * (np.exp(Cl[t - 1] - cl_before) if t > a else 1.0)
            est[t] = (np.sum(w * off[j]) + wa * phi_a[a]) / (np.sum(w) + wa)
            e += 1
    return est


def entropy_bits(sym: np.ndarray) -> float:
    """Empirical entropy (bits per symbol) plus a two-part model cost (half log2 n per distinct symbol)."""
    if not len(sym):
        return 0.0
    _, c = np.unique(sym, return_counts=True)
    pr = c / c.sum()
    return float(-(pr * np.log2(pr)).sum() + 0.5 * len(c) * math.log2(max(len(sym), 2)) / len(sym))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["hybrid", "full"])
    ap.add_argument("--run", default="EXP-0254")
    ap.add_argument("--config", default="EXP-0254_lattice_dev_messages_h_off.yaml")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--dataset", default="dev", choices=["dev"])
    ap.add_argument("--tag", default="_lam45_fr300")
    ap.add_argument("--n-sec", type=int, default=16)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--posq", type=float, nargs="+", default=[32.0, 64.0])
    ap.add_argument("--steps", type=float, nargs="+", default=[0.25e-3, 0.5e-3, 1.0e-3], help="D (rad)")
    ap.add_argument("--gap", type=float, default=128.0,
                    help="units: a gap wider than this restarts the chain (a sector is ~250 units; natural gaps of a few "
                         "firings keep a usable phase - anchors there cost more than they save, 2026-12-20)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="compare the numpy filter with build_context's")
    a = ap.parse_args()
    assert a.device == "cpu"
    tl, model, ctx_kw, fb = load_lattice(a)
    assert ctx_kw.get("azpred") == "kalman" and not ctx_kw.get("sectors") and not ctx_kw.get("head_offsets")
    if a.what == "hybrid":
        choice = json.loads((OUT199 / f"sec_choice_{a.run}_{out_tag(a)}{a.tag}.json").read_text())
        files = [f for f in files_for(a.stride, a.dataset) if f in choice][:: a.every]
    else:
        files = files_for(a.stride, a.dataset)[:: a.every]
    if a.limit:
        files = files[: a.limit]
    ds = tl.frames_for(files, ctx_kw)
    rows = []
    t_start = time.time()
    for i, f in enumerate(files):
        b = collate([ds[i]])
        laser_all = b["laser"].numpy()
        p = b["p"].numpy()
        row = dict(file=f, n=int(len(laser_all)))
        for q in a.posq:
            qs = f"{q:g}"
            if a.what == "hybrid":
                Ls = np.array(choice[f][f"{qs}_{a.n_sec}"]["Ls"])
                keep = laser_all < Ls[az_bin(p[:, 0], p[:, 1]) // (NB // a.n_sec)]
                if keep.all() or not keep.any():
                    row[qs] = dict(skip=True)
                    continue
                kt = torch.from_numpy(keep)
                bk = {k: (v[kt] if torch.is_tensor(v) and v.shape[:1] == kt.shape and k not in ("pp", "fid_pp") else v)
                      for k, v in b.items()}
            else:
                bk = b
            lk, uk = bk["laser"].numpy(), bk["u"].numpy()
            off, Kg, Pm, Cl, nom, ph_true = phase_parts(bk, q)
            with torch.no_grad():
                th_in = build_context(bk, q, return_internal=True, **ctx_kw)["int"]["th_pred"].double().numpy()

                def bits(extra: dict) -> float:
                    bb = dict(bk, **extra)
                    ctx = tl.with_messages(tl.with_feedback(build_context(bb, q, **ctx_kw), fb, bb, q, ctx_kw), model)
                    return float(model(ctx).double().sum())

                res = dict(base=bits({}))
            ph0 = th_in - UNIT * uk                         # the decoder's phase prediction (built-in)
            if a.check:
                est = builtin_phase(off, Kg, Cl, lk)
                ok = np.isfinite(est)
                res["check_max_mrad"] = float(np.max(np.abs(est[ok] - ph0[ok])) * 1e3) if ok.any() else 0.0
            st = restarts(lk, uk, a.gap)
            r = wrap_pi(torch.from_numpy(ph_true - ph0)).numpy()   # the residual the encoder sends at a restart
            res["n_restarts"] = int(st.sum())
            res["rms_res_mrad"] = float(np.sqrt(np.mean(r[st] ** 2)) * 1e3)
            for D in a.steps:
                sym = np.round(r / D)
                phi_a = ph0 + sym * D
                est = anchored_phase(off, Kg, Pm, Cl, lk, st, phi_a, D)
                ovr = torch.from_numpy(np.where(np.isfinite(est), est + UNIT * uk, np.nan))
                with torch.no_grad():
                    res[f"anc_{D * 1e3:g}"] = bits(dict(th_pred_ovr=ovr))
                res[f"sym_{D * 1e3:g}"] = sym[st].astype(np.int64).tolist()
            row[qs] = res
        rows.append(row)
        print(f"  {i + 1} / {len(files)} {Path(f).stem} " + json.dumps(
            {qs: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r_.items() if not k.startswith("sym_")}
             for qs, r_ in row.items() if isinstance(r_, dict)}) + f" ({time.time() - t_start:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"anchor_{a.what}_{a.run}_e{a.every}.json").write_text(json.dumps(rows))
    for q in a.posq:
        qs = f"{q:g}"
        rr = [r for r in rows if not r[qs].get("skip")]
        n = np.array([r["n"] for r in rr], float)
        base = np.array([r[qs]["base"] for r in rr])
        print(f"posQ {qs}: {len(rr)} frames, restarts / frame {np.mean([r[qs]['n_restarts'] for r in rr]):.0f}, "
              f"residual rms {np.mean([r[qs]['rms_res_mrad'] for r in rr]):.2f} mrad"
              + (f", check max {max(r[qs]['check_max_mrad'] for r in rr):.2e} mrad" if a.check else ""))
        for D in a.steps:
            k = f"{D * 1e3:g}"
            anc = np.array([r[qs][f"anc_{k}"] for r in rr])
            allsym = np.concatenate([np.array(r[qs][f"sym_{k}"]) for r in rr])
            hb = entropy_bits(allsym)
            side = np.array([hb * len(r[qs][f"sym_{k}"]) for r in rr])
            print(f"   D {k} mrad: model {((anc - base) / n).mean():+.4f} bpp, side {(side / n).mean():+.4f} bpp "
                  f"({hb:.2f} bit / restart), net {((anc + side - base) / n).mean():+.4f} bpp "
                  f"= {100 * ((anc + side - base) / base).mean():+.2f}% of the lattice bits")


if __name__ == "__main__":
    main()
