"""HB-166 (b) follow-up (2026-12-18, ANA-0024 section 4.7): is the loss of the fixed range-image window (EXP-0235)
inherent to a fixed grid, or a consequence of where its columns come from?

EXP-0235 puts a decoded return in the column of its decoded azimuth (the voxel centre's azimuth, blurred by the voxel
at coarse posQ: 6.4 cm at 10 m is 0.37 deg, two columns of 2048) and looks the target up at its predicted azimuth.
Here, without training, the windows' slots under other column sources for the decoded returns:

  decoded   the voxel centre's azimuth (EXP-0235)
  smoothed  the Kalman estimate of the return (nominal azimuth from the steps + the laser's filtered offset, updated
            with the return's own decoded azimuth; decodable)
  true      the true azimuth (oracle, the best any fixed grid could do)

and widths W (columns per revolution). The target's column is always its predicted azimuth (th_pred; for "true", its
true azimuth). Per point kind: the laser's previous return L1 kept in the 8 chain pixels, the distinct returns in the
chain pixels, and of the graph's two returns straddling the predicted azimuth on the row above, the share kept in the
grid's 12-pixel window (validity in the decoding order ignored: the graph's straddling returns are decoded).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python scripts/analysis/grid_columns.py --n 6 --posq 16 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import UNIT, build_context, undo_motion  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, load_config, make_model  # noqa: E402

KINDS = ["smooth", "slope", "step"]


def first_in_pixel(laser, col, W):
    """Pixel key -> the first return (scan order) in it."""
    key = laser.astype(np.int64) * W + col
    order = np.argsort(key, kind="stable")
    ks = key[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    return ks[first], order[first]


def lookup(gk, gi, laser, col, W):
    key = laser.astype(np.int64) * W + np.mod(col, W)
    j = np.searchsorted(gk, key).clip(max=len(gk) - 1)
    hit = (gk[j] == key) & (laser >= 0)
    return np.where(hit, gi[j], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238", help="the context settings (prev 8, rows 12 / 8 / 4, Kalman azimuth)")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 64.0])
    ap.add_argument("--widths", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    kw = make_model(cfg["model"])[1]
    P = kw["prev"]
    offs1 = np.array(kw["rows_above"][0][1])
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", [a.seq], 1)]
    files = files[:: max(1, len(files) // a.n)][: a.n]
    ds = frames_for(files, kw)
    srcs = ["decoded", "smoothed", "true"]
    res = {}
    for q in a.posq:
        acc = {}
        kinds = []
        with torch.no_grad():
            for i in range(len(ds)):
                b = collate([ds[i]])
                ctx = build_context(b, q, **kw, return_internal=True)
                th_pred = ctx["int"]["th_pred"].double().numpy()
                p = b["p"]
                laser = b["laser"].numpy()
                N = len(laser)
                u = b["u"].double()
                nom = (b["th0"] + UNIT * u).double()
                vox = torch.round((p * 1000.0 + OFF_MM) / q)
                cen = (vox * q - OFF_MM) / 1000.0
                qd = undo_motion(b["m"], cen).double()
                qt = undo_motion(b["m"], p).double()
                wrap = lambda x: torch.remainder(x + math.pi, 2 * math.pi) - math.pi
                thd = (nom + wrap(torch.atan2(qd[:, 1], qd[:, 0]) - nom)).numpy()
                tht = (nom + wrap(torch.atan2(qt[:, 1], qt[:, 0]) - nom)).numpy()
                # smoothed: the prior th_pred updated with the return's own decoded azimuth (Kalman gain as context.py)
                Qk = (0.05e-3) ** 2
                Rk = ((0.02e-3) ** 2 + (q / 1000.0 / math.sqrt(12.0) / qd.norm(dim=1).clamp_min(0.5)) ** 2).numpy()
                Pm = 0.5 * (Qk + np.sqrt(Qk * Qk + 4.0 * Qk * Rk))
                Kg = Pm / (Pm + Rk)
                ths = th_pred + Kg * (thd - th_pred)
                # point kinds
                r = np.linalg.norm(p.numpy(), axis=1)
                prev_same = np.r_[False, laser[1:] == laser[:-1]]
                rel = np.full(N, np.inf)
                rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
                kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
                kinds.append(kind)
                idx = np.arange(N)
                # the graph's straddling returns on the row above: ranks of the decoded azimuths around th_pred
                key = laser.astype(np.float64) * 1e3 + thd
                srt = np.argsort(key, kind="stable")
                ks = key[srt]
                j0 = np.searchsorted(ks, (laser - 1) * 1e3 + th_pred)
                st = []
                for d_ in (-1, 0):
                    jj = (j0 + d_).clip(0, N - 1)
                    g = srt[jj]
                    st.append(np.where((laser[g] == laser - 1) & (laser >= 1), g, -1))
                # the graph's own row-above window (ranks around th_pred), ranked by the decoded / smoothed azimuths:
                # does it hold the true straddling pair (the two returns of the row above whose true azimuths
                # straddle the target's true azimuth; oracle), and at the centre (ranks -1, 0)?
                kt = laser.astype(np.float64) * 1e3 + tht
                srt_t = np.argsort(kt, kind="stable")
                j0t = np.searchsorted(kt[srt_t], (laser - 1) * 1e3 + tht)
                tst = [np.where((laser[srt_t[(j0t + d_).clip(0, N - 1)]] == laser - 1) & (laser >= 1),
                                srt_t[(j0t + d_).clip(0, N - 1)], -1) for d_ in (-1, 0)]
                for rs, th_r in (("decoded", thd), ("smoothed", ths)):
                    kr = laser.astype(np.float64) * 1e3 + th_r
                    sr = np.argsort(kr, kind="stable")
                    j0r = np.searchsorted(kr[sr], (laser - 1) * 1e3 + th_pred)
                    Wn = np.stack([np.where(laser[sr[(j0r + o).clip(0, N - 1)]] == laser - 1, sr[(j0r + o).clip(0, N - 1)], -2)
                                   for o in offs1], 1)
                    cen = Wn[:, [int(np.where(offs1 == -1)[0][0]), int(np.where(offs1 == 0)[0][0])]]
                    inw = sum(((Wn == g[:, None]).any(1) & (g >= 0)).astype(np.int64) for g in tst)
                    atc = sum(((cen == g[:, None]).any(1) & (g >= 0)).astype(np.int64) for g in tst)
                    ntt = sum((g >= 0).astype(np.int64) for g in tst)
                    for nm, v in (("inw", inw), ("atc", atc), ("ntt", ntt)):
                        acc.setdefault(("graph", rs, nm), []).append(v)
                for W in a.widths:
                    cf = W / (2 * math.pi)
                    for s in srcs:
                        th_ret = {"decoded": thd, "smoothed": ths, "true": tht}[s]
                        th_tg = tht if s == "true" else th_pred
                        col = np.floor(np.mod(th_ret, 2 * math.pi) * cf).astype(np.int64).clip(0, W - 1)
                        colt = np.floor(np.mod(th_tg, 2 * math.pi) * cf).astype(np.int64).clip(0, W - 1)
                        gk, gi = first_in_pixel(laser, col, W)
                        # chain pixels: the 8 columns left of the target's, previous returns only
                        Cp = np.stack([lookup(gk, gi, laser, colt - k, W) for k in range(1, P + 1)], 1)
                        Cp = np.where((Cp >= 0) & (Cp < idx[:, None]), Cp, -1)
                        l1 = (Cp == (idx - 1)[:, None]).any(1) & prev_same
                        ndist = (Cp >= 0).sum(1)                      # one return per pixel
                        # row above: the 12 pixels at the target's column + offs
                        R1 = np.stack([lookup(gk, gi, laser - 1, colt + o, W) for o in offs1], 1)
                        kept = sum(((R1 == g[:, None]).any(1) & (g >= 0)).astype(np.int64) for g in st)
                        nst = sum((g >= 0).astype(np.int64) for g in st)
                        nrow = (R1 >= 0).sum(1)
                        for nm, v in (("l1", l1), ("nprev", ndist), ("kept", kept), ("nst", nst), ("nrow", nrow)):
                            acc.setdefault((W, s, nm), []).append(v)
                print(f"[q={q:g} {i + 1}/{len(ds)}] {Path(files[i]).stem}: {N} points", flush=True)
        K = np.concatenate(kinds)
        out = {}
        for W in a.widths:
            for s in srcs:
                A = {nm: np.concatenate(acc[(W, s, nm)]) for nm in ("l1", "nprev", "kept", "nst", "nrow")}
                e = {}
                line = []
                for ki, kn in enumerate(KINDS + ["all"]):
                    m = (K == ki) if kn != "all" else (K <= 2)
                    e[kn] = {"l1": float(A["l1"][m].mean()), "nprev": float(A["nprev"][m].mean()),
                             "straddle_kept": float(A["kept"][m].sum() / max(1, A["nst"][m].sum())),
                             "nrow1": float(A["nrow"][m].mean())}
                    line.append(f"{kn} L1 {e[kn]['l1'] * 100:5.1f}% prev {e[kn]['nprev']:.2f} strad "
                                f"{e[kn]['straddle_kept'] * 100:5.1f}% row1 {e[kn]['nrow1']:.2f}")
                out[f"W{W}_{s}"] = e
                print(f"posQ {q:g} W {W} {s:8s} | " + " | ".join(line), flush=True)
        for rs in ("decoded", "smoothed"):
            A = {nm: np.concatenate(acc[("graph", rs, nm)]) for nm in ("inw", "atc", "ntt")}
            e = {}
            for ki, kn in enumerate(KINDS + ["all"]):
                m = (K == ki) if kn != "all" else (K <= 2)
                e[kn] = {"true_straddle_in_window": float(A["inw"][m].sum() / max(1, A["ntt"][m].sum())),
                         "true_straddle_at_centre": float(A["atc"][m].sum() / max(1, A["ntt"][m].sum()))}
            out[f"graph_{rs}"] = e
            print(f"posQ {q:g} graph ranks by {rs:8s} | " + " | ".join(
                f"{kn} true straddle in window {e[kn]['true_straddle_in_window'] * 100:5.1f}% at centre "
                f"{e[kn]['true_straddle_at_centre'] * 100:5.1f}%" for kn in KINDS + ["all"]), flush=True)
        res[f"{q:g}"] = out
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
