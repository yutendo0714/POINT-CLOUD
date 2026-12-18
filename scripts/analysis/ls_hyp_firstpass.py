"""ANA-0024 4.15 (2026-12-19): is there a decodable range prediction the model does not already carry?

The model's hypotheses are exact geometric constructions through 2-3 decoded voxel centres (the planes through the
previous firing and the row above, the line through the two previous firings); at coarse rates each centre is off by up
to half a voxel, and a 2-point extrapolation doubles that. Classical lossless image coders fit their predictor by least
squares over a causal window instead (the noise averages out). This builds, per point, the least-squares line of range
against the data's azimuth units through the laser's previous k decoded returns (voxel centres, as the decoder has them),
turns it into a Gaussian on the coded interval (the voxseg segment [tin, tout] on the frame ray), and mixes it with the
trained model's probability of the same interval: p = w p_model + (1 - w) p_LS (a fixed, decodable mixture). If the
mixture lowers the bits, the least-squares hypothesis carries information the model lacks (an anchor worth training).
The mixture's weight and the Gaussian's width are fitted on the even frames and reported on the odd ones.

  python scripts/analysis/ls_hyp_firstpass.py --run EXP-0238 --posq 16 64 --stride 400
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback, with_messages  # noqa: E402


def ls_line(u, s, laser, k):
    """Per point: the least-squares line s = a + b (u - u_t) through the laser's previous k returns (all k in the same
    laser and before the point), evaluated at the point: (mu, residual rms, leverage term, valid)."""
    n = len(u)
    U = np.zeros((n, k))
    S = np.zeros((n, k))
    ok = np.ones(n, bool)
    for j in range(1, k + 1):
        idx = np.arange(n) - j
        okj = idx >= 0
        idc = np.clip(idx, 0, n - 1)
        okj &= laser[idc] == laser
        ok &= okj
        U[:, j - 1] = u[idc] - u
        S[:, j - 1] = s[idc]
    ub, sb = U.mean(1), S.mean(1)
    sxx = ((U - ub[:, None]) ** 2).sum(1)
    sxy = ((U - ub[:, None]) * (S - sb[:, None])).sum(1)
    ok &= sxx > 1e-9
    b = np.where(ok, sxy / np.where(sxx > 1e-9, sxx, 1.0), 0.0)
    a = sb - b * ub                                   # value at u - u_t = 0
    res = S - (a[:, None] + b[:, None] * U)
    rms = np.sqrt((res ** 2).sum(1) / max(k - 2, 1))
    lev = 1.0 / k + ub ** 2 / np.where(sxx > 1e-9, sxx, 1.0)
    return a, rms, lev, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0238")
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0, 64.0])
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--seqs", default="08")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--oracle", action="store_true",
                    help="also the ceiling of a precise surface prior (diagnostic only, not decodable): the mean of the "
                         "true ranges of the laser's previous and next returns (k = 0 in the output)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", a.seqs.split(","), a.stride)]
    ds = frames_for(files, kw)
    rec = {f"{q:g}": [] for q in a.posq}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            p = b["p"].numpy()
            laser = b["laser"].numpy()
            u = b["u"].numpy().astype(np.float64)
            r = np.linalg.norm(p, axis=1)
            prev_same = np.r_[False, laser[1:] == laser[:-1]]
            rel = np.full(len(p), np.inf)
            rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
            kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
            bd = {k_: v.to(a.device) for k_, v in b.items()}
            for q in a.posq:
                ctx = build_context(bd, q, **kw, return_internal=True)
                model(with_messages(with_feedback(ctx, fb, bd, q, kw), model))
                rng = model.last_parts[0].cpu().numpy()
                tin = np.exp(ctx["lo"].double().cpu().numpy())
                tout = np.exp(ctx["hi"].double().cpu().numpy())
                o_f = ctx["int"]["o_f"].double().cpu().numpy()
                qd = (np.round((p * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0     # decoded voxel centres
                s_dec = np.linalg.norm(qd - o_f, axis=1)                             # their range from the frame origin
                fr = dict(frame=i, rng=rng, tin=tin, tout=tout, kind=kind, r=r)
                for k in a.ks:
                    mu, rms, lev, ok = ls_line(u, s_dec, laser, k)
                    fr[f"k{k}"] = (mu, rms, lev, ok)
                if a.oracle:
                    s_true = np.linalg.norm(p - o_f, axis=1)
                    n_ = len(p)
                    ip, inx = np.clip(np.arange(n_) - 1, 0, n_ - 1), np.clip(np.arange(n_) + 1, 0, n_ - 1)
                    ok = (laser[ip] == laser) & (laser[inx] == laser) & (np.arange(n_) > 0) & (np.arange(n_) < n_ - 1)
                    mu = 0.5 * (s_true[ip] + s_true[inx])
                    fr["k0"] = (mu, np.zeros(n_), np.zeros(n_), ok)
                rec[f"{q:g}"].append(fr)
            print(i, len(p), flush=True)
    out = {}
    LN2 = np.log(2.0)
    for qs, frs in rec.items():
        q = float(qs)
        tr = [f for f in frs if f["frame"] % 2 == 0]
        te = [f for f in frs if f["frame"] % 2 == 1] or tr
        cat = lambda fs, key: np.concatenate([f[key] for f in fs])                     # noqa: E731
        out[qs] = {}
        for k in ([0] if a.oracle else []) + list(a.ks):
            def bits_mix(fs, s0, lam, w):
                rng = cat(fs, "rng")
                pm = np.exp2(-rng)
                mu = np.concatenate([f[f"k{k}"][0] for f in fs])
                rms = np.concatenate([f[f"k{k}"][1] for f in fs])
                lev = np.concatenate([f[f"k{k}"][2] for f in fs])
                ok = np.concatenate([f[f"k{k}"][3] for f in fs])
                tin, tout = cat(fs, "tin"), cat(fs, "tout")
                sig = np.sqrt((s0 / 1000.0) ** 2 + (lam * rms) ** 2 * (1.0 + lev)) if k > 2 else \
                    np.sqrt((s0 / 1000.0) ** 2 + (lam * q / 1000.0) ** 2 * (1.0 + lev)) if k == 2 else \
                    np.full_like(rms, s0 / 1000.0 * lam)
                pl = ndtr((tout - mu) / sig) - ndtr((tin - mu) / sig)
                pmix = np.where(ok, w * pm + (1 - w) * np.clip(pl, 0, 1), pm)
                return -np.log2(np.maximum(pmix, 1e-30)), rng, ok
            best = None
            for s0 in (5, 10, 15, 20, 30, 45):
                for lam in ((0.5, 1.0, 1.5, 2.0) if k > 2 else (0.5, 1.0, 2.0) if k == 2 else (0.7, 1.0, 1.4)):
                    for w in ((0.5, 0.7, 0.8, 0.9, 0.95) if k else (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)):
                        bm, rng, _ = bits_mix(tr, s0, lam, w)
                        if best is None or bm.mean() < best[0]:
                            best = (bm.mean(), s0, lam, w)
            _, s0, lam, w = best
            bm, rng, ok = bits_mix(te, s0, lam, w)
            kind = cat(te, "kind")
            res = dict(k=k, sigma0_mm=s0, lam=lam, w=w, valid=float(ok.mean()),
                       model_range=float(rng.mean()), mix_range=float(bm.mean()),
                       delta_pct=float(100 * (bm.mean() / rng.mean() - 1)))
            for c, name in enumerate(["smooth", "slope", "step"]):
                m = kind == c
                res[name] = dict(share=float(m.mean()), model=float(rng[m].mean()), mix=float(bm[m].mean()))
            out[qs][f"k{k}"] = res
            print(f"posQ {qs} k={k:2d} (fit on even frames: s0 {s0} mm, lam {lam}, w {w}; valid {ok.mean():.1%}): range bits "
                  f"model {rng.mean():.4f} -> mixture {bm.mean():.4f} ({res['delta_pct']:+.2f}%) | smooth "
                  f"{res['smooth']['model']:.3f}->{res['smooth']['mix']:.3f}, slope {res['slope']['model']:.3f}->"
                  f"{res['slope']['mix']:.3f}, step {res['step']['model']:.3f}->{res['step']['mix']:.3f}", flush=True)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
