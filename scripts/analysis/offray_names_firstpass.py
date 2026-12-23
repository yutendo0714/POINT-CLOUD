"""HB-221 follow-up first pass (2026-12-23, geometry + the model's lateral costs, no training): for returns whose voxel
the predicted ray does NOT cross (mode 2 names them by the centre's projection, with a lateral correction dv != 0),
how often is there another segment within the encoder's window whose ray voxel is closer to the voxel (smaller
|dv|_1, still |dv| <= 1 per axis), and what would that name cost under the model (range mass + lateral probability)?

Runs the real encoder (scripts/lattice/real_codec.py, --free, encode only, kw lat_canon 2) with a read-only wrapper
around codec.choose_symbols (the decisions are the original's): per return in the window, the true (canonical, mode 2)
name's cost and |dv|_1, and the cheapest / the smallest-|dv| alternative name among the segments whose ray voxel is a
+-1 neighbour of the voxel.

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 python scripts/analysis/offray_names_firstpass.py \
      --out outputs/runs/ANA-HB147/offray_0255_q16.json -- --run EXP-0255 --seqs 08 --frames 1 --offset 0 --posq 16 \
      --free --decode-first 0 --device cpu --kw '{"lat_edge":true,"lat_canon":2,...}'
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.codec import S0, S1, _lm, lat_logp, on_ray, ray_segments, vox_at  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

ORIG = codec.choose_symbols
ACC: dict[str, dict[str, list]] = {}


def stats(model, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, ne, posq, lat_state, win: float = 8.0):
    of, df = o_f[ne], d_f[ne]
    w = win * posq / 1000.0
    lo = (s_f[ne] - w).clamp(min=S0)
    hi = (s_f[ne] + w).clamp(max=S1)
    a_, b_, valid = ray_segments(of, df, lo, hi, posq)
    B, C = a_.shape
    mid = 0.5 * (a_ + b_)
    r = vox_at(mid, of, df, posq)                                           # (B, C, 3)
    vt = vt_true[ne]
    onr = on_ray(vt[:, None], of, df, posq)[:, 0]                            # mode 2: (own segment, 0)
    dv = (vt[:, None, :] - r)                                               # (B, C, 3)
    near = valid & (dv.abs().max(2).values <= 1)
    l1 = dv.abs().sum(2)
    is_t = (r == vp_t[ne][:, None, :]).all(2) & valid                       # the canonical (true) name's segment
    has_t = is_t.any(1)
    # costs of the near names under the model: range mass + lateral log2 probability
    lm = _lm(mix, ne, a_, b_) / np.log(2.0)
    pos = of[:, None, :] + mid[..., None] * df[:, None, :]
    frac = ((pos * 1000.0 + OFF_MM) / posq - r).clamp(-1, 1)
    smid = mid.clamp_min(0.5)
    base = lat_base[ne]
    lf = torch.cat([frac, base[:, None, 3:6].expand(B, C, 3), (torch.log(smid) / 4.0)[..., None],
                    base[:, None, 7:].expand(B, C, base.shape[1] - 7)], 2).reshape(B * C, -1)
    zz = z[ne][:, None, :].expand(B, C, z.shape[1]).reshape(B * C, -1)
    with torch.no_grad():
        lp = lat_logp(model, zz, lf, dv.to(torch.int64).clamp(-7, 7).reshape(-1, 3), lat_state).view(B, C)
    cost = torch.where(near, -(lm + lp), torch.full_like(lm, float("inf")))
    off = (~onr) & has_t
    jt = is_t.to(torch.int64).argmax(1)
    c_true = cost.gather(1, jt[:, None])[:, 0]
    l1_true = l1.gather(1, jt[:, None])[:, 0]
    l1_alt = torch.where(near & ~is_t, l1, torch.full_like(l1, 99.0))
    min_l1 = l1_alt.min(1).values
    j_min = l1_alt.argmin(1)
    c_minl1 = cost.gather(1, j_min[:, None])[:, 0]
    c_best = torch.where(~is_t, cost, torch.full_like(cost, float("inf"))).min(1).values
    q = f"{float(posq)}"
    a = ACC.setdefault(q, {k: [] for k in ("n", "off", "l1_true", "smaller", "c_true", "c_minl1", "c_best")})
    a["n"].append(int(len(ne)))
    a["off"].append(int(off.sum()))
    m = off
    a["l1_true"].append(l1_true[m].numpy())
    a["smaller"].append((min_l1[m] < l1_true[m]).numpy())
    a["c_true"].append(c_true[m].numpy())
    a["c_minl1"].append(c_minl1[m].numpy())
    a["c_best"].append(c_best[m].numpy())


def wrapper(model, fs, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true, ne, posq, lat_state,
            win: float = 8.0, mdl=None):
    if len(ne):
        stats(model, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, ne, posq, lat_state, win)
    return ORIG(model, fs, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true, ne, posq, lat_state,
                win=win, mdl=mdl)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    codec.choose_symbols = wrapper
    import real_codec
    sys.argv = ["real_codec.py"] + rest
    real_codec.main()
    out = {}
    for q, d in ACC.items():
        n, off = sum(d["n"]), sum(d["off"])
        l1t = np.concatenate(d["l1_true"])
        sm = np.concatenate(d["smaller"])
        ct, cm, cb = (np.concatenate(d[k]) for k in ("c_true", "c_minl1", "c_best"))
        fin = np.isfinite(ct)
        gain_min = np.where(sm & np.isfinite(cm) & fin, ct - cm, 0.0)       # if the smaller-|dv| name were canonical
        gain_best = np.where(np.isfinite(cb) & fin, np.maximum(ct - cb, 0.0), 0.0)
        out[q] = dict(returns=n, off_ray=off, off_share=off / max(n, 1),
                      l1_true_hist={int(k): int((l1t == k).sum()) for k in (1, 2, 3)},
                      smaller_share_of_off=float(sm.mean()) if len(sm) else 0.0,
                      gain_if_min_l1_bpp=float(gain_min.sum() / max(n, 1)),
                      gain_if_min_l1_mean_bits=float(gain_min[sm].mean()) if sm.any() else 0.0,
                      gain_if_cheapest_bpp=float(gain_best.sum() / max(n, 1)))
        print(f"posQ {q}: {n} returns, off the ray {off} ({off / max(n, 1):.1%}); |dv|_1 of their names "
              f"{out[q]['l1_true_hist']}; a smaller-|dv| name exists for {out[q]['smaller_share_of_off']:.1%}; "
              f"sending it instead (same model): {out[q]['gain_if_min_l1_bpp']:+.4f} bpp "
              f"({out[q]['gain_if_min_l1_mean_bits']:+.3f} bit each); the cheapest name (upper bound): "
              f"{out[q]['gain_if_cheapest_bpp']:+.4f} bpp", flush=True)
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
