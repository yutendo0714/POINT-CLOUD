"""HB-221 follow-up first pass (2026-12-24, no training): mode 2 names a voxel the ray crosses by (its own segment, 0).
When the voxel's centre projects into a neighbouring segment, the centre name (that segment, dv != 0) was HB-145's.
The ray name saves lateral bits but its segment can be short (the ray clips a corner of the voxel), which costs range
bits. Is there a segment length below which the centre name is cheaper on average (a decodable rule: the decoder
knows every segment's length)?

Runs the real encoder (scripts/lattice/real_codec.py, --free, encode only, kw lat_canon 2) with a read-only wrapper
around codec.choose_symbols; for the returns whose ray name differs from their centre name: the ray segment's length
(relative to posQ), and both names' costs under the model (range mass of the segment + lateral log2 probability,
unrenormalised).

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 python scripts/analysis/renamed_tradeoff_firstpass.py \
      --out outputs/runs/ANA-HB147/renamed_0255_q16.json -- --run EXP-0255 --seqs 08 --frames 1 --offset 0 --posq 16 \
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
from pcc.lattice.codec import _lm, lat_logp, on_ray, seg_of, vox_at  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

ORIG = codec.choose_symbols
ACC: dict[str, dict[str, list]] = {}
BINS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 10.0]       # ray segment length / posQ


def name_cost(model, mix, z, ne, of, df, v, lat_base, posq, lat_state, dv):
    """Range mass of v's segment on the ray + the lateral log2 probability of dv there (bits)."""
    tin, tout = seg_of(v[:, None], of, df, posq)
    tin, tout = tin[:, 0], tout[:, 0]
    lm = _lm(mix, ne, tin[:, None], tout[:, None])[:, 0] / np.log(2.0)
    mid = 0.5 * (tin + tout)
    pos = of + mid[:, None] * df
    frac = ((pos * 1000.0 + OFF_MM) / posq - v).clamp(-1, 1)
    smid = mid.clamp_min(0.5)
    base = lat_base[ne]
    lf = torch.cat([frac, base[:, 3:6], (torch.log(smid) / 4.0)[:, None], base[:, 7:]], 1)
    with torch.no_grad():
        lp = lat_logp(model, z[ne], lf, dv.to(torch.int64).clamp(-7, 7), lat_state)
    return -(lm + lp), tout - tin


def stats(model, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, ne, posq, lat_state):
    of, df = o_f[ne], d_f[ne]
    vt = vt_true[ne]
    onr = on_ray(vt[:, None], of, df, posq)[:, 0]
    cen = (vt * posq - OFF_MM) / 1000.0
    sc = ((cen - of) * df).sum(1)
    rc = torch.round(((of + sc[:, None] * df) * 1000.0 + OFF_MM) / posq)            # the centre name's ray voxel
    renamed = onr & ~(rc == vt).all(1)
    q = f"{float(posq)}"
    a = ACC.setdefault(q, {"n": [], "onr": [], "ren": [], "len": [], "c_ray": [], "c_cen": []})
    a["n"].append(int(len(ne)))
    a["onr"].append(int(onr.sum()))
    a["ren"].append(int(renamed.sum()))
    if renamed.any():
        idx = renamed.nonzero().flatten()
        nr = ne[idx]
        c_ray, ln = name_cost(model, mix, z, nr, of[idx], df[idx], vt[idx], lat_base, posq, lat_state,
                              torch.zeros(len(idx), 3))
        c_cen, _ = name_cost(model, mix, z, nr, of[idx], df[idx], rc[idx], lat_base, posq, lat_state,
                             vt[idx] - rc[idx])
        a["len"].append((ln * 1000.0 / posq).numpy())
        a["c_ray"].append(c_ray.numpy())
        a["c_cen"].append(c_cen.numpy())


def wrapper(model, fs, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true, ne, posq, lat_state,
            win: float = 8.0, mdl=None):
    if len(ne):
        stats(model, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, ne, posq, lat_state)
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
        n, onr, ren = sum(d["n"]), sum(d["onr"]), sum(d["ren"])
        ln, cr, cc = (np.concatenate(d[k]) if d[k] else np.zeros(0) for k in ("len", "c_ray", "c_cen"))
        ok = np.isfinite(cr) & np.isfinite(cc)
        ln, cr, cc = ln[ok], cr[ok], cc[ok]
        rows = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = (ln >= lo) & (ln < hi)
            rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), mean_ray_minus_centre=float((cr[m] - cc[m]).mean()) if m.any()
                             else 0.0, centre_cheaper=float((cc[m] < cr[m]).mean()) if m.any() else 0.0))
        # the best single threshold: the centre name below tau, the ray name above (bits saved per return, vs mode 2)
        best = (0.0, 0.0)
        for tau in sorted(set([0.0] + [b for b in BINS[1:-1]])):
            g = float(np.where(ln < tau, cr - cc, 0.0).sum() / max(n, 1))
            if g > best[1]:
                best = (tau, g)
        oracle = float(np.maximum(cr - cc, 0.0).sum() / max(n, 1))
        out[q] = dict(returns=n, on_ray=onr, renamed=ren, renamed_share=ren / max(n, 1), bins=rows,
                      best_tau=best[0], best_tau_gain_bpp=best[1], per_return_oracle_bpp=oracle,
                      total_ray_minus_centre_bpp=float((cr - cc).sum() / max(n, 1)))
        print(f"posQ {q}: {n} returns, on the ray {onr / max(n, 1):.1%}, renamed by mode 2 {ren / max(n, 1):.2%}; "
              f"ray - centre name cost summed {out[q]['total_ray_minus_centre_bpp']:+.4f} bpp; best length threshold "
              f"{best[0]} posQ saves {best[1]:.4f} bpp; per-return choice (upper bound) {oracle:.4f} bpp", flush=True)
        for r in rows:
            if r["n"]:
                print(f"   length {r['lo']}-{r['hi']} posQ: {r['n']} returns, ray - centre {r['mean_ray_minus_centre']:+.2f} "
                      f"bit, centre cheaper for {r['centre_cheaper']:.0%}", flush=True)
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
