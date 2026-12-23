"""First pass (2026-12-23, no training): how much of the lattice's coding probability sits on codes that are not the
canonical code of their voxel?

A return's voxel v is sent as (ray segment s, lateral correction dv) with v = r_s + dv, r_s the voxel the ray crosses
in s. Since HB-145 (split: center) the canonical code of v is the segment containing the projection of v's centre on
the ray (the decoder can compute it: the ray, the voxel grid and the candidate are all known). The model codes s with
the range mixture and dv with the lateral heads; any (s, dv) whose voxel's canonical segment is not s is a second name
for a voxel that also has a canonical name. Its probability W is lost: if both sides renormalised over the canonical
codes only, every return would save -log2(1 - W) bits (no training, the same model).

The real encoder (scripts/lattice/real_codec.py, --free, encode only) runs with a read-only wrapper around
codec.choose_symbols that, before the unchanged decisions, measures per return (on the real path):
  W = sum over the segments s in the encoder's window (true range +- 8 voxels) of p(s) * sum over the non-canonical dv
      within +-K per axis of p(dv | s)
(K = 2 and K = 1; the window and the neighbourhood make W a lower bound), and the window's range mass.

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 python scripts/analysis/canon_mass_firstpass.py \
      --out outputs/runs/ANA-HB147/canon_0255_08_000400.json -- --run EXP-0255 --seqs 08 --frames 1 --offset 400 \
      --posq 64 16 4 --free --decode-first 0 --device cpu --kw '{"lat_edge":true,...}'
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.codec import S0, S1, _lm, ray_segments, vox_at  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

ORIG = codec.choose_symbols
ACC: dict[str, dict[str, list]] = {}


def canon_mass(model, mix, z, o_f, d_f, lat_base, s_f, ne, posq, win: float = 8.0, K: int = 2):
    of, df = o_f[ne], d_f[ne]
    w = win * posq / 1000.0
    lo = (s_f[ne] - w).clamp(min=S0)
    hi = (s_f[ne] + w).clamp(max=S1)
    a_, b_, valid = ray_segments(of, df, lo, hi, posq)
    B, C = a_.shape
    mid = 0.5 * (a_ + b_)
    r = vox_at(mid, of, df, posq)                                           # (B, C, 3) ray voxels of the segments
    lm = _lm(mix, ne, a_, b_)                                               # natural log mass of each segment
    ps = torch.where(valid, lm.exp(), torch.zeros_like(lm)).double()        # (B, C)
    pos = of[:, None, :] + mid[..., None] * df[:, None, :]
    frac = ((pos * 1000.0 + OFF_MM) / posq - r).clamp(-1, 1)
    smid = mid.clamp_min(0.5)
    base = lat_base[ne]
    lf = torch.cat([frac, base[:, None, 3:6].expand(B, C, 3), (torch.log(smid) / 4.0)[..., None],
                    base[:, None, 7:].expand(B, C, base.shape[1] - 7)], 2).reshape(B * C, -1)
    zz = z[ne][:, None, :].expand(B, C, z.shape[1]).reshape(B * C, -1)
    with torch.no_grad():
        hz = model.lat_trunk(torch.cat([zz, lf.float()], 1))
        ks = torch.arange(-K, K + 1)
        nk = len(ks)
        cls = ks + 7
        p0 = F.softmax(model.lat_heads[0](hz).double(), 1)[:, cls]                       # (BC, nk)
        oh = lambda c: F.one_hot(torch.full((hz.shape[0],), int(c)), 15).to(hz.dtype)   # noqa: E731
        p1 = torch.stack([F.softmax(model.lat_heads[1](torch.cat([hz, oh(c0)], 1)).double(), 1)[:, cls]
                          for c0 in cls.tolist()], 1)                                    # (BC, nk, nk)
        p2 = torch.stack([torch.stack([F.softmax(model.lat_heads[2](torch.cat([hz, oh(c0), oh(c1)], 1)).double(),
                                                 1)[:, cls] for c1 in cls.tolist()], 1) for c0 in cls.tolist()], 1)
    pj = p0[:, :, None, None] * p1[:, :, :, None] * p2                                  # (BC, nk, nk, nk)
    dv = torch.stack(torch.meshgrid(ks, ks, ks, indexing="ij"), -1).reshape(-1, 3)      # (nk^3, 3)
    v = r.reshape(B * C, 1, 3) + dv[None].to(r.dtype)                                    # candidate voxels
    cen = (v * posq - OFF_MM) / 1000.0                                                   # voxel centres (m)
    o_ = of[:, None, :].expand(B, C, 3).reshape(B * C, 3)
    d_ = df[:, None, :].expand(B, C, 3).reshape(B * C, 3)
    t = ((cen - o_[:, None, :]) * d_[:, None, :]).sum(-1)       # projection on the ray, as context.py's split: center
    rs = vox_at(t, o_, d_, posq)                                                         # (BC, nk^3, 3)
    canon = (rs == r.reshape(B * C, 1, 3)).all(-1)                                       # (BC, nk^3)
    pjf = pj.reshape(B * C, -1)
    non = (pjf * (~canon).double()).sum(1).reshape(B, C)
    W = (ps * non).sum(1)
    inner = (dv.abs().max(1).values <= 1)
    non1 = (pjf * ((~canon) & inner[None]).double()).sum(1).reshape(B, C)
    W1 = (ps * non1).sum(1)
    return W.numpy(), W1.numpy(), ps.sum(1).numpy(), float(canon[:, (dv == 0).all(1)].float().mean())


def wrapper(model, fs, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true, ne, posq, lat_state,
            win: float = 8.0, mdl=None):
    if len(ne):
        W, W1, cover, c0 = canon_mass(model, mix, z, o_f, d_f, lat_base, s_f, ne, posq, win)
        a = ACC.setdefault(f"{float(posq)}", {"W": [], "W1": [], "cover": [], "dv0_canon": []})
        a["W"].append(W)
        a["W1"].append(W1)
        a["cover"].append(cover)
        a["dv0_canon"].append(c0)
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
        W, W1, cov = (np.concatenate(d[k]) for k in ("W", "W1", "cover"))
        W, W1 = np.clip(W, 0, 1 - 1e-12), np.clip(W1, 0, 1 - 1e-12)
        g, g1 = -np.log2(1 - W), -np.log2(1 - W1)
        out[q] = dict(returns=int(len(W)), gain_bpp_k2=float(g.mean()), gain_bpp_k1=float(g1.mean()),
                      W_mean=float(W.mean()), W_q=[float(x) for x in np.quantile(W, [0.5, 0.9, 0.99])],
                      window_mass_mean=float(cov.mean()), dv0_canonical=float(np.mean(d["dv0_canon"])))
        print(f"posQ {q}: {len(W)} returns; W mean {W.mean():.4f} (q50 / q90 / q99 {np.quantile(W, 0.5):.4f} / "
              f"{np.quantile(W, 0.9):.4f} / {np.quantile(W, 0.99):.4f}); renormalising gain {g.mean():.4f} bit/return "
              f"(+-2 per axis), {g1.mean():.4f} (+-1); window range mass {cov.mean():.4f}", flush=True)
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
