"""HB-147 first pass (2026-12-23, no training): how much could training on the encoder's own symbol choices gain?

The encoder (HB-144, `codec.choose_symbols`, used by the final system) may send, for a return, any (ray voxel, lateral)
pair that decodes to the same voxel set: another split of its own voxel, or - when another return also covers its
voxel - another voxel of the frame's set on its ray. It sends the option the model finds cheapest. A model trained on
those choices (hard EM, HB-147) could move the probability of the valid options onto the chosen one. At a fixed
context, the most it can gain for a return is

    log2( sum over the valid options of p ) - log2( p of the chosen option )   [bits]

(the model's range mass on the option's segment x its lateral probability; the normaliser is the same for all options
of a return and cancels). This script runs the real encoder (scripts/lattice/real_codec.py, --free, encode only) with
a copy of choose_symbols that records, on the real path (each return's context holds the earlier returns' chosen
symbols), per return with options: the true split's cost, the chosen cost and the log-sum over all valid options.
Upper bound only: a retrained model also changes the contexts and the other returns' costs.

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 python scripts/analysis/hb147_mass_firstpass.py \
      --out outputs/runs/ANA-HB147/mass_0255_08_000400.json -- --run EXP-0255 --seqs 08 --frames 1 --offset 400 \
      --posq 64 32 16 --free --decode-first 0 --device cpu --kw '{"lat_edge":true,...}'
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
from pcc.lattice.codec import FreeState, S0, S1, _lm, lat_logp, ray_segments, vox_at  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402

STATS: dict[str, list] = {}
CUR = {"posq": None}


def _acc(key: str, x) -> None:
    STATS.setdefault(f"{CUR['posq']}", {}).setdefault(key, []).append(x)


def choose_symbols_stats(model, fs: FreeState, mix, z, o_f, d_f, lat_base, s_f, vt_true, vp_t, mid_true, ne, posq,
                         lat_state, win: float = 8.0, mdl=None):
    """codec.choose_symbols (2026-12-18 version), the same decisions, plus the HB-147 statistics."""
    if len(ne) == 0:
        return
    CUR["posq"] = float(posq)
    of, df = o_f[ne], d_f[ne]
    w = win * posq / 1000.0
    lo = (s_f[ne] - w).clamp(min=S0)
    hi = (s_f[ne] + w).clamp(max=S1)
    a_, b_, valid = ray_segments(of, df, lo, hi, posq)
    B, C = a_.shape
    mid = 0.5 * (a_ + b_)
    r = vox_at(mid, of, df, posq)
    lm = _lm(mix, ne, a_, b_) / np.log(2.0)
    lm = torch.where(valid, lm, torch.full_like(lm, -float("inf")))
    vt = vt_true[ne]
    rk = FreeState.pack(r.to(torch.int64).numpy())
    in_set = np.array([k in fs.count for k in rk.reshape(-1).tolist()], dtype=bool).reshape(B, C)
    pos = of[:, None, :] + mid[..., None] * df[:, None, :]
    frac = ((pos * 1000.0 + OFF_MM) / posq - r).clamp(-1, 1)
    smid = mid.clamp_min(0.5)
    base = lat_base[ne]
    lf = torch.cat([frac, base[:, None, 3:6].expand(B, C, 3), (torch.log(smid) / 4.0)[..., None],
                    base[:, None, 7:].expand(B, C, base.shape[1] - 7)], 2)
    dv_keep = (vt[:, None, :] - r).to(torch.int64)
    lm_ = model
    zne = z[ne]
    lf = lf.reshape(B * C, -1)
    if mdl is not None and next(mdl.parameters()).device.type != "cpu":
        lm_ = mdl
        dvc = next(mdl.parameters()).device
        zne, lf = zne.to(dvc), lf.to(dvc)
    zz = zne[:, None, :].expand(B, C, z.shape[1]).reshape(B * C, -1)
    hz = lm_.lat_trunk(torch.cat([zz, lf.float()], 1))
    lp_keep = lat_logp(lm_, zz, lf, dv_keep.reshape(-1, 3), lat_state, hz=hz).cpu().view(B, C)
    lp_zero = lat_logp(lm_, zz, lf, torch.zeros(B * C, 3, dtype=torch.int64), lat_state, hz=hz).cpu().view(B, C)
    small = dv_keep.abs().max(2).values <= 7
    inf = torch.full_like(lm, float("inf"))
    cost_keep = torch.where(valid & small, -(lm + lp_keep), inf)
    cost_move = torch.where(valid & torch.from_numpy(in_set), -(lm + lp_zero), inf)
    vt_key = FreeState.pack(vt.to(torch.int64).numpy())
    ar = np.arange(B)
    ne_np = ne.numpy()
    rn, vn = r.numpy(), valid.numpy()
    ckn, cmn = cost_keep.numpy(), cost_move.numpy()
    is_t = (rn == vp_t[ne].numpy()[:, None, :]).all(2) & vn
    has_t = is_t.any(1)
    c_true = ckn[ar, is_t.argmax(1)]
    jk = ckn.argmin(1)
    bk = ckn[ar, jk]
    jm = cmn.argmin(1)
    bm = cmn[ar, jm]
    _acc("no_true_split", int((~has_t).sum()))
    # every return with its true split enumerated, in index order (the original loop visits the improvable subset in
    # the same order, and the others do not change the counts, so the decisions are the same)
    for j in np.nonzero(has_t)[0].tolist():
        movable = fs.count.get(int(vt_key[j]), 0) >= 2
        ok = np.isfinite(ckn[j])
        terms = [-ckn[j][ok]]
        if movable:
            om = np.isfinite(cmn[j]) & (rk[j] != vt_key[j])
            terms.append(-cmn[j][om])
        t = np.concatenate(terms)
        t = t[np.isfinite(t)]
        lse = -(np.log2(np.sum(np.exp2(t - t.max()))) + t.max()) if len(t) else float("inf")  # -log2 sum p (valid)
        best, kind, c = float(bk[j]), "keep", int(jk[j])
        if movable and float(bm[j]) < best:
            best, kind, c = float(bm[j]), "move", int(jm[j])
        ct = float(c_true[j])
        change = np.isfinite(best) and best < ct - 1e-9
        chosen = best if change else ct
        if change and kind == "move" and int(rk[j, c]) == int(vt_key[j]):
            kind = "keep"
        if np.isfinite(ct) and np.isfinite(lse):
            _acc("rows", (ct, chosen, float(lse), int(movable), (kind if change else "none")))
        else:                                   # the true split escapes the +-7 classes (or no finite option)
            _acc("skipped", 1)
        if not change:
            continue
        g = int(ne_np[j])
        rv = r[j, c]
        if kind == "move":
            fs.count[int(vt_key[j])] -= 1
            fs.count[int(rk[j, c])] += 1
            vt_true[g] = rv
            fs.moved += 1
        else:
            fs.resplit += 1
        vp_t[g] = rv
        mid_true[g] = mid[j, c]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    codec.choose_symbols = choose_symbols_stats
    import real_codec
    pts = {}
    orig_enc = codec.encode

    def enc(model, kw, b, q, *args, **kwargs):          # the number of returns per rate (bits per point below)
        pts[f"{float(q)}"] = pts.get(f"{float(q)}", 0) + int(len(b["p"]))
        return orig_enc(model, kw, b, q, *args, **kwargs)

    codec.encode = enc
    real_codec.codec.encode = enc
    sys.argv = ["real_codec.py"] + rest
    real_codec.main()
    out = {}
    for q, d in STATS.items():
        rows = np.array([r[:4] for r in d.get("rows", [])], dtype=np.float64)
        kinds = np.array([r[4] for r in d.get("rows", [])])
        n = pts.get(q, 0)
        if not len(rows) or not n:
            continue
        ct, ch, ls, mv = rows.T
        row = dict(points=n, options_rows=int(len(rows)), no_true_split=int(sum(d.get("no_true_split", []))),
                   skipped=int(sum(d.get("skipped", []))),
                   free_gain_bpp=float((ct - ch).sum() / n), hb147_bound_bpp=float((ch - ls).sum() / n),
                   chosen_bpp_part=float(ch.sum() / n))
        for k in ("none", "keep", "move"):
            m = kinds == k
            row[f"{k}_share"] = float(m.mean())
            row[f"{k}_bound_bpp"] = float((ch[m] - ls[m]).sum() / n)
        m = mv > 0
        row["movable_share"] = float(m.mean())
        row["movable_bound_bpp"] = float((ch[m] - ls[m]).sum() / n)
        g = ch - ls
        row["gap_quantiles_bits"] = [float(x) for x in np.quantile(g, [0.5, 0.9, 0.99])]
        out[q] = row
        print(f"posQ {q}: {n} returns, {len(rows)} with options; free choice gain {row['free_gain_bpp']:.4f} bpp; "
              f"HB-147 bound {row['hb147_bound_bpp']:.4f} bpp (movable returns {row['movable_share']:.1%}: "
              f"{row['movable_bound_bpp']:.4f}; moved {row['move_share']:.1%}, resplit {row['keep_share']:.1%})",
              flush=True)
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
