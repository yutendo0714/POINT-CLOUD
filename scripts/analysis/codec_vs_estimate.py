"""2026-12-18 (ANA-0024 section 4.8): where do the tiled models' real bytes exceed the model's estimate? The codec's own
ideal costs (before the arithmetic coder, which adds ~0.001%) exceed the full-frame estimate by +0.3..0.7% for the
tiled models (0217 / 0228 / 0229: lateral +1.4..4.3%, range +0.04..0.43%) but +0.1% for the untiled 0238 (lateral
+0.7..0.9%). A context mismatch between the codec's local arrays and the full-frame computation?

Per point, the same cost formulas on both sides:
  range    -log2 of the mixture's mass over the true ray voxel's segment, normalised over [S0, S1)
  lateral  lat_logp of the true correction (fixed escape probability on both sides)
from the full-frame context (build_context on the frame, as training / the estimate) and from the codec's (the encoder
run normally; code_range / code_lateral wrapped to record each target's mixture, latent and lateral features). Reports
the differences by point type (first return of its chain in a sector, first laser of a band, the rest) and which
lateral features differ.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python scripts/analysis/codec_vs_estimate.py --run EXP-0228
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
import pcc.lattice.codec as C  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from train_lattice import load_config, make_model, with_feedback  # noqa: E402

LN2 = math.log(2.0)


def range_cost(mix, a, b):
    lw, mu, sc = mix
    a, b = a.double()[:, None], b.double()[:, None]                          # (B, 1) intervals
    lm = C.log_mass(lw, mu, sc, a, b)[:, 0]
    lt = C.log_mass(lw, mu, sc, torch.full_like(a, C.S0), torch.full_like(a, C.S1))[:, 0]
    return (-(lm - lt) / LN2).double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0228")
    ap.add_argument("--frame", default="08/000400")
    ap.add_argument("--posq", type=float, default=16.0)
    ap.add_argument("--max-laser", type=int, default=24)
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-points", default=None, help="npz of the per-point costs (rows, types, codec / estimate)")
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    assert not cfg["model"].get("fb_base") or str(cfg["model"]["fb_base"]) == "geo", "geo surprise or none"
    seq, fr = a.frame.split("/")
    f = str(ROOT / "data/semantickitti/sequences" / seq / "velodyne" / f"{fr}.bin")
    b = collate([LatticeFrames([f], temporal=bool(kw.get("temporal")))[0]])
    keep = b["laser"] < a.max_laser
    b = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == keep.shape else v) for k, v in b.items()}
    q = a.posq
    N = len(b["laser"])
    laser = b["laser"].numpy()
    # ---- full-frame side
    with torch.no_grad():
        ctx = with_feedback(build_context(b, q, **kw, return_internal=True), None, b, q, kw)
        mix_f, z_f = C.mixture(model, ctx, torch.arange(N))
        rng_f = range_cost(mix_f, torch.exp(ctx["lo"].double()), torch.exp(ctx["hi"].double()))
        dv_f = (ctx["lat_cls"] - 7).to(torch.int64)
        lat_f_full = ctx["lat_f"]
        lat_full = C.lat_logp(model, z_f, lat_f_full, dv_f, None)
        lat_full = -lat_full
    # ---- codec side: wrap the coding calls
    rec = {"ids": None, "range": {}, "lat": {}, "latf": {}, "z": {}}
    cur = {}
    orig_lb, orig_cr, orig_cl = C.local_batch, C.code_range, C.code_lateral

    def lb(st, targets, *args, **kws):
        tk = np.array([k for k, _ in targets], dtype=np.int64)
        ti = np.array([i for _, i in targets], dtype=np.int64)
        cur["ids"] = st.off[tk] + ti
        return orig_lb(st, targets, *args, **kws)

    orig_bc = C.build_context
    rec["thp"] = {}

    def bc(bb, posq, **kws):
        out_ = orig_bc(bb, posq, **kws)
        if kws.get("return_internal") and kws.get("query") is not None and "ids" in cur \
                and len(kws["query"]) == len(cur["ids"]):
            of_, df_ = out_["int"]["o_f"].double().cpu().numpy(), out_["int"]["d_f"].double().cpu().numpy()
            for j, (g, v) in enumerate(zip(cur["ids"].tolist(), out_["int"]["th_pred"].double().cpu().numpy().tolist())):
                rec["thp"][g] = v
                rec.setdefault("ray", {})[g] = (of_[j], df_[j])
        return out_

    def cr(cd, mix, o_f, d_f, posq, mid_true):
        if mid_true is not None and len(mid_true) == len(cur["ids"]):
            vp = C.vox_at(mid_true[:, None], o_f, d_f, posq)[:, 0]
            tin, tout = C.seg_of(vp[:, None], o_f, d_f, posq)
            mx = tuple(x.cpu() for x in mix)
            c = range_cost(mx, tin[:, 0], tout[:, 0]).numpy()
            for g, v in zip(cur["ids"].tolist(), c.tolist()):
                rec["range"][g] = v
        return orig_cr(cd, mix, o_f, d_f, posq, mid_true)

    def cl(cd, model_, z, lat_f, dvox_true, st_lat=None):
        if dvox_true is not None and len(dvox_true) == len(cur["ids"]):
            with torch.no_grad():
                c = (-C.lat_logp(model_, z, lat_f, dvox_true, None)).numpy()
            for j, g in enumerate(cur["ids"].tolist()):
                rec["lat"][g] = float(c[j])
                rec["latf"][g] = lat_f[j].double().numpy()
                rec.setdefault("dv", {})[g] = dvox_true[j].numpy()
        return orig_cl(cd, model_, z, lat_f, dvox_true, st_lat)

    C.local_batch, C.code_range, C.code_lateral, C.build_context = lb, cr, cl, bc
    try:
        stream, se = C.encode(model, kw, b, q, None, lead=a.lead)
    finally:
        C.local_batch, C.code_range, C.code_lateral, C.build_context = orig_lb, orig_cr, orig_cl, orig_bc
    # flat ids -> frame rows (FrameState: laser-major, the frame's order within a laser)
    idx = np.concatenate([np.where(laser == k)[0] for k in range(int(laser.max()) + 1)])
    have = np.array([g in rec["range"] and g in rec["lat"] for g in range(N)])
    rows = idx[np.arange(N)[have]]
    gs = np.arange(N)[have]
    rc = np.array([rec["range"][g] for g in gs])
    lc = np.array([rec["lat"][g] for g in gs])
    re_ = rng_f.numpy()[rows]
    le_ = lat_full.numpy()[rows]
    # point types: first return of its chain in its sector (sector start), first laser of a band, the rest
    S = int(kw.get("sectors", 0) or 0)
    u = b["u"].numpy()
    th0 = b["th0"].numpy()
    nom = th0 + C.UNIT * u if "unit" not in b else th0 + b["unit"].numpy() * u
    sec = np.floor(S * np.mod(nom - math.pi, 2 * math.pi) / (2 * math.pi)).astype(int) if S > 1 else np.zeros(N, int)
    prev_same = np.r_[False, laser[1:] == laser[:-1]]
    head = ~prev_same | np.r_[True, sec[1:] != sec[:-1]]
    bands = kw.get("bands") or ()
    bhead = np.isin(laser, np.array(sorted(bands)) if bands else np.array([], int)) | (laser == 0)
    typ = np.where(head, 0, np.where(bhead, 1, 2))[rows]
    names = ["chain head (sector start / first)", "band head (first laser of a band)", "rest"]
    out = {"run": a.run, "frame": a.frame, "posq": q, "points": int(have.sum()), "of": N,
           "codec_bits": float(rc.sum() + lc.sum()), "estimate_bits": float(re_.sum() + le_.sum()),
           "est_bits_codec_stats": {k: float(v) for k, v in se["est_bits"].items()}}
    print(f"{a.run} {a.frame} posQ {q:g}, lasers < {a.max_laser}: {have.sum()} of {N} points recorded")
    print(f"  total: codec {rc.sum() + lc.sum():.0f} bits vs estimate {re_.sum() + le_.sum():.0f} "
          f"({((rc.sum() + lc.sum()) / (re_.sum() + le_.sum()) - 1) * 100:+.3f}%); range {(rc.sum() / re_.sum() - 1) * 100:+.3f}%, "
          f"lateral {(lc.sum() / le_.sum() - 1) * 100:+.3f}%  (codec's own stats: range {se['est_bits'].get('range', 0):.0f}, "
          f"lateral {se['est_bits'].get('lateral', 0):.0f})")
    out["types"] = {}
    for t, nm in enumerate(names):
        m = typ == t
        if not m.any():
            continue
        e = {"points": int(m.sum()), "range_codec": float(rc[m].sum()), "range_est": float(re_[m].sum()),
             "lat_codec": float(lc[m].sum()), "lat_est": float(le_[m].sum()),
             "share_of_excess": float(((rc[m] - re_[m]).sum() + (lc[m] - le_[m]).sum())
                                      / max(1e-9, (rc - re_).sum() + (lc - le_).sum()))}
        out["types"][nm] = e
        print(f"  {nm:36s} {m.sum():6d} pts: range {rc[m].sum() - re_[m].sum():+9.1f} bits, lateral "
              f"{lc[m].sum() - le_[m].sum():+9.1f} bits (share of the excess {e['share_of_excess'] * 100:5.1f}%)")
    thc_all = np.array([rec["thp"].get(int(g), np.nan) for g in gs])
    thf_all = ctx["int"]["th_pred"].double().numpy()[rows]
    dth = np.abs(thc_all - thf_all) * 1e3
    for t, nm in enumerate(names):
        m = typ == t
        if m.any():
            print(f"  th_pred |codec - full| (mrad) {nm:36s}: median {np.nanmedian(dth[m]):.4f}, 90% {np.nanpercentile(dth[m], 90):.4f}, "
                  f"max {np.nanmax(dth[m]):.3f}, > 1 mrad {np.nanmean(dth[m] > 1) * 100:.1f}%")
    # which lateral features differ (codec vs full frame), on the points whose lateral cost differs most
    LF = np.stack([rec["latf"][g] for g in gs])
    LFf = lat_f_full.double().numpy()[rows]
    names_f = ["frac x", "frac y", "frac z", "|d| x", "|d| y", "|d| z", "log smid", "dprev x", "dprev y", "dprev z",
               "prev flag", "spread"]
    diff = np.abs(LF - LFf) > 1e-6
    print("  lateral features differing (share of points), all / chain heads / band heads / rest:")
    for j, nm in enumerate(names_f):
        print(f"    {nm:10s} " + " / ".join(f"{diff[typ == t, j].mean() * 100:5.1f}%" if (typ == t).any() else "  -  "
                                              for t in range(3)) + f"  (all {diff[:, j].mean() * 100:5.1f}%)")
    out["lat_feature_diff"] = {nm: [float(diff[typ == t, j].mean()) if (typ == t).any() else None for t in range(3)]
                               for j, nm in enumerate(names_f)}
    # the codec's absolute costs per point type, and its lateral escapes (any axis |correction| > 7)
    DV = np.stack([rec["dv"][int(g)] for g in gs])
    esc = (np.abs(DV) > 7).any(1)
    out["codec_types"] = {}
    for t, nm in enumerate(names):
        m = typ == t
        if not m.any():
            continue
        e = {"points": int(m.sum()), "lat_bits_per_pt": float(lc[m].mean()), "range_bits_per_pt": float(rc[m].mean()),
             "escape_share": float(esc[m].mean()), "lat_bits_escaped": float(lc[m & esc].sum()),
             "lat_bits_total": float(lc[m].sum())}
        out["codec_types"][nm] = e
        print(f"  codec {nm:36s}: lateral {e['lat_bits_per_pt']:6.2f} bit/pt, range {e['range_bits_per_pt']:6.2f} bit/pt, "
              f"escapes {e['escape_share'] * 100:5.1f}% of the points ({e['lat_bits_escaped']:.0f} of {e['lat_bits_total']:.0f} lateral bits)")
    print(f"  frame bits (codec, these costs): {rc.sum() + lc.sum():.0f}; chain heads' lateral {lc[typ == 0].sum():.0f} "
          f"({lc[typ == 0].sum() / (rc.sum() + lc.sum()) * 100:.2f}% of the frame), at the rest's mean lateral cost "
          f"{lc[typ == 0].size * lc[typ == 2].mean():.0f}")
    # the chain heads with the largest lateral excess: their features on both sides
    exc = lc - le_
    worst = np.argsort(-np.where(typ == 0, exc, -np.inf))[:4]
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    for w in worst:
        r_ = rows[w]
        print(f"  head row {r_} laser {laser[r_]} u {u[r_]:.0f} sector {sec[r_]}: lateral codec {lc[w]:.2f} est {le_[w]:.2f} "
              f"| range codec {rc[w]:.2f} est {re_[w]:.2f}")
        thc = rec["thp"].get(int(gs[w]), float("nan"))
        print(f"    th_pred codec {thc:.6f} full {float(ctx['int']['th_pred'][r_]):.6f} "
              f"(diff {(thc - float(ctx['int']['th_pred'][r_])) * 1e3:+.3f} mrad), nominal {nom[r_]:.6f}")
        oc, dc = rec["ray"][int(gs[w])]
        print(f"    ray codec o {oc} d {dc}")
        print(f"    ray full  o {ctx['int']['o_f'][r_].double().numpy()} d {ctx['int']['d_f'][r_].double().numpy()}")
        print(f"    dv codec {rec['dv'][int(gs[w])]} full {dv_f[r_].numpy()}  true point {b['p'][r_].numpy()}")
        print("    codec lat_f", LF[w])
        print("    full  lat_f", LFf[w])
    if a.save_points:
        Path(a.save_points).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save_points, rows=rows, typ=typ, rc=rc, re=re_, lc=lc, le=le_, laser=laser[rows],
                            u=u[rows], sec=sec[rows], thc=thc_all, thf=thf_all)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
