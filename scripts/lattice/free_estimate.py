"""HB-144 on the estimate path (EXP-0189, 2026-12-10): the lattice encoder's symbol choices (codec.choose_symbols)
approximated with the true contexts (teacher forcing), so that every test frame can be counted - the real encoder
takes ~10 minutes per frame and rate on a CPU core.

Per return, with the model's outputs under the true context: the cost of the true split (range mass + lateral, as the
encoder's choice computes it), the cheapest other split of the same voxel, and - for the move - the cheapest voxel of the
frame's set on the ray with lateral 0. Then one pass in coding order (laser by laser) with the voxel counts (a return
moves only while another return still covers its voxel). Not modelled: the changed contexts of later returns (they see
the chosen voxels) and the adaptive escape (fixed 1/4096). The real bitstreams of EXP-0189 calibrate the approximation.

  python scripts/lattice/free_estimate.py --run EXP-0169 --seqs 11 --stride 1000 --offset 250 --posq 64 32 --device cpu
  python scripts/lattice/free_estimate.py --run EXP-0182 --out outputs/runs/EXP-0189/free_est_0182.json   # 413 frames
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
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import OFF_MM  # noqa: E402
from train_lattice import load_config, load_fb_base, make_model, with_feedback  # noqa: E402


@torch.no_grad()
def frame_free(model, kw, b, q, fb, chunk: int, win: float = 8.0) -> dict:
    ctx = build_context(b, q, **kw, return_internal=True)
    ctx = with_feedback(ctx, fb, b, q, kw)
    bits = model(ctx).double()
    rb, lb = (x.double() for x in model.last_parts)
    N = bits.shape[0]
    dev = bits.device
    (lw, mu, sc), z = codec.mixture(model, ctx, torch.arange(N, device=dev))
    it = ctx["int"]
    o_f, d_f = it["o_f"].double(), it["d_f"].double()
    p = b["p"].double()
    if kw.get("split", "point") == "center":      # the model's own split (HB-145): the voxel centre's projection
        p = (torch.round((p * 1000.0 + OFF_MM) / q) * q - OFF_MM) / 1000.0
    s_f = ((p - o_f) * d_f).sum(1)
    vt = torch.round((p * 1000.0 + OFF_MM) / q)
    vp_t = codec.vox_at(s_f[:, None], o_f, d_f, q)[:, 0]
    lat_f = ctx["lat_f"].double()
    c_true = torch.full((N,), float("nan"), dtype=torch.float64)
    c_keep = torch.full((N,), float("inf"), dtype=torch.float64)
    c_move = torch.full((N,), float("inf"), dtype=torch.float64)
    k_move = torch.zeros(N, 3, dtype=torch.int64)
    w = win * q / 1000.0
    cand_cost, cand_key = [], []
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        of, df = o_f[s:e], d_f[s:e]
        lo = (s_f[s:e] - w).clamp(min=codec.S0)
        hi = (s_f[s:e] + w).clamp(max=codec.S1)
        a_, b_, valid = codec.ray_segments(of, df, lo, hi, q)
        B, C = a_.shape
        mid = 0.5 * (a_ + b_)
        r = codec.vox_at(mid, of, df, q)
        lm = codec.log_mass(lw[s:e], mu[s:e], sc[s:e], a_, b_) / math.log(2.0)
        lm = torch.where(valid, lm, torch.full_like(lm, -float("inf")))
        pos = of[:, None, :] + mid[..., None] * df[:, None, :]
        frac = ((pos * 1000.0 + OFF_MM) / q - r).clamp(-1, 1)
        smid = mid.clamp_min(0.5)
        base = lat_f[s:e]
        lf = torch.cat([frac, base[:, None, 3:6].expand(B, C, 3), (torch.log(smid) / 4.0)[..., None],
                        base[:, None, 7:].expand(B, C, base.shape[1] - 7)], 2).reshape(B * C, -1)
        zz = z[s:e][:, None, :].expand(B, C, z.shape[1]).reshape(B * C, -1)
        dv_keep = (vt[s:e][:, None, :] - r).to(torch.int64)
        lp_keep = _lat_logp_dev(model, zz, lf, dv_keep.reshape(-1, 3)).view(B, C)
        lp_zero = _lat_logp_dev(model, zz, lf, torch.zeros(B * C, 3, dtype=torch.int64, device=dev)).view(B, C)
        small = dv_keep.abs().max(2).values <= 7
        inf = torch.full_like(lm, float("inf"))
        ck = torch.where(valid & small, -(lm + lp_keep), inf)
        is_true = (r == vp_t[s:e][:, None, :]).all(2) & valid
        has_true = is_true.any(1)
        ct = torch.where(is_true, ck, inf).min(1).values
        c_true[s:e] = torch.where(has_true, ct, torch.full_like(ct, float("nan"))).cpu()
        c_keep[s:e] = ck.min(1).values.cpu()
        # the move: any ray voxel of the frame's set (membership checked below on the CPU, per candidate)
        cm = -(lm + lp_zero)
        rk = codec.FreeState.pack(r.to(torch.int64).cpu().numpy())
        c_all = torch.where(valid, cm, inf).cpu()
        cand_cost.append(c_all.numpy())
        cand_key.append(rk)
    vt_np = vt.to(torch.int64).cpu().numpy()
    keys_true = codec.FreeState.pack(vt_np)
    uk, cnt = np.unique(keys_true, return_counts=True)
    count = dict(zip(uk.tolist(), cnt.tolist()))
    in_set_all = []
    for cc, kk in zip(cand_cost, cand_key):
        m = np.isin(kk, uk)
        c = np.where(m, cc, np.inf)
        in_set_all.append(c)
    # best move per return (cost and key)
    best_move_c = np.concatenate([c.min(1) for c in in_set_all])
    best_move_k = np.concatenate([kk[np.arange(len(kk)), c.argmin(1)] for kk, c in zip(cand_key, in_set_all)])
    ct = c_true.numpy()
    ckp = c_keep.numpy()
    saved = 0.0
    moved = resplit = 0
    for i in range(N):                                    # coding order (laser by laser), the counts as the encoder's
        if not np.isfinite(ct[i]):                        # true split not enumerated or an escape: as coded
            continue
        best, kind = ckp[i], 0
        ki = int(keys_true[i])
        if count[ki] >= 2 and best_move_c[i] < best:
            best, kind = best_move_c[i], 1
        if not (np.isfinite(best) and best < ct[i] - 1e-9):
            continue
        saved += ct[i] - best
        if kind == 1 and int(best_move_k[i]) != ki:
            count[ki] -= 1
            count[int(best_move_k[i])] += 1
            moved += 1
        else:
            resplit += 1
    # HB-146 (bits-back) on top: for a return whose voxel an earlier return (laser-major order) already produced, the
    # decoder knows the allowed set (already decoded voxels on the ray, lateral 0, and the true split); bits-back would
    # pay -log2 of the allowed set's probability sum instead of the best member's: extra = log2(sum / max)
    decoded = set()
    bb_extra, n_dup = 0.0, 0
    flag_dup, flag_new, n_new_flagged = 0.0, 0.0, 0                     # HB-150: the "already decoded" flag
    cc_all = np.concatenate(cand_cost)
    ck_all = np.concatenate(cand_key)
    for i in range(N):
        ki = int(keys_true[i])
        m = np.fromiter((k in decoded for k in ck_all[i].tolist()), dtype=bool, count=ck_all.shape[1])
        ca = cc_all[i][m & np.isfinite(cc_all[i])]                     # A: decoded voxels on the ray, lateral 0
        pa = float(np.exp2(-ca).sum()) if len(ca) else 0.0              # P(A) (the costs are -log2 of the mass)
        pa = min(pa, 1 - 1e-4)
        if ki in decoded and np.isfinite(ct[i]):
            c = np.r_[ca, ct[i]]
            cmin = c.min()
            bb_extra += np.log2(np.exp2(-(c - cmin)).sum())
            n_dup += 1
            if len(ca):                                                  # absorbed: -log2 P(A) instead of the true pair
                flag_dup += ct[i] - (-np.log2(max(pa, 1e-12)))
        elif len(ca) and np.isfinite(ct[i]):
            flag_new += -np.log2(1 - pa)                                 # the flag's price for a new return
            n_new_flagged += 1
        decoded.add(ki)
    return dict(n=int(N), est_bits=float(bits.sum()), est_range=float(rb.sum()), est_lateral=float(lb.sum()),
                bb_extra_bits=float(bb_extra), n_dup=n_dup, flag_dup_saving=float(flag_dup),
                flag_new_cost=float(flag_new), n_new_flagged=n_new_flagged,
                saved_bits=float(saved), moved=moved, resplit=resplit)


def _lat_logp_dev(model, z, lat_f, dv):
    """codec.lat_logp on the model's device (fixed escape probability 1/4096)."""
    import torch.nn.functional as F
    hz = model.lat_trunk(torch.cat([z, lat_f.float()], 1))
    out = torch.zeros(len(dv), dtype=torch.float64, device=z.device)
    prev = []
    pe = 1.0 / 4096
    for a_ in range(3):
        inp = torch.cat([hz] + [F.one_hot(c, 15).to(hz.dtype) for c in prev], 1)
        lp = F.log_softmax(model.lat_heads[a_](inp).double(), 1)
        v = dv[:, a_]
        cls = v.clamp(-7, 7) + 7
        inr = v.abs() <= 7
        out = out + torch.where(inr, lp.gather(1, cls[:, None])[:, 0] + math.log1p(-pe),
                                torch.full_like(lp[:, 0], math.log(pe) - 5.0 * math.log(2.0)))
        prev.append(cls)
    return out / math.log(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0169")
    ap.add_argument("--seqs", nargs="+", default=None, help="default: the test sequences 11-21")
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--posq", type=float, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(args.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), args.device) if cfg["model"].get("fb_base") else None
    root = ROOT / "data/semantickitti"
    if args.seqs:
        files = []
        for sq in args.seqs:
            files += [str(f) for f in sorted((root / "sequences" / sq / "velodyne").glob("*.bin"))
                      [args.offset:: args.stride]]
    else:
        files = lidar.semantickitti_files(root, resolve_seqs("test"), args.stride)
    ds = LatticeFrames(files, temporal=kw.get("temporal", 0) > 0)
    rows = []
    t0 = time.time()
    for i in range(len(ds)):
        b = collate([ds[i]])
        b = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in b.items()}
        for q in args.posq:
            r = frame_free(model, kw, b, q, fb, args.chunk)
            r.update(file=files[i], posq=q)
            rows.append(r)
        if (i + 1) % 10 == 0 or i == len(ds) - 1:
            msg = []
            for q in args.posq:
                R = [x for x in rows if x["posq"] == q]
                est = sum(x["est_bits"] for x in R)
                sv = sum(x["saved_bits"] for x in R)
                msg.append(f"posQ {q:g}: -{sv / est * 100:.2f}% of range+lateral")
            print(f"[{i + 1}/{len(ds)}] {time.time() - t0:.0f} s; " + "; ".join(msg), flush=True)
            if args.out:
                (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
                (ROOT / args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
