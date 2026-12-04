"""Oracle degree for the window GFA (ANA-0006; proposal 2026-12-03, 3.1): how much could per-node "how many"
save at the same key budget?

For each validation frame, every window-GFA module of a trained model is run with the same k for all queries
(k_eval; "all" = the keys of the window), and the per-node code length l_i(k) (stage 1 + stage 2 bits of the
node's occupancy code) is recorded at every level >= 11. Then:
  fixed k        : sum_i l_i(k)
  oracle(budget) : per node k_i minimising sum_i l_i(k_i) s.t. mean k_i <= budget (Lagrangian relaxation of the
                   multiple-choice knapsack: k_i = argmin_k l_i(k) + lam * k, lam found by bisection)
  oracle(any)    : per node the best k (no budget)
  skip oracle    : per node min(l_i(0), l_i(all))
  per-level k    : one k per level, chosen on the first half of the frames, applied to the second half
and the oracle allocation of one budget is re-evaluated with a full forward (k_override), because changing one
node's k also changes its neighbours' inputs.

Caveats: the oracle sees the true symbols (an upper bound, optimistic); a model trained with all keys evaluated at
other k is out of distribution (use a random-k model, EXP-0120, for the formal analysis).

  python scripts/analysis/oracle_degree.py --run EXP-0116 --frames 50 --out outputs/runs/ANA-0006
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train import load_config  # noqa: E402
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.engine.train import dataset_files  # noqa: E402
from pcc.models.context import GFAWindow  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402

ALL = 128
SENSOR_OFFSET_MM = 131072
FEATS = ("r_m", "elev", "pbits", "nsib", "dens")
LAYER_TYPES = ("s0.mods.0", "s0.mods.1", "s1.mods.0", "s1.mods.1")   # s0 / s1 x Morton / scan


def run_forward(model, bxyz, posq, details=False):
    with torch.no_grad():
        out = model(bxyz, posq=posq, return_details=True)
    per_level = {d["bitdepth"]: (d["bits_s0"] + d["bits_s1"]).float().cpu().numpy() for d in out["levels"]}
    if details:
        return float(out["bits"]), int(out["n_points"]), per_level, out
    return float(out["bits"]), int(out["n_points"]), per_level


def node_features(d: dict, total_bitdepth: int, posq: float) -> np.ndarray:
    """Decoder-known features of the nodes of one level (Morton order), (N, len(FEATS)):
    range (m) and elevation of the voxel centre from the sensor, bits of the parent's occupancy code, number of
    nodes sharing the parent (1..8), and occupied neighbours in the 3^3 box at this level (0..26). All are known
    before the node's occupancy is decoded."""
    c = d["coords"].long()
    scale = 1 << (total_bitdepth - d["bitdepth"])
    o = SENSOR_OFFSET_MM / posq / scale
    rel = (c.float() + 0.5 - o) * (posq * scale / 1000.0)
    r = rel.norm(dim=1)
    elev = torch.atan2(rel[:, 2], rel[:, :2].norm(dim=1))
    pb = d["parent_bits"] if d["parent_bits"] is not None else torch.zeros_like(r)
    _, inv, cnt = torch.unique(c >> 1, dim=0, return_inverse=True, return_counts=True)
    nsib = cnt[inv].float()
    key = ((c[:, 0] + 1) << 42) | ((c[:, 1] + 1) << 21) | (c[:, 2] + 1)
    sk, _ = torch.sort(key)
    dens = torch.zeros_like(r)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                q = key + (dx << 42) + (dy << 21) + dz
                i = torch.searchsorted(sk, q).clamp_max(sk.numel() - 1)
                dens += (sk[i] == q).float()
    return torch.stack([r, elev, pb.float(), nsib, dens], dim=1).cpu().numpy()


def lagrangian(L: np.ndarray, ks: np.ndarray, budget: float) -> tuple[np.ndarray, float]:
    """L (n, K) code lengths, ks (K,) costs -> per-node choice (n,) with mean cost <= budget (largest such)."""
    def pick(lam):
        return np.argmin(L + lam * ks[None, :], axis=1)
    lo, hi = 0.0, 1.0
    while ks[pick(hi)].mean() > budget and hi < 1e6:
        hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ks[pick(mid)].mean() > budget:
            lo = mid
        else:
            hi = mid
    c = pick(hi)
    return c, float(L[np.arange(len(c)), c].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0116")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--posq", type=float, default=4)
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 4, 8, 16, 32, 64, ALL])
    ap.add_argument("--budgets", type=float, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--reeval-budget", type=float, default=16)
    ap.add_argument("--out", default="outputs/runs/ANA-0006")
    ap.add_argument("--shape", action=argparse.BooleanOptionalAction, default=True,
                    help="also measure per-layer-type k (which of s0 / s1 x Morton / scan matter)")
    ap.add_argument("--shape-frames", type=int, default=20)
    args = ap.parse_args()
    cfg_path = next((ROOT / "configs/experiments").glob(f"{args.run}_*.yaml"))
    cfg = load_config(str(cfg_path))
    model = build_model(cfg["model"]).cuda()
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "model_final.pt", map_location="cuda"))
    model.eval()
    mods = [m for m in model.modules() if isinstance(m, GFAWindow)]
    assert mods, "no window-GFA module in this model"
    _, val = dataset_files(cfg["data"], ROOT / cfg["data"]["root"])
    files = val[: args.frames]
    ks = np.array([min(k, ALL) for k in args.ks], dtype=np.float64)
    budgets = [float(b) for b in args.budgets]

    def set_k(k):
        for m in mods:
            m.k_eval, m.k_override = (None if k >= ALL else int(k)), None

    # ---- per-node code lengths for every k
    totals = {k: 0.0 for k in args.ks}
    n_points = 0
    lv = {}                      # (frame, bitdepth) -> (n, K) code lengths
    fv = {}                      # (frame, bitdepth) -> (n, len(FEATS)) decoder-known node features
    frame_bits = {}              # frame -> total bits with all keys
    for fi, f in enumerate(files):
        bxyz = frame_bxyz(f, args.posq, prequantized=False, device="cuda")
        cols = {}
        for k in args.ks:
            set_k(k)
            if k >= ALL:
                bits, n, per_level, out = run_forward(model, bxyz, args.posq, details=True)
                for d in out["levels"]:
                    if d["bitdepth"] >= 11:
                        fv[(fi, d["bitdepth"])] = node_features(d, out["total_bitdepth"], args.posq)
                frame_bits[fi] = bits
                del out
            else:
                bits, n, per_level = run_forward(model, bxyz, args.posq)
            totals[k] += bits
            for b, v in per_level.items():
                if b >= 11:
                    cols.setdefault(b, []).append(v)
        n_points += n
        for b, vs in cols.items():
            lv[(fi, b)] = np.stack(vs, axis=1)
        print(f"frame {fi}: {n} points", flush=True)
    set_k(ALL)
    base = totals[ALL]
    gfa_levels = sorted({b for (_, b) in lv})
    Lall = np.concatenate([lv[key] for key in sorted(lv)], axis=0)        # all GFA-level nodes
    const = base - Lall[:, -1].sum()                                       # bits of the levels without GFA
    res = dict(run=args.run, frames=len(files), points=n_points, ks=args.ks,
               fixed={str(k): (totals[k] - base) / base for k in args.ks})
    # ---- oracles (relative to "all keys", on the total bits of the frames)
    best = Lall.min(axis=1)
    res["oracle_any"] = (const + best.sum() - base) / base
    res["oracle_any_mean_k"] = float(ks[Lall.argmin(axis=1)].mean())
    skip = np.minimum(Lall[:, 0], Lall[:, -1])
    res["skip_oracle"] = (const + skip.sum() - base) / base
    res["skip_frac"] = float((Lall[:, 0] < Lall[:, -1]).mean())
    # noise baseline: the best of two nearly identical predictors (k = 64 and all) - a gain that comes only from
    # picking, with the true symbol, whichever prediction happened to be better
    j64 = args.ks.index(64) if 64 in args.ks else None
    if j64 is not None:
        res["best_of_64_all"] = (const + np.minimum(Lall[:, j64], Lall[:, -1]).sum() - base) / base
    res["budget"] = {}
    for bud in budgets:
        c, tot = lagrangian(Lall, ks, bud)
        fixed_same = totals[int(bud)] if int(bud) in totals else None
        res["budget"][str(bud)] = dict(oracle=(const + tot - base) / base, mean_k=float(ks[c].mean()),
                                       fixed=None if fixed_same is None else (fixed_same - base) / base)
    # ---- per level: fixed k curves and oracle at budget 16
    res["per_level"] = {}
    for b in gfa_levels:
        Lb = np.concatenate([lv[(fi, bb)] for (fi, bb) in sorted(lv) if bb == b], axis=0)
        cb, totb = lagrangian(Lb, ks, args.reeval_budget)
        res["per_level"][str(b)] = dict(nodes=int(Lb.shape[0]), bits_all=float(Lb[:, -1].sum()),
                                        fixed={str(k): float((Lb[:, j].sum() - Lb[:, -1].sum()) / Lb[:, -1].sum())
                                               for j, k in enumerate(args.ks)},
                                        oracle_budget=float((totb - Lb[:, -1].sum()) / Lb[:, -1].sum()),
                                        oracle_any=float((Lb.min(1).sum() - Lb[:, -1].sum()) / Lb[:, -1].sum()))
    # ---- per-level k chosen on the first half, applied to the second half (a non-oracle, decodable policy)
    half = len(files) // 2
    choice = {}
    for b in gfa_levels:
        A = sum(lv[(fi, b)].sum(0) for fi in range(half) if (fi, b) in lv)
        choice[b] = int(np.argmin(A))
    tot_b = tot_all = 0.0
    for fi in range(half, len(files)):
        for b in gfa_levels:
            if (fi, b) in lv:
                tot_b += lv[(fi, b)][:, choice[b]].sum()
                tot_all += lv[(fi, b)][:, -1].sum()
    res["per_level_k"] = dict(choice={str(b): args.ks[j] for b, j in choice.items()},
                              gain_on_gfa_levels=(tot_b - tot_all) / tot_all)
    # ---- re-evaluate the budget oracle with a full forward (neighbours see the mixed allocation)
    c, _ = lagrangian(Lall, ks, float(args.reeval_budget))
    off = 0
    per_node = {}
    for key in sorted(lv):
        n = lv[key].shape[0]
        per_node[key] = torch.tensor(ks[c[off:off + n]].astype(np.int64))
        off += n
    re_tot = 0.0
    for fi, f in enumerate(files):
        bxyz = frame_bxyz(f, args.posq, prequantized=False, device="cuda")
        ov = {b: per_node[(fi, b)].cuda() for b in gfa_levels if (fi, b) in per_node}
        for m in mods:
            m.k_eval, m.k_override = None, ov
        re_tot += run_forward(model, bxyz, args.posq)[0]
    set_k(ALL)
    res["reeval"] = dict(budget=args.reeval_budget, independent_estimate=res["budget"].get(str(float(args.reeval_budget)), {}).get("oracle"),
                         fixed_same_k=res["fixed"].get(str(int(args.reeval_budget))),
                         full_forward=(re_tot - base) / base)
    # ---- shape: which of the four layer types (s0 / s1 x Morton / scan) matter? one type at k (others all keys),
    # and only one type with all keys (others k = 0). Uniform k per layer type: no selection with the true symbols.
    if args.shape:
        names = {id(m): n for n, m in model.named_modules() if isinstance(m, GFAWindow)}
        types = {t: [m for m in mods if names[id(m)].endswith(t)] for t in LAYER_TYPES}
        assert sum(len(v) for v in types.values()) == len(mods)
        res["shape"] = {}
        for label, setting in ([(f"{t}=0", {t: 0}) for t in LAYER_TYPES]
                               + [(f"{t}=16", {t: 16}) for t in LAYER_TYPES]
                               + [(f"only {t}", {u: 0 for u in LAYER_TYPES if u != t}) for t in LAYER_TYPES]):
            tot = 0.0
            for fi, f in enumerate(files[: args.shape_frames]):
                for m in mods:
                    m.k_eval, m.k_override = None, None
                for t, kk in setting.items():
                    for m in types[t]:
                        m.k_eval = kk
                bxyz = frame_bxyz(f, args.posq, prequantized=False, device="cuda")
                tot += run_forward(model, bxyz, args.posq)[0]
            ref = sum(frame_bits[fi] for fi in range(min(args.shape_frames, len(files))))
            res["shape"][label] = (tot - ref) / ref
            print(f"shape {label}: {100 * res['shape'][label]:+.2f}%", flush=True)
        set_k(ALL)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"oracle_{args.run}.json").write_text(json.dumps(res, indent=1))
    keys = sorted(lv)
    np.savez_compressed(out / f"lengths_{args.run}.npz", L=Lall.astype(np.float32), ks=ks,
                        level=np.concatenate([np.full(lv[key].shape[0], key[1]) for key in keys]),
                        frame=np.concatenate([np.full(lv[key].shape[0], key[0]) for key in keys]),
                        feats=np.concatenate([fv[key] for key in keys]).astype(np.float32),
                        feat_names=np.array(FEATS), frame_bits=np.array([frame_bits[i] for i in range(len(files))]),
                        files=np.array([str(f) for f in files]))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
