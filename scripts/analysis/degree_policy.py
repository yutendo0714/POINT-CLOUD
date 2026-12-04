"""Decodable "how many" policies for the window GFA (ANA-0007; proposal 2026-12-03, 3.1 and 4.1).

The per-node oracle of oracle_degree.py picks k with the true symbols (an upper bound that partly comes from
picking whichever of several predictions happened to be best). Here k is chosen only from decoder-known node
features (level, range, parent bits, siblings, occupied neighbours), with a table fitted on the first half of
the frames and evaluated on the second half:

  table policy : cells = bins of the features; per cell the k minimising sum_i l_i(k) + lam * n_cell * k on the
                 fitting frames (lam by bisection for a mean-k budget; lam = 0 for "best k, no budget")
  evaluated    : (1) independent estimate on the held-out frames, sum_i l_i(k_cell(i));
                 (2) full forward on the held-out frames with the per-node k (k_override): neighbours see the
                     mixed allocation; this is the number that counts.
Baselines on the same held-out frames: uniform k (exact: one column), the true-symbol oracle at the same budget,
and the noise baseline (best of k = 64 and all keys per node).

  python scripts/analysis/degree_policy.py --run EXP-0120 --lengths outputs/runs/ANA-0007/lengths_EXP-0120.npz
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
from pcc.models.context import GFAWindow  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402


def bisect_budget(S: np.ndarray, n: np.ndarray, ks: np.ndarray, budget: float | None) -> np.ndarray:
    """S (C, K) summed code lengths per cell and k, n (C,) nodes per cell -> per-cell choice (C,) whose mean k
    (weighted by n) is <= budget, the largest such; budget None -> argmin S."""
    def pick(lam):
        return np.argmin(S + lam * n[:, None] * ks[None, :], axis=1)
    if budget is None:
        return pick(0.0)
    N = n.sum()
    if (n * ks[pick(0.0)]).sum() / N <= budget:
        return pick(0.0)
    lo, hi = 0.0, 1.0
    while (n * ks[pick(hi)]).sum() / N > budget and hi < 1e8:
        hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (n * ks[pick(mid)]).sum() / N > budget:
            lo = mid
        else:
            hi = mid
    return pick(hi)


def bkey(b) -> str:
    """Budget key: "none" or the budget without a trailing .0 (16.0 and "16" -> "16")."""
    return "none" if b is None or str(b) == "none" else f"{float(b):g}"


def make_cells(level, F, names, train, spec):
    """Cell id per node from a spec like ("level", "r_m:4", "dens", "pbits:4", "nsib")."""
    col = {n: F[:, i] for i, n in enumerate(names)}
    ids = np.zeros(len(level), dtype=np.int64)
    mult = 1
    for s in spec:
        name, _, q = s.partition(":")
        if name == "level":
            v = level - level.min()
            nb = int(level.max() - level.min() + 1)
        elif name == "dens":
            v = np.digitize(col["dens"], [0.5, 2.5, 5.5])          # 0 | 1-2 | 3-5 | 6+
            nb = 4
        elif name == "nsib":
            v = (col["nsib"] > 1.5).astype(np.int64)                 # only child | has siblings
            nb = 2
        else:
            nq = int(q or 4)
            edges = np.quantile(col[name][train], np.linspace(0, 1, nq + 1)[1:-1])
            v = np.digitize(col[name], edges)
            nb = nq
        ids += v.astype(np.int64) * mult
        mult *= nb
    return ids, mult


def load_model(run):
    cfg = load_config(str(next((ROOT / "configs/experiments").glob(f"{run}_*.yaml"))))
    model = build_model(cfg["model"]).cuda()
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / run / "model_final.pt", map_location="cuda"))
    model.eval()
    return model, [m for m in model.modules() if isinstance(m, GFAWindow)]


def full_forward(model, mods, files, frames, level, frame, kvec, posq):
    """Total bits of the given frames with per-node k (kvec aligned with the npz rows)."""
    tot = 0.0
    for fi in frames:
        ov = {}
        for b in np.unique(level[frame == fi]):
            sel = (frame == fi) & (level == b)
            ov[int(b)] = torch.tensor(kvec[sel].astype(np.int64), device="cuda")
        for m in mods:
            m.k_eval, m.k_override = None, ov
        bxyz = frame_bxyz(files[fi], posq, prequantized=False, device="cuda")
        with torch.no_grad():
            tot += float(model(bxyz, posq=posq)["bits"])
    for m in mods:
        m.k_eval, m.k_override = None, None
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0120")
    ap.add_argument("--lengths", default="outputs/runs/ANA-0007/lengths_EXP-0120.npz")
    ap.add_argument("--posq", type=float, default=4)
    ap.add_argument("--budgets", type=float, nargs="+", default=[8, 16, 32])
    ap.add_argument("--reeval", nargs="*", default=["level", "level,r_m:4,dens,pbits:4,nsib"],
                    help="policies (comma-separated specs) to re-evaluate with a full forward")
    ap.add_argument("--reeval-budgets", nargs="*", default=["none", "16"])
    ap.add_argument("--choices", type=float, nargs="*", default=None,
                    help="restrict the policies to these k (e.g. 0 128: skip the GFA or use all keys)")
    ap.add_argument("--out", default="outputs/runs/ANA-0007/policy_EXP-0120.json")
    args = ap.parse_args()
    z = np.load(ROOT / args.lengths)
    L, ks, level, frame, F = z["L"].astype(np.float64), z["ks"], z["level"], z["frame"], z["feats"]
    names, frame_bits, files = [str(s) for s in z["feat_names"]], z["frame_bits"], [str(s) for s in z["files"]]
    nf = len(frame_bits)
    train, test = frame < nf // 2, frame >= nf // 2
    test_frames = list(range(nf // 2, nf))
    base = float(frame_bits[test_frames].sum())                      # all keys, held-out frames, all levels
    const = base - L[test, -1].sum()
    rel = lambda bits_gfa: (const + bits_gfa - base) / base         # noqa: E731
    res = dict(run=args.run, frames=nf, fit_frames=nf // 2, test_frames=len(test_frames), ks=ks.tolist(),
               uniform={str(int(k)): rel(L[test, j].sum()) for j, k in enumerate(ks)},
               noise_best_of_64_all=rel(np.minimum(L[test, -2], L[test, -1]).sum()))
    L_full, ks_full = L, ks
    if args.choices:
        cols = [int(np.where(ks == c)[0][0]) for c in args.choices]
        L, ks = L[:, cols], ks[cols]
        res["choices"] = ks.tolist()
    # true-symbol oracle on the held-out frames (upper bound), same budgets
    res["oracle"] = {}
    Lt = L[test]
    for bud in [None] + args.budgets:
        c = bisect_budget(Lt, np.ones(len(Lt)), ks, bud)
        res["oracle"][bkey(bud)] = dict(rel=rel(Lt[np.arange(len(Lt)), c].sum()),
                                                                 mean_k=float(ks[c].mean()))
    specs = ["level", "level,r_m:4", "level,dens", "level,pbits:4", "level,nsib", "level,r_m:4,dens,pbits:4,nsib",
             "level,r_m:8,dens,pbits:8,nsib"]
    res["policy"] = {}
    alloc = {}
    for spec in specs:
        ids, C = make_cells(level, F, names, train, spec.split(","))
        n_tr = np.bincount(ids[train], minlength=C).astype(np.float64)
        S = np.zeros((C, len(ks)))
        for j in range(len(ks)):
            S[:, j] = np.bincount(ids[train], weights=L[train, j], minlength=C)
        S[n_tr == 0, :] = 0.0
        S[n_tr == 0, -1] = -1.0                                        # unseen cells: all keys
        out = {}
        for bud in [None] + args.budgets:
            choice = bisect_budget(S, n_tr, ks, bud)
            kn = ks[choice[ids]]
            j = choice[ids[test]]
            key = bkey(bud)
            out[key] = dict(rel=rel(L[test][np.arange(test.sum()), j].sum()), mean_k_test=float(kn[test].mean()),
                            share_k0=float((kn[test] == 0).mean()), share_all=float((kn[test] >= ks[-1]).mean()),
                            cells=int(C), cells_seen=int((n_tr > 0).sum()))
            alloc[(spec, key)] = kn
        res["policy"][spec] = out
        print(spec, {k: f"{100 * v['rel']:+.2f}% (k {v['mean_k_test']:.1f})" for k, v in out.items()}, flush=True)
    # full forward on the held-out frames
    model, mods = load_model(args.run)
    # sanity: a uniform k through k_override reproduces the measured column on one frame
    j32 = int(np.where(ks_full == 32)[0][0])
    chk = full_forward(model, mods, files, test_frames[:1], level, frame, np.full(len(level), 32.0), args.posq)
    f0 = frame == test_frames[0]
    col = frame_bits[test_frames[0]] - L_full[f0, -1].sum() + L_full[f0, j32].sum()
    res["sanity_uniform32_override_vs_column"] = (chk - col) / col
    print(f"sanity (k_override uniform 32 vs column): {100 * res['sanity_uniform32_override_vs_column']:+.4f}%")
    res["reeval"] = {}
    for spec in args.reeval:
        for key in map(bkey, args.reeval_budgets):
            kn = alloc[(spec, key)]
            tot = full_forward(model, mods, files, test_frames, level, frame, kn, args.posq)
            res["reeval"][f"{spec} @ {key}"] = dict(independent=res["policy"][spec][key]["rel"],
                                                   full_forward=(tot - base) / base,
                                                   mean_k_test=res["policy"][spec][key]["mean_k_test"])
            print(f"reeval {spec} @ {key}: independent {100 * res['policy'][spec][key]['rel']:+.2f}% -> "
                  f"full forward {100 * (tot - base) / base:+.2f}%", flush=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "policy"}, indent=1))


if __name__ == "__main__":
    main()
