"""HB-166 (b) follow-up (2026-12-18, ANA-0024 section 4.7): where does the fixed range-image window (EXP-0235) lose
against the acquisition graph (EXP-0238)? The bit breakdown puts 78-100% of the gap on the smooth points (range change
< 1% from the laser's previous return), so compare the slots the two windows actually give, per point kind:

  chain part (8 slots): is the laser's previous return L1 (q - 1) among the valid slots, and in the nearest slot?
                        how many slots are valid?
  rows above (24 slots, rows 1 / 2 / 3): how many valid; of the graph's two returns straddling the predicted azimuth
                        (ranks -1, 0 on the row), how many are in the grid's window; the overlap of the two windows.

Both contexts are the training / estimate ones (full frame), same frames and posQ.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python scripts/analysis/grid_slots.py --n 6 --posq 16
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
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from train_lattice import frames_for, load_config, make_model  # noqa: E402

KINDS = ["smooth", "slope", "step", "first"]


def kw_of(run):
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{run}_*.yaml"))))
    return make_model(cfg["model"])[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-run", default="EXP-0235")
    ap.add_argument("--graph-run", default="EXP-0238")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--posq", type=float, nargs="+", default=[16.0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kg, kr = kw_of(a.grid_run), kw_of(a.graph_run)
    assert kg.get("grid") and not kr.get("grid")
    P = kr["prev"]
    rows = kr["rows_above"]
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", [a.seq], 1)]
    files = files[:: max(1, len(files) // a.n)][: a.n]
    ds = frames_for(files, kr)
    res = {}
    for q in a.posq:
        acc = {k: [] for k in ["kind", "l1_graph", "l1_grid", "l1_grid0", "nprev_graph", "nprev_grid"]
               + [f"{t}_{o}" for o, _ in rows for t in ("nrow_graph", "nrow_grid", "strad_in_grid", "strad_n", "overlap")]}
        with torch.no_grad():
            for i in range(len(ds)):
                b = collate([ds[i]])
                cg = build_context(b, q, **kg)
                cr = build_context(b, q, **kr)
                nbg, okg = cg["nb"].numpy(), cg["ok"].numpy()
                nbr, okr = cr["nb"].numpy(), cr["ok"].numpy()
                N = nbg.shape[0]
                laser = b["laser"].numpy()
                p = b["p"].numpy()
                r = np.linalg.norm(p, axis=1)
                prev_same = np.r_[False, laser[1:] == laser[:-1]]
                rel = np.full(N, np.inf)
                rel[prev_same] = np.abs(r[1:][prev_same[1:]] - r[:-1][prev_same[1:]]) / r[1:][prev_same[1:]]
                kind = np.where(~prev_same, 3, np.where(rel < 0.01, 0, np.where(rel < 0.10, 1, 2)))
                acc["kind"].append(kind)
                idx = np.arange(N)
                l1 = idx - 1
                # chain part
                acc["l1_graph"].append(((nbr[:, :P] == l1[:, None]) & okr[:, :P]).any(1))
                acc["l1_grid"].append(((nbg[:, :P] == l1[:, None]) & okg[:, :P]).any(1))
                acc["l1_grid0"].append((nbg[:, 0] == l1) & okg[:, 0])
                acc["nprev_graph"].append(okr[:, :P].sum(1))
                acc["nprev_grid"].append(okg[:, :P].sum(1))
                # rows above
                c0 = P
                for o, offs in rows:
                    W = len(offs)
                    sr, sg = slice(c0, c0 + W), slice(c0, c0 + W)
                    Rr, Or = nbr[:, sr], okr[:, sr]
                    Rg, Og = nbg[:, sg], okg[:, sg]
                    acc[f"nrow_graph_{o}"].append(Or.sum(1))
                    acc[f"nrow_grid_{o}"].append(Og.sum(1))
                    offs_a = np.array(offs)
                    js = [int(np.where(offs_a == t)[0][0]) for t in (-1, 0) if t in offs]
                    inn = np.zeros(N)
                    nst = np.zeros(N)
                    for j in js:
                        v = Or[:, j]
                        hit = ((Rg == Rr[:, j:j + 1]) & Og).any(1)
                        inn += v & hit
                        nst += v
                    acc[f"strad_in_grid_{o}"].append(inn)
                    acc[f"strad_n_{o}"].append(nst)
                    # overlap: valid graph returns that are also valid in the grid window
                    ov = np.zeros(N)
                    for j in range(W):
                        ov += Or[:, j] & ((Rg == Rr[:, j:j + 1]) & Og).any(1)
                    acc[f"overlap_{o}"].append(ov)
                    c0 += W
                print(f"[q={q:g} {i + 1}/{len(ds)}] {Path(files[i]).stem}: {N} points", flush=True)
        A = {k: np.concatenate(v) for k, v in acc.items()}
        out = {}
        for ki, kn in enumerate(KINDS + ["all"]):
            m = (A["kind"] == ki) if kn != "all" else np.ones(len(A["kind"]), bool)
            if m.sum() == 0:
                continue
            e = {"share": float(m.mean()),
                 "l1_in_graph": float(A["l1_graph"][m].mean()), "l1_in_grid": float(A["l1_grid"][m].mean()),
                 "l1_in_grid_slot0": float(A["l1_grid0"][m].mean()),
                 "valid_prev_graph": float(A["nprev_graph"][m].mean()), "valid_prev_grid": float(A["nprev_grid"][m].mean())}
            for o, offs in rows:
                e[f"row{o}_valid_graph"] = float(A[f"nrow_graph_{o}"][m].mean())
                e[f"row{o}_valid_grid"] = float(A[f"nrow_grid_{o}"][m].mean())
                e[f"row{o}_straddle_in_grid"] = float(A[f"strad_in_grid_{o}"][m].sum() / max(1, A[f"strad_n_{o}"][m].sum()))
                e[f"row{o}_overlap"] = float(A[f"overlap_{o}"][m].sum() / max(1, A[f"nrow_graph_{o}"][m].sum()))
            out[kn] = e
            print(f"posQ {q:g} {kn:7s} {e['share'] * 100:5.1f}% | L1 in chain: graph {e['l1_in_graph'] * 100:5.1f}%  grid "
                  f"{e['l1_in_grid'] * 100:5.1f}% (nearest slot {e['l1_in_grid_slot0'] * 100:5.1f}%), valid prev "
                  f"{e['valid_prev_graph']:.2f} / {e['valid_prev_grid']:.2f} | "
                  + " | ".join(f"row {o}: valid {e[f'row{o}_valid_graph']:.2f} / {e[f'row{o}_valid_grid']:.2f}, straddle in grid "
                               f"{e[f'row{o}_straddle_in_grid'] * 100:4.1f}%, overlap {e[f'row{o}_overlap'] * 100:4.1f}%"
                               for o, _ in rows), flush=True)
        res[f"{q:g}"] = out
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
