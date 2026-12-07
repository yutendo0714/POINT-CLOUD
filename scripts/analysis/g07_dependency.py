"""G07 first pass (ADR-0013): how much dependence between neighbouring nodes' occupancy symbols is left once the best
model (EXP-0123) has predicted them, and on which graph?

0123 codes every level in two stages (Q1, Q2; 16-way symbols each), all nodes of a stage in parallel from decoded
context only. For each node and stage we take the model's predicted distribution p (captured logits) and its actual
symbol s. Diagnostic (uses same-stage information of a neighbour, i.e. what a factorised / split coder could exploit;
not a codec result): code s with an exact adaptive coder (ray_model.adaptive_bits) under
  base: context = (argmax p, confidence bin of max p)
  +nb : the same plus the neighbour's actual symbol of the same stage, for three neighbour graphs:
        Morton (previous node in Morton order), Euclid (nearest other node), scan (previous node on the same laser,
        laser from the nearest cone and sensor azimuth - decodable, ANA-0010).
The drop base -> +nb is the information the neighbour's symbol carries beyond the model's prediction (learning cost
included); next to the model's own cost (mean -log2 p(s)).

  python scripts/analysis/g07_dependency.py --frames 4 --stride 1000 --posq 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p_ in ("src", "scripts", "scripts/analysis"):
    sys.path.insert(0, str(ROOT / p_))
import pcc.models.elic.model as elic_model  # noqa: E402
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.lattice.sensor import fit_sensor, lasers_from_order, tproxy, undo_motion  # noqa: E402
from ray_model import adaptive_bits  # noqa: E402
from split_group_bits import load_run  # noqa: E402

OFF_MM = 131072.0
CAPTURE: list = []
_orig_node_bits = elic_model.node_bits


def _capture_node_bits(logits, symbols):
    CAPTURE.append((logits.detach().float().cpu(), symbols.detach().long().view(-1).cpu()))
    return _orig_node_bits(logits, symbols)


elic_model.node_bits = _capture_node_bits


def neighbours(coords: np.ndarray, scale: int, posq: float, m, a, c):
    n = len(coords)
    prev_m = np.r_[-1, np.arange(n - 1)]                               # coords are in Morton order
    from scipy.spatial import cKDTree
    _, nn = cKDTree(coords.astype(np.float64)).query(coords.astype(np.float64), k=2)
    euc = nn[:, 1]
    cen = (coords.astype(np.float64) * scale * posq + (scale - 1) * posq / 2 - OFF_MM) / 1000.0
    qs = undo_motion(m, cen, tproxy(np.arctan2(cen[:, 1], cen[:, 0])))
    rho = np.hypot(qs[:, 0], qs[:, 1])
    las = np.abs(qs[:, 2:3] - (a[None] * rho[:, None] + c[None])).argmin(1)
    az = np.mod(np.arctan2(qs[:, 1], qs[:, 0]), 2 * np.pi)
    order = np.lexsort((az, las))
    prev_s = np.full(n, -1)
    same = las[order][1:] == las[order][:-1]
    prev_s[order[1:][same]] = order[:-1][same]
    return dict(Morton=prev_m, Euclid=euc, scan=prev_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0123")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--stride", type=int, default=1000)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--min-b", type=int, default=12)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.2)
    cfg, model, which = load_run(args.run, "final")
    files = sorted((ROOT / "data/semantickitti/sequences/08/velodyne").glob("*.bin"))[::args.stride][: args.frames]
    acc: dict = {}
    for f in files:
        p = np.fromfile(f, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        m, a, c = fit_sensor(p, lasers_from_order(p), sub=24)
        CAPTURE.clear()
        with torch.no_grad():
            o = model(frame_bxyz(str(f), args.posq, False, "cuda"), posq=args.posq, return_details=True)
        B = int(o["total_bitdepth"])
        assert len(CAPTURE) == 2 * len(o["levels"]), (len(CAPTURE), len(o["levels"]))
        for li, lv in enumerate(o["levels"]):
            b = int(lv["bitdepth"])
            if b < args.min_b:
                continue
            coords = lv["coords"].long().cpu().numpy()
            nbs = neighbours(coords, 1 << (B - b), args.posq, m, a, c)
            for st in (0, 1):
                logits, sym = CAPTURE[2 * li + st]
                pr = F.softmax(logits, -1).numpy()
                s = sym.numpy()
                top = pr.argmax(1)
                conf = np.clip((pr.max(1) * 4).astype(int), 0, 3)
                model_bits = float(-np.log2(np.clip(pr[np.arange(len(s)), s], 1e-10, 1)).mean())
                r = dict(n=len(s), model=model_bits, base=adaptive_bits(s, np.c_[top, conf]))
                for g, nb in nbs.items():
                    ns = np.where(nb >= 0, s[np.maximum(nb, 0)], 16)
                    r[g] = adaptive_bits(s, np.c_[top, conf, ns])
                key = f"b{b}_Q{st + 1}"
                acc.setdefault(key, []).append(r)
        print(f.stem, "done", flush=True)
    summ = {}
    for key, rs in sorted(acc.items()):
        w = np.array([r["n"] for r in rs], dtype=np.float64)
        d = {k: float(np.average([r[k] for r in rs], weights=w)) for k in rs[0] if k != "n"}
        summ[key] = d
        print(f"{key}: model {d['model']:.3f} | adaptive (argmax, conf) {d['base']:.3f} -> + neighbour: "
              f"Morton {d['Morton']:.3f}  Euclid {d['Euclid']:.3f}  scan {d['scan']:.3f}  bits/node", flush=True)
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
