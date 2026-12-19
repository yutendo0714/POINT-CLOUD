"""HB-196 (2026-12-19): a second message round without retraining - EXP-0249's model (trained on messages from a
message-free first pass) reads messages computed from a pass that already had messages (sharper posteriors; 3-hop
receptive field). Out of distribution for the model, so only indicative: lower bits suggest a trained second round may
help. Model estimate (range + lateral) on dev frames of 08.

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/analysis/msg_rounds_firstpass.py --stride 400 --frames 6
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
from pcc.data import lidar  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from pcc.lattice.model import MSG_G, msg_groups  # noqa: E402
from train_lattice import load_config, make_model, with_messages  # noqa: E402


def messages_from(ctx, model, ctx_in):
    """Each slot neighbour's responsibilities under the pass on ctx_in (which carries MSG_G message features)."""
    N, S = ctx["ok"].shape
    with torch.no_grad():
        r = model.responsibilities(ctx_in, msg_groups(model, ctx["slot_kind"])).float()
    nb = ctx["nb"]
    m = r[nb.clamp(max=N - 1)]
    m = torch.where((ctx["ok"] & (nb < N))[..., None], m, torch.zeros_like(m))
    out = dict(ctx)
    out["f_slot"] = torch.cat([ctx["f_slot"], m], 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0249")
    ap.add_argument("--stride", type=int, default=400)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], a.stride)][: a.frames]
    tot = {}
    for f in files:
        b = collate([LatticeFrames([f])[0]])
        n = len(b["p"])
        for q in (4.0, 16.0, 64.0):
            with torch.no_grad():
                ctx = build_context(b, q, **kw)
                c1 = with_messages(ctx, model)              # round 1 (as trained)
                bits = []
                model(c1)
                bits.append(float(sum(x.sum() for x in model.last_parts)))
                cur = c1
                for _ in range(a.rounds - 1):              # round k: messages from the pass with round k-1's messages
                    cur = messages_from(ctx, model, cur)
                    model(cur)
                    bits.append(float(sum(x.sum() for x in model.last_parts)))
            for k, v in enumerate(bits):
                tot.setdefault((q, k), [0.0, 0])
                tot[(q, k)][0] += v
                tot[(q, k)][1] += n
            print(f"{Path(f).stem} posQ {q:g}: " + " / ".join(f"round {k + 1} {v / n:.4f}" for k, v in enumerate(bits)),
                  flush=True)
    for q in (4.0, 16.0, 64.0):
        base = tot[(q, 0)][0]
        print(f"posQ {q:g}: " + " / ".join(f"round {k + 1} {tot[(q, k)][0] / tot[(q, k)][1]:.4f} "
                                           f"({100 * (tot[(q, k)][0] / base - 1):+.2f}%)" for k in range(a.rounds)))


if __name__ == "__main__":
    main()
