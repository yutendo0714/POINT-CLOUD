"""Speed first pass (2026-12-14, ANA-0022 section 5.6b): the anchored mixture has one component per neighbour slot and
physical hypothesis plus the free ones (0192 / 0213: 8 + 32 + 4 = 44). The codec's interval masses (log_mass, about
40% of the CPU time) are computed over all of them, while most carry almost no weight. If both sides drop the
components whose weight is below a threshold (deterministic: the same weights on both sides) and renormalise, how
much rate is lost, and how many components remain?

Per point: the range bits -log2 P(true voxel's segment) with the full mixture and with the pruned one (the model's own
segment bounds ctx lo / hi), on dev frames of 08 with a dev model (ADR-0018).

  nice -n 19 env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python scripts/analysis/prune_components.py --run EXP-0213 --n 4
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
from pcc.data import lidar  # noqa: E402
from pcc.lattice.codec import mixture  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from pcc.lattice.model import log_bin_prob  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0213")
    ap.add_argument("--seq", default="08")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--thr", type=float, nargs="+", default=[1e-6, 1e-5, 1e-4, 1e-3])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    assert cfg["data"]["train_seqs"] == "dev_train", "a dev model (ADR-0018)"
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), "cpu") if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data/semantickitti", [a.seq], 1)]
    files = files[:: max(1, len(files) // a.n)][: a.n]
    ds = frames_for(files, kw)
    res = {}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            for q in a.posq:
                ctx = with_feedback(build_context(b, q, **kw), fb, b, q, kw)
                t = torch.arange(ctx["lrhat"].shape[0])
                (lw, mu, sc), _ = mixture(model, ctx, t)
                lp = log_bin_prob(ctx["lo"], ctx["hi"], mu, torch.log(sc))
                full = -torch.logsumexp(lw + lp, 1).clamp_min(-30.0 * math.log(2)) / math.log(2)
                n_valid = torch.isfinite(lw).sum(1).double()
                r = res.setdefault(f"{q:g}", {"full": 0.0, "n": 0, "valid": 0.0, "thr": {}})
                r["full"] += float(full.sum())
                r["n"] += int(full.shape[0])
                r["valid"] += float(n_valid.sum())
                for th in a.thr:
                    keep = lw >= math.log(th)
                    lw2 = torch.where(keep, lw, torch.full_like(lw, -float("inf")))
                    lw2 = lw2 - torch.logsumexp(lw2, 1, keepdim=True)            # renormalise
                    pr = -torch.logsumexp(lw2 + lp, 1).clamp_min(-30.0 * math.log(2)) / math.log(2)
                    e = r["thr"].setdefault(f"{th:g}", {"bits": 0.0, "kept": 0.0})
                    e["bits"] += float(pr.sum())
                    e["kept"] += float(keep.sum(1).double().sum())
            msg = []
            for q in a.posq:
                r = res[f"{q:g}"]
                msg.append(f"posQ {q:g}: full {r['full'] / r['n']:.4f} ({r['valid'] / r['n']:.1f} comps) | " + " ".join(
                    f"{th}: {100 * (e['bits'] / r['full'] - 1):+.3f}% ({e['kept'] / r['n']:.1f})" for th, e in r["thr"].items()))
            print(f"[{i + 1}/{len(ds)}] " + "\n   ".join(msg), flush=True)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
