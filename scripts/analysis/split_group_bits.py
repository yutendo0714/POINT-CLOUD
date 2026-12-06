"""Bits per node of group A and group B, per level, inside one model (EXP-0130-, HB-78).

With a node-group split, group B also sees group A's decoded symbols; the two groups are statistically alike
(Morton-alternating or checkerboard halves of the same level), so (B - A) / A within one model measures the value of
A's symbols without seed noise. For an unsplit model the same groups are formed with the same rule (B ~ A expected:
the check that the halves are alike). Works on intermediate checkpoints (ckpt_last.pt) during training.

  python scripts/analysis/split_group_bits.py EXP-0130 EXP-0123 --frames 40 --rule morton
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
from pcc.data import lidar  # noqa: E402
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.models.elic.model import split_groups  # noqa: E402
from pcc.models.factory import build_model  # noqa: E402


def isolated_mask(coords: torch.Tensor) -> torch.Tensor:
    """(N,) True if none of the 26 neighbours of the node is occupied at this level."""
    c = coords.long()
    key = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
    sk, _ = torch.sort(key)
    hit = torch.zeros(len(c), dtype=torch.bool, device=c.device)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                k = ((c[:, 0] + dx) << 42) | ((c[:, 1] + dy) << 21) | (c[:, 2] + dz)
                i = torch.searchsorted(sk, k).clamp_max(len(sk) - 1)
                hit |= sk[i] == k
    return ~hit


def load_run(run: str, ckpt: str):
    cfg = load_config(str(next((ROOT / "configs/experiments").glob(f"{run}_*.yaml"))))
    model = build_model(cfg["model"]).cuda().eval()
    d = ROOT / "outputs/runs" / run
    path = d / "model_final.pt" if ckpt == "final" and (d / "model_final.pt").exists() else d / "ckpt_last.pt"
    sd = torch.load(path, map_location="cuda")
    step = None
    if "model" in sd:
        step, sd = sd.get("step"), sd["model"]
    model.load_state_dict(sd)
    return cfg, model, path.name if step is None else f"{path.name} (step {step})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--frames", type=int, default=40, help="every k-th of the 200 dev validation frames")
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--rule", default=None, help="grouping for unsplit models (default: the split model's rule or morton)")
    ap.add_argument("--min-bitdepth", type=int, default=11)
    ap.add_argument("--ckpt", default="final", choices=["final", "last"])
    ap.add_argument("--mem-frac", type=float, default=0.3)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    out = {}
    for run in args.runs:
        cfg, model, which = load_run(run, args.ckpt)
        ns = getattr(model, "node_split", None)
        rule = args.rule or (ns["rule"] if ns else "morton")
        root = ROOT / cfg["data"]["root"]
        val = lidar.semantickitti_files(root, lidar.KITTI_DEV_VAL, int(cfg["data"].get("val_stride", 10)))[:200]
        files = val[:: max(1, len(val) // args.frames)][: args.frames]
        acc = {}
        with torch.no_grad():
            for f in files:
                o = model(frame_bxyz(f, args.posq, False, "cuda"), posq=args.posq, return_details=True)
                for lv in o["levels"]:
                    b = lv["bitdepth"]
                    if b < args.min_bitdepth:
                        continue
                    gb = lv["group_b"] if lv.get("group_b") is not None else split_groups(lv["coords"], rule)
                    iso = isolated_mask(lv["coords"])
                    bits = (lv["bits_s0"] + lv["bits_s1"]).double()
                    a = acc.setdefault(b, np.zeros((2, 2, 2)))   # [group A/B, isolated no/yes, (bits, nodes)]
                    for g, gm in ((0, ~gb), (1, gb)):
                        for i, im in ((0, ~iso), (1, iso)):
                            m = gm & im
                            a[g, i, 0] += float(bits[m].sum())
                            a[g, i, 1] += float(m.sum())
        print(f"\n### {run} ({which}, split: {ns}, groups: {rule}, {len(files)} frames, posQ{args.posq:g})")
        print("| level | nodes | A bit/node | B bit/node | (B-A)/A | isolated share | (B-A)/A isolated | (B-A)/A non-isolated |")
        print("|---|---|---|---|---|---|---|---|")
        res = {}
        tot = np.zeros(2)
        for b in sorted(acc):
            a = acc[b]
            A = a[0, :, 0].sum() / a[0, :, 1].sum()
            Bn = a[1, :, 0].sum() / a[1, :, 1].sum()
            iso_share = a[:, 1, 1].sum() / a[:, :, 1].sum()
            rel = lambda i: (a[1, i, 0] / max(a[1, i, 1], 1)) / max(a[0, i, 0] / max(a[0, i, 1], 1), 1e-9) - 1  # noqa: E731
            res[b] = dict(nodes=int(a[:, :, 1].sum()), A=A, B=Bn, rel=Bn / A - 1, iso_share=iso_share,
                          rel_iso=rel(1), rel_noniso=rel(0))
            tot += [a[0, :, 0].sum() + a[1, :, 0].sum(), a[1, :, 0].sum() - a[1, :, 1].sum() * A]
            print(f"| b{b} | {res[b]['nodes']} | {A:.3f} | {Bn:.3f} | {Bn / A - 1:+.1%} | {iso_share:.1%} | "
                  f"{rel(1):+.1%} | {rel(0):+.1%} |")
        print(f"B's saving relative to A-rate, summed over levels >= {args.min_bitdepth}: {tot[1] / tot[0]:+.2%} of these levels' bits")
        out[run] = dict(which=which, rule=rule, levels=res)
    d = ROOT / "outputs/runs/ANA-split"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"split_group_bits_{'_'.join(args.runs)}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
