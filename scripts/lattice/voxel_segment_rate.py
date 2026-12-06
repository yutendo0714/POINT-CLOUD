"""Range bits of the lattice coder when the symbol is the voxel along the predicted ray (what a real codec codes), not
the uniform bin of the training loss: -log2 of the model's mixture integrated over the ray's segment inside the
voxel where the predicted ray is at the point's true depth. With that symbol, the lateral correction of ANA-0010 is
exactly the remaining information (true voxel vs that voxel).

  python scripts/lattice/voxel_segment_rate.py EXP-0138 --out outputs/runs/EXP-0138/voxel_segment_val.json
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
from pcc.lattice.context import build_context, rot_apply, tproxy  # noqa: E402
from pcc.lattice.data import LatticeFrames, collate  # noqa: E402
from real_rate_check import mixture_params  # noqa: E402
from train_lattice import load_config, make_model  # noqa: E402

OFF_MM = 131072.0


@torch.no_grad()
def frame_bits(model, kw, b, posq):
    ctx = build_context(b, posq, **kw)
    est = model(ctx).double()
    lw, mu, ls = mixture_params(model, ctx)
    p, a, c, m = b["p"], b["a"], b["c"], b["m"]
    sinp, cosp = ctx["f_glob"][:, 2].double(), ctx["f_glob"][:, 3].double()
    d = torch.stack([cosp, sinp, a], 1)
    d = d / d.norm(dim=1, keepdim=True)
    o = torch.zeros_like(d)
    o[:, 2] = c
    t = tproxy(torch.atan2(p[:, 1], p[:, 0]))[:, None]
    rv = t * m[:, 3:6]
    o_f = rot_apply(rv, o) + t * m[:, 0:3]
    d_f = rot_apply(rv, d)
    s_true = ((p - o_f) * d_f).sum(1)
    vp = torch.round(((o_f + s_true[:, None] * d_f) * 1000 + OFF_MM) / posq)
    lo = (vp * posq - posq / 2 - OFF_MM) / 1000
    hi = lo + posq / 1000
    dd = torch.where(d_f.abs() < 1e-12, torch.full_like(d_f, 1e-12), d_f)
    t1, t2 = (lo - o_f) / dd, (hi - o_f) / dd
    s_in = torch.minimum(t1, t2).max(1).values.clamp_min(1e-4)
    s_out = torch.maximum(t1, t2).min(1).values.clamp_min(2e-4)
    sc = torch.exp(ls)
    Fo = (torch.exp(lw) * torch.sigmoid((torch.log(s_out)[:, None] - mu) / sc)).sum(1)
    Fi = (torch.exp(lw) * torch.sigmoid((torch.log(s_in)[:, None] - mu) / sc)).sum(1)
    seg = -torch.log2((Fo - Fi).clamp_min(2.0 ** -30))
    return float(est.mean()), float(seg.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{args.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / args.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.eval()
    files = lidar.semantickitti_files(ROOT / "data/semantickitti", ["08"], 10)[:200]
    ds = LatticeFrames(files)
    out = {f"{q:g}": dict(bin=[], seg=[]) for q in args.posq}
    for i in range(len(files)):
        b = collate([ds[i]])
        for q in args.posq:
            e, s = frame_bits(model, kw, b, q)
            out[f"{q:g}"]["bin"].append(e)
            out[f"{q:g}"]["seg"].append(s)
        if i % 20 == 0:
            print(i, {k: (round(np.mean(v["bin"]), 4), round(np.mean(v["seg"]), 4)) for k, v in out.items()}, flush=True)
    for k, v in out.items():
        print(f"posQ {k}: uniform bins {np.mean(v['bin']):.4f}, voxel segments {np.mean(v['seg']):.4f} bits/pt "
              f"({(np.mean(v['seg']) / np.mean(v['bin']) - 1) * 100:+.2f}%)", flush=True)
    if args.out:
        (ROOT / args.out).write_text(json.dumps(dict(run=args.run, frames=[Path(f).stem for f in files], posq=out), indent=1))


if __name__ == "__main__":
    main()
