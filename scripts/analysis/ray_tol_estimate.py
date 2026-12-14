"""HB-122 follow-up (2026-12-11): how many bits would the lattice coder need under Spindle's condition (every point within
tau of its original) if a point were reconstructed ON its predicted ray at a coded depth, instead of as a voxel?

Per point, from a trained lattice model's mixture over the depth along the decodable frame ray (o_f, d_f): the true
point's distance from that ray d_perp and its projection s; the depth interval that keeps the point within tau,
[s - a, s + a] with a = sqrt(tau^2 - d_perp^2); cost = -log2 of the mixture mass of that interval (the encoder picks
the most probable admissible depth cell; this is the cost of a cell of width 2a centred on the truth - an
approximation of the best cell of a fixed grid). Points with d_perp >= tau_lat would need an angle correction: counted
as escapes (their voxel at posQ 16 at the model's cost + a flag). Contexts are teacher-forced from the true voxels at
posq_feat (16: optimistic; 32: neighbours as noisy as tau-reconstructed ones). Plus the step classes and header as the
real coder (spindle_protocol.step_bits).

  python scripts/analysis/ray_tol_estimate.py --run EXP-0192 --stride 500 --posq-feat 16 32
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402
from pcc.lattice import codec  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402
from spindle_protocol import step_bits  # noqa: E402
from train_lattice import frames_for, load_config, load_fb_base, make_model, with_feedback  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0192")
    ap.add_argument("--stride", type=int, default=500)
    ap.add_argument("--posq-feat", type=float, nargs="+", default=[16.0, 32.0])
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--tau-lat", type=float, default=0.01, help="beyond this distance from the ray: an escape")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--denoise-mm", type=float, default=0.0,
                    help="upper bound of an encoder-side smoothing: each point moved along its sensor ray to the median "
                         "range of its laser's 5 returns (i-2..i+2), by at most this much; the tolerance left for the "
                         "depth cell is tau minus the move (triangle inequality)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(str(next((ROOT / "configs/lattice").glob(f"{a.run}_*.yaml"))))
    model, kw = make_model(cfg["model"])
    model.load_state_dict(torch.load(ROOT / "outputs/runs" / a.run / "ckpt_final.pt", map_location="cpu")["model"])
    model.to(a.device).eval()
    fb = load_fb_base(str(cfg["model"]["fb_base"]), a.device) if cfg["model"].get("fb_base") else None
    files = [str(f) for f in lidar.semantickitti_files(ROOT / "data" / "semantickitti", resolve_seqs("test"), a.stride)]
    ds = frames_for(files, kw)
    res = {f"{q:g}": [] for q in a.posq_feat}
    with torch.no_grad():
        for i in range(len(ds)):
            b = collate([ds[i]])
            n = len(b["p"])
            sb, hb, _ = step_bits(b)
            bd = {k: v.to(a.device) for k, v in b.items()}
            shift = torch.zeros(n, dtype=torch.float64, device=a.device)
            if a.denoise_mm > 0:                                      # the smoothed scan is what gets coded
                p0 = bd["p"]
                r0 = p0.norm(dim=1)
                lz = bd["laser"]
                cols = []
                for o_ in (-2, -1, 0, 1, 2):
                    j = (torch.arange(n, device=a.device) + o_).clamp(0, n - 1)
                    same = lz[j] == lz
                    cols.append(torch.where(same, r0[j], r0))
                rmed = torch.stack(cols, 1).median(1).values
                shift = (rmed - r0).clamp(-a.denoise_mm / 1000.0, a.denoise_mm / 1000.0)
                bd["p"] = p0 * ((r0 + shift) / r0.clamp_min(1e-6))[:, None]
            p = bd["p"]
            for q in a.posq_feat:
                ctx = with_feedback(build_context(bd, q, **kw, return_internal=True), fb, bd, q, kw)
                t = torch.arange(n, device=a.device)
                mix, _ = codec.mixture(model, ctx, t)
                bits_vox = model(ctx).double()                            # this posQ's voxel symbols (for escapes)
                o_f, d_f = ctx["int"]["o_f"], ctx["int"]["d_f"]
                s = ((p - o_f) * d_f).sum(1)
                perp = (p - o_f - s[:, None] * d_f).norm(dim=1)
                ok = perp < a.tau_lat
                tau_left = a.tau - shift.abs()
                half = torch.sqrt((tau_left ** 2 - perp.clamp(max=a.tau_lat) ** 2).clamp_min(1e-12))
                lo, hi = (s - half).clamp_min(1e-3), s + half
                lm = codec.log_mass(mix[0], mix[1], mix[2], lo[:, None], hi[:, None])[:, 0] / math.log(2.0)
                cost = torch.where(ok, -lm, bits_vox + 0.0)
                flag = -math.log2(1.0 - float((~ok).double().mean()) + 1e-12) * ok.double() \
                    + torch.where(ok, torch.zeros_like(cost), torch.full_like(cost, 8.0))
                row = dict(file=files[i], n=n, ray_bits=float((cost + flag).sum()) / n,
                           escape_frac=float((~ok).double().mean()), steps_bpp=sb / n, header_bpp=hb / n,
                           perp_mm_median=float(perp.median() * 1000.0), perp_mm_p99=float(perp.quantile(0.99) * 1000.0))
                row["total_bpp"] = row["ray_bits"] + row["steps_bpp"] + row["header_bpp"]
                res[f"{q:g}"].append(row)
            print(i, {k: round(v[-1]["total_bpp"], 3) for k, v in res.items()},
                  "esc", round(res[f"{a.posq_feat[0]:g}"][-1]["escape_frac"], 4), flush=True)
    summ = {k: dict(total_bpp=float(np.mean([r["total_bpp"] for r in v])), ray_bits=float(np.mean([r["ray_bits"] for r in v])),
                    escape_frac=float(np.mean([r["escape_frac"] for r in v])),
                    perp_mm_median=float(np.median([r["perp_mm_median"] for r in v])), frames=len(v))
            for k, v in res.items()}
    print(json.dumps(summ, indent=1))
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(dict(summary=summ, rows=res), indent=1))


if __name__ == "__main__":
    main()
