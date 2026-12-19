"""HB-205 first pass (2026-12-20): how much of a cut chain's cost is its phase (the predicted firing azimuth)?

The lattice aims each return's ray at a predicted firing azimuth: the laser's phase (decoded azimuth - 0.09 deg x the
unit count) filtered over its previous returns (Kalman, steady-state gains; at coarse posQ each voxel-blurred
observation gets a small gain, so the phase moves slowly) plus 0.09 deg x the unit count. Where a chain is cut, the next
returns start from a stale phase (the returns before a gap) or from the nominal azimuth (start azimuth + the sum of the
rounded steps, which drifts, HB-169). HB-203's first pass found that 82% of the hybrid's lattice-context border loss
comes back when only the lattice returns' predicted azimuths are taken from the whole frame's context (3 frames,
posQ 64). This pass measures the same split for the tiles (the parallel decoding's cuts):
  tiled   the tiled model (e.g. EXP-0255) as trained (sectors x bands, each tile's chains start at the nominal azimuth);
  phase   the same model and the same cut context, but every return's predicted azimuth from the uncut context (the
          laser's phase filtered across the tile borders) - an upper bound of what sending the phase at the cuts gives;
  heads8  only the first 8 returns of each tile's chain take the uncut phase.
The difference tiled - phase is the phase's share of the tiles' cost (compare with the untiled run, e.g. EXP-0254).
Diagnostic (the uncut phase is not decodable in parallel); bits are the model's estimate.

  python scripts/analysis/hb205_phase_firstpass.py --run EXP-0255 --config EXP-0255_lattice_dev_fast_intra_msg_hoff.yaml \
      --stride 40 --posq 4 16 64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lattice"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from laser_split_sectors import files_for, load_lattice  # noqa: E402
from pcc.lattice.context import build_context  # noqa: E402
from pcc.lattice.data import collate  # noqa: E402

OUT = ROOT / "outputs/runs/ANA-HB205"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="EXP-0255")
    ap.add_argument("--config", default="EXP-0255_lattice_dev_fast_intra_msg_hoff.yaml")
    ap.add_argument("--stride", type=int, default=40)
    ap.add_argument("--dataset", default="dev", choices=["dev"])
    ap.add_argument("--posq", type=float, nargs="+", default=[4.0, 16.0, 64.0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--head-n", type=int, default=8)
    a = ap.parse_args()
    tl, model, ctx_kw, fb = load_lattice(a)
    assert any(ctx_kw.get(k) for k in ("sectors", "bands")), "a tiled model"
    # the uncut context for the phase only: no sectors / bands / reach / stagger (the rows-above key stays)
    uncut = {k: v for k, v in ctx_kw.items() if k not in ("sectors", "bands", "row_reach", "stagger")}
    files = files_for(a.stride, a.dataset)
    if a.limit:
        files = files[: a.limit]
    ds = tl.frames_for(files, ctx_kw)
    rows = []
    t0 = time.time()
    for i, f in enumerate(files):
        b = collate([ds[i]])
        bd = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in b.items()}
        row = dict(file=f, n=int(len(b["laser"])))
        for q in a.posq:
            with torch.no_grad():
                ci = build_context(bd, q, return_internal=True, **ctx_kw)
                th_cut = ci["int"]["th_pred"].double()
                th_unc = build_context(bd, q, return_internal=True, **uncut)["int"]["th_pred"].double()

                def bits(extra: dict) -> np.ndarray:
                    bb = dict(bd, **extra)
                    ctx = tl.with_messages(tl.with_feedback(build_context(bb, q, **ctx_kw), fb, bb, q, ctx_kw), model)
                    return model(ctx).double().cpu().numpy()

                tiled = bits({})
                phase = bits(dict(th_pred_ovr=th_unc))
                # the chains' first returns: no decoded earlier return of the laser in the tile (the nominal fallback)
                # - approximated as the first head_n returns of each (laser, tile) run in the native order
                # the cut chains' reach: the returns whose predicted azimuth differs (the first <= 32 of each tile's
                # chain); a chain's head is the first of each such run of the laser
                lk = b["laser"].numpy()
                diff = (th_cut - th_unc).abs().cpu().numpy() > 1e-12
                first = np.zeros(len(lk), bool)
                start = diff & np.r_[True, ~diff[:-1] | (lk[1:] != lk[:-1])]
                for st in np.where(start)[0]:
                    e = st
                    while e < len(lk) and e < st + a.head_n and lk[e] == lk[st]:
                        first[e] = True
                        e += 1
                ov = torch.where(torch.from_numpy(first).to(th_unc.device), th_unc, torch.full_like(th_unc, float("nan")))
                heads = bits(dict(th_pred_ovr=ov))
                d_err = (th_cut - th_unc).abs().cpu().numpy()
            row[f"{q:g}"] = dict(tiled=float(tiled.sum()), phase=float(phase.sum()), heads=float(heads.sum()),
                                 n_differ=int((d_err > 1e-12).sum()), n_heads=int(first.sum()),
                                 rms_dphi_mrad=float(np.sqrt(np.mean(d_err[d_err > 1e-12] ** 2)) * 1e3)
                                 if (d_err > 1e-12).any() else 0.0)
        rows.append(row)
        print(f"  {i + 1} / {len(files)} {Path(f).stem} " + json.dumps(
            {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in row.items() if isinstance(v, dict)})
              + f" ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"phase_{a.run}_s{a.stride}.json").write_text(json.dumps(rows))
    for q in a.posq:
        qs = f"{q:g}"
        t = np.array([r[qs]["tiled"] for r in rows])
        n = np.array([r["n"] for r in rows])
        for k in ("phase", "heads"):
            v = np.array([r[qs][k] for r in rows])
            print(f"posQ {qs}: {k} {100 * ((v - t) / t).mean():+.2f}% of the tiled model's bits "
                  f"({((v - t) / n).mean():+.4f} bit / point)")
        print(f"   returns whose predicted azimuth differs: {np.mean([r[qs]['n_differ'] / r['n'] for r in rows]) * 100:.1f}%"
              f", rms difference {np.mean([r[qs]['rms_dphi_mrad'] for r in rows]):.2f} mrad")


if __name__ == "__main__":
    main()
