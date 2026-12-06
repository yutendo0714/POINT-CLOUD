"""Estimated-rate evaluation (model cross-entropy, no arithmetic coding).

Quantisation follows upstream compress.py (float64: m -> mm, +2^17, /posQ, round). Bits per point are
normalised by the number of *input* points (duplicates included), as in upstream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import torch

from pcc.data.lidar import quantize, read_points


def frame_bxyz(path: str, posq: float, prequantized: bool, device: str | torch.device) -> torch.Tensor:
    xyz = torch.from_numpy(np.asarray(read_points(path), dtype=np.float64))
    if prequantized and xyz.min() < 0:  # upstream compress.py only offsets pre-quantised data if negative
        q = torch.round((xyz + 131072) / posq).int()
    elif prequantized:
        q = torch.round(xyz / posq).int()
    else:
        q = quantize(xyz, posq, prequantized=False)
    return torch.cat([torch.zeros_like(q[:, :1]), q], dim=1).to(device)


@torch.no_grad()
def estimate_rate(model, files: list[str], posq_list: list[float], prequantized: bool = False,
                  device: str = "cuda", per_level: bool = True, sensor_fn=None) -> pd.DataFrame:
    """One row per (file, posQ): n_points, bits, bpp and (optionally) bits per bit-depth level."""
    was_training = model.training
    model.eval()
    rows = []
    from pcc.engine.oom import retry_on_oom

    for f in files:
        for q in posq_list:
            bxyz = frame_bxyz(f, q, prequantized, device)
            kw = {} if sensor_fn is None else dict(sensor=sensor_fn(f))
            out = retry_on_oom(lambda: model(bxyz, posq=q, return_details=per_level, **kw),
                               what=f"validation {Path(f).name} posQ{q}")
            row = dict(file=f, posq=q, n_points=int(out["n_points"]), bits=float(out["bits"]),
                       bpp=float(out["bpp"]), total_bitdepth=out["total_bitdepth"])
            if per_level:
                for lv in out["levels"]:
                    row[f"bits_b{lv['bitdepth']:02d}"] = float(lv["bits_s0"].sum() + lv["bits_s1"].sum())
                    row[f"nodes_b{lv['bitdepth']:02d}"] = int(lv["coords"].shape[0])
            rows.append(row)
    model.train(was_training)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean bpp per posQ plus per-level bits-per-point (sum over frames of level bits / sum of points)."""
    out = []
    for q, g in df.groupby("posq"):
        r = dict(posq=q, frames=len(g), bpp=g["bpp"].mean())
        npts = g["n_points"].sum()
        for c in sorted(c for c in g.columns if c.startswith("bits_b")):
            r[c.replace("bits_", "bpp_")] = g[c].sum() / npts
        out.append(r)
    return pd.DataFrame(out)
