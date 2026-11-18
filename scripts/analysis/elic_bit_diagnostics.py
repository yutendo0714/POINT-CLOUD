"""M2 diagnostics: where does ELiC spend its bits? (go/no-go G1, docs/research/03_plan.md)

Per node of every level, with a trained model (default: official SemanticKITTI weights):
  bits = stage-1 + stage-2 code length; n3 = occupied neighbours in the 3x3x3 neighbourhood at that level
  (what one sparse conv sees); range from the sensor; number of children (popcount of the code).
Reports, per bit-depth level and over all levels >= --min-bitdepth:
  share of total bits, bits/node for isolated (n3 = 0) vs non-isolated nodes, share of bits on isolated
  nodes, and bits/node by range band.

Usage:
  python scripts/analysis/elic_bit_diagnostics.py --files third_party/ELiCv1/data/SemanticKITTIExample/*.ply \
      --posq 4 16 --out outputs/runs/ANA-0003/kitti_samples
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.engine.evaluate import frame_bxyz  # noqa: E402
from pcc.models.elic import ELiC, SENSOR_OFFSET_MM, load_official_checkpoint  # noqa: E402

RANGE_BANDS = [(0, 10), (10, 20), (20, 40), (40, 1e9)]


def popcount8(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.astype(np.uint8)[:, None], axis=1).sum(1)


def node_table(model, path: str, posq: float, prequant: bool) -> pd.DataFrame:
    bxyz = frame_bxyz(path, posq, prequant, "cuda")
    with torch.no_grad():
        out = model(bxyz, posq=posq, return_details=True)
    B = out["total_bitdepth"]
    rows = []
    for lv in out["levels"]:
        b = lv["bitdepth"]
        c = lv["coords"].cpu().numpy().astype(np.int64)
        bits = (lv["bits_s0"] + lv["bits_s1"]).cpu().numpy()
        n3 = cKDTree(c).query_ball_point(c, r=1, p=np.inf, return_length=True) - 1
        scale = 2 ** (B - b)
        origin = SENSOR_OFFSET_MM / posq / scale
        rng_m = np.linalg.norm(c + 0.5 - origin, axis=1) * posq * scale / 1000.0
        rows.append(pd.DataFrame(dict(file=Path(path).name, posq=posq, bitdepth=b, voxel_mm=posq * scale,
                                      bits=bits, n3=n3, range_m=rng_m,
                                      children=popcount8(lv["occ"].cpu().numpy()), n_points=out["n_points"])))
    return pd.concat(rows, ignore_index=True)


def summarize(df: pd.DataFrame, min_b: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_level = []
    for (q, b), g in df.groupby(["posq", "bitdepth"]):
        tot_q = df[df.posq == q].bits.sum()
        iso = g.n3 == 0
        r = dict(posq=q, bitdepth=b, voxel_mm=g.voxel_mm.iloc[0], nodes=len(g),
                 bit_share=g.bits.sum() / tot_q, iso_node_frac=iso.mean(),
                 bits_per_node=g.bits.mean(), bits_iso=g.bits[iso].mean(), bits_noniso=g.bits[~iso].mean(),
                 iso_bit_share_in_level=g.bits[iso].sum() / g.bits.sum(),
                 children_mean=g.children.mean())
        for lo, hi in RANGE_BANDS:
            m = (g.range_m >= lo) & (g.range_m < hi)
            r[f"bits_{lo}-{int(min(hi, 999))}m"] = g.bits[m].mean() if m.any() else np.nan
        per_level.append(r)
    per_level = pd.DataFrame(per_level)
    overall = []
    for q, g in df.groupby("posq"):
        fine = g[g.bitdepth >= min_b]
        iso = fine.n3 == 0
        overall.append(dict(posq=q, bpp=g.groupby("file").bits.sum().sum() / g.groupby("file").n_points.first().sum(),
                            fine_bit_share=fine.bits.sum() / g.bits.sum(),
                            fine_iso_node_frac=iso.mean(),
                            fine_iso_bit_share_of_total=fine.bits[iso].sum() / g.bits.sum(),
                            fine_bits_iso=fine.bits[iso].mean(), fine_bits_noniso=fine.bits[~iso].mean()))
    return per_level, pd.DataFrame(overall)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--posq", type=float, nargs="+", default=[4, 16])
    ap.add_argument("--ckpt", default=str(ROOT / "third_party/ELiCv1/model/SemanticKITTI/ELiCv1_K5.pt"))
    ap.add_argument("--prequantized", action="store_true")
    ap.add_argument("--min-bitdepth", type=int, default=11)
    ap.add_argument("--out", default=None, help="output prefix (writes _nodes.parquet-free CSV summaries)")
    args = ap.parse_args()

    model = ELiC(32, 3, 5).cuda().eval()
    load_official_checkpoint(model, args.ckpt)
    df = pd.concat([node_table(model, f, q, args.prequantized) for f in args.files for q in args.posq],
                   ignore_index=True)
    per_level, overall = summarize(df, args.min_bitdepth)
    pd.set_option("display.width", 250)
    print(per_level.round(3).to_string(index=False))
    print()
    print(overall.round(3).to_string(index=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        per_level.to_csv(f"{args.out}_per_level.csv", index=False)
        overall.to_csv(f"{args.out}_overall.csv", index=False)


if __name__ == "__main__":
    main()
