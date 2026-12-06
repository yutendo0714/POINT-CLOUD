"""Reference outputs of the official PCGCv2 (MinkowskiEngine, CPU) for checking the TorchSparse port.

Runs third_party/PCGCv2 unmodified (its entropy_model.py imports torchac only for actual coding, which is not used
here: a stub module is inserted) with an official checkpoint on a crop of a SemanticKITTI frame (posQ 4 grid, as
ELiC: m -> mm + 131072, / posQ, rounded, duplicates removed). Saves, in scale units (ME coordinates / stride):
  x (scale 0), latent coords + features (scale 3), coords of scales 2 / 1, entropy-model likelihood of the latent,
  decoder logits per stage (training mode, ground truth kept: deterministic) and the final voxels in training and
  test mode.
  .venv-me/bin/python scripts/analysis/pcgcv2_reference.py --out outputs/tests/pcgcv2_ref.npz
"""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SENSOR_OFFSET_MM = 131072


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default=str(ROOT / "data/semantickitti/sequences/08/velodyne/000000.bin"))
    ap.add_argument("--ckpt", default="/dpl/pcgcv2/ckpts/ckpts/r3_0.10bpp.pth")
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--sector-deg", type=float, default=40.0, help="azimuth crop (keeps the CPU run short)")
    ap.add_argument("--out", default=str(ROOT / "outputs/tests/pcgcv2_ref.npz"))
    args = ap.parse_args()
    sys.dont_write_bytecode = True                                # no __pycache__ inside third_party/
    sys.modules["torchac"] = types.ModuleType("torchac")          # only used by compress / decompress
    sys.path.insert(0, str(ROOT / "third_party/PCGCv2"))
    import MinkowskiEngine as ME
    from pcc_model import PCCModel

    pts = np.fromfile(args.frame, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360.0
    pts = pts[az < args.sector_deg]
    q = np.unique(np.round((pts * 1000.0 + SENSOR_OFFSET_MM) / args.posq).astype(np.int64), axis=0)
    print(f"{len(q)} voxels at posQ {args.posq}", flush=True)

    model = PCCModel()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True)["model"])
    model.eval()
    coords = torch.from_numpy(np.concatenate([np.zeros((len(q), 1), np.int64), q], 1)).int()
    x = ME.SparseTensor(features=torch.ones((len(q), 1)), coordinates=coords)
    out = {"x": q.astype(np.int32)}
    with torch.no_grad():
        y_list = model.encoder(x)
        y = y_list[0]
        out["latent_coords"] = (y.C[:, 1:] // 8).numpy().astype(np.int32)
        out["latent_feats"] = y.F.numpy()
        out["scale2"] = (y_list[1].C[:, 1:] // 4).numpy().astype(np.int32)
        out["scale1"] = (y_list[2].C[:, 1:] // 2).numpy().astype(np.int32)
        _, lik = model.entropy_bottleneck(y.F, quantize_mode=None)
        out["latent_likelihood"] = lik.numpy()
        gts = y_list[1:] + [x]
        nums = [[len(g.C)] for g in gts]
        cls, rec = model.decoder(y, nums, gts, training=True)
        for i, (c, s) in enumerate(zip(cls, (4, 2, 1))):
            out[f"stage{i}_coords"] = (c.C[:, 1:] // s).numpy().astype(np.int32)
            out[f"stage{i}_logits"] = c.F.squeeze(1).numpy()
        out["rec_train"] = rec.C[:, 1:].numpy().astype(np.int32)
        _, rec_test = model.decoder(y, nums, [None] * 3, training=False)
        out["rec_test"] = rec_test.C[:, 1:].numpy().astype(np.int32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print({k: v.shape for k, v in out.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
