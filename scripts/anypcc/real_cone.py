"""Real bitstreams of AnyPcc + the laser-cone prior (EXP-0184r, 2026-12-10): upstream's reference coder
(third_party/AnyPcc/src/coder/coder_intra.py, unchanged) with its model's target_resnet wrapped, so that the cone
features of the nodes whose children are coded are added exactly where UCMCone adds them in training
(pcc.anypcc.model). The node scale is read from the coordinates: on our offset grid the sensor is at
131072 / (posQ x scale) in every level's units, so scale = 2^round(log2(131072 / (posQ x median x))). Encoder and decoder
get the same side information (the scan's motion + 64 cones, counted as 6 x 4 + 64 x 2 x 2 bytes as the lattice coder's
int16 cones: ~0.03 bpp). The first --check frames of each rate are decoded and compared with the voxel set.

  python scripts/anypcc/real_cone.py --exp-id EXP-0184r --weights outputs/runs/EXP-0184/model_final.pt --stride 50
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "AnyPcc" / "src"))
from coder.coder_intra import AnyPcc_CoderIntra  # noqa: E402  (upstream, unchanged)
from pcc.data import lidar  # noqa: E402
from pcc.engine.train import resolve_seqs  # noqa: E402
from pcc.lattice.data import sensor_for  # noqa: E402
from pcc.models.context.cone import cone_features  # noqa: E402
from pcc.utils.tracking import init_wandb  # noqa: E402

OFF = 131072.0
CKPT = ROOT / "outputs/weights/anypcc/AnyPcc/checkpoint/best_model_UCM_kitti.pt"
SIDE_BYTES = 6 * 4 + 64 * 2 * 2          # motion (float32) + cones (int16 slope and height), as the lattice coder


class ConeTarget(nn.Module):
    """target_resnet followed by the cone prior (as UCMCone.forward)."""

    def __init__(self, resnet: nn.Module, cone_mlp: nn.Module, n_cones: int = 2, max_node_mm: float = 128.0):
        super().__init__()
        self.resnet, self.cone_mlp = resnet, cone_mlp
        self.n_cones, self.max_node_mm = n_cones, max_node_mm
        self.posq, self.sensor = None, None

    def forward(self, x):
        y = self.resnet(x)
        if self.sensor is None or not self.sensor.get("valid", True):
            return y
        c = y.coords[:, 1:]
        med = float(torch.median(c[:, 0].float()))
        scale = 2 ** int(round(math.log2(OFF / (self.posq * max(med, 1.0)))))
        if scale < 1 or scale * self.posq > self.max_node_mm:
            return y
        with torch.no_grad():
            f = cone_features(c, scale, float(self.posq), self.sensor, self.n_cones)
            y.feats = y.feats + self.cone_mlp(f.to(y.feats.dtype))
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--weights", required=True, help="UCMCone state dict (finetune.py --cone)")
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--posq", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--check", type=int, default=5)
    ap.add_argument("--cone-max-mm", type=float, default=128.0)
    args = ap.parse_args()
    sd = torch.load(ROOT / args.weights, map_location="cpu")
    coder = AnyPcc_CoderIntra(model_path=str(CKPT), device="cuda:0", channels=64, kernel_size=5, posQ=1,
                              preprocess_scale=1.0, preprocess_shift=0.0, is_data_pre_quantized=True)
    base_sd = {k: v for k, v in sd.items() if not k.startswith("cone_mlp.")}
    coder.model.load_state_dict(base_sd)
    hidden = sd["cone_mlp.0.weight"].shape[0]
    cone_mlp = nn.Sequential(nn.Linear(18, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 64))
    cone_mlp.load_state_dict({k[len("cone_mlp."):]: v for k, v in sd.items() if k.startswith("cone_mlp.")})
    wrap = ConeTarget(coder.model.target_resnet, cone_mlp.cuda().eval(), max_node_mm=args.cone_max_mm).cuda()
    coder.model.target_resnet = wrap
    coder.model.eval()
    coder._model_path = None                 # never reload the upstream weights inside compress()
    files = lidar.semantickitti_files(ROOT / "data/semantickitti", resolve_seqs("test"), args.stride)
    out = ROOT / "outputs/runs" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for q in args.posq:
        wrap.posq = float(q)
        for i, f in enumerate(files):
            xyz = lidar.read_points(f).astype(np.float64)
            vox = np.unique(np.round((xyz * 1000.0 + OFF) / q).astype(np.int64), axis=0).astype(np.float32)
            wrap.sensor = sensor_for(f, 0.0)
            if i < args.check:
                ok, _, _, st = coder.test(vox)
                nbytes = st["compressed_size_bytes"]
            else:
                bs, _ = coder.compress(vox, return_metadata=True)
                nbytes, ok = len(bs), None
            side = SIDE_BYTES if wrap.sensor is not None and wrap.sensor.get("valid", True) else 0
            rows.append(dict(file=f, posq=q, n_points=len(xyz), bytes=nbytes, side_bytes=side,
                             bpp=8.0 * (nbytes + side) / len(xyz), lossless=ok))
        rr = [r for r in rows if r["posq"] == q]
        chk = [r["lossless"] for r in rr if r["lossless"] is not None]
        print(f"posQ {q}: frames {len(rr)}, bpp {np.mean([r['bpp'] for r in rr]):.4f} (side info included), "
              f"lossless {sum(chk)}/{len(chk)}", flush=True)
        (out / "per_frame.json").write_text(json.dumps(rows, indent=1))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    run = init_wandb(args.exp_id, job_type="eval", group="eval-rate",
                     config=dict(codec="AnyPcc + cone (reference coder, real bitstream)", weights=args.weights,
                                 stride=args.stride, posq=args.posq, n_frames=len(files)))
    if run is not None:
        for q in args.posq:
            run.summary[f"bpp_posQ{q}"] = float(np.mean([r["bpp"] for r in rows if r["posq"] == q]))
        run.finish()


if __name__ == "__main__":
    main()
