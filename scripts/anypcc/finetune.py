"""Fine-tune AnyPcc's official KITTI weights with / without the laser-cone prior (EXP-0183 / 0184, 2026-12-10).

The official weights are the strongest baseline at coarse rates (EXP-0170: 2.215 bpp at posQ 64 on the 413 test frames,
our ELiC A + cone + ray 2.368). The pair separates the cone's effect from the extra training: both runs start from the
official weights, see the same frames in the same order with the same schedule; the only difference is the cone MLP
(zero-initialised, so the cone run also starts exactly at the official model). Test protocol: SemanticKITTI 00-10
(AnyPcc's own KITTI training split), posQ 4 on our offset grid (non-negative coordinates, duplicates merged), random
rotation about z (the cone features undo it). Adam, lr 1e-4 (cone MLP 1e-3), cosine to 0 over --steps.

Before training, the port is checked against the official coder: the estimated bits of the official weights on
11/000000 at posQ 16 must be within 3% of the reference coder's real bitstream (5.299 bpp, EXP-0170 debugging);
otherwise the run aborts (nothing is trained on a wrong port).

  python scripts/anypcc/finetune.py --exp-id EXP-0184 --cone        # with the cone prior
  python scripts/anypcc/finetune.py --exp-id EXP-0183                # the control (same fine-tuning, no cone)
  python scripts/anypcc/finetune.py --exp-id EXP-0186 --cone --prev render   # + the rendered previous scan (HB-143)

--prev (inter coding): the previous scan (ground-truth poses on 00-10) as a prior, "raw" (its voxels moved by the pose,
EXP-0178's cue) or "render" (cut by this scan's cones). Training is at posQ 4 only, but at a coarse rate the previous
scan is decoded coarsely: each step draws the previous decode's posQ from --prev-q (the features are used on nodes of at
least twice that voxel, as at that rate). The draws come after the other random lists (same frames / rotations / crops
as the runs without the prior).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pcc.anypcc.model import UCMCone  # noqa: E402
from pcc.data import lidar  # noqa: E402
from pcc.data.lidar import resolve_seqs  # noqa: E402
from pcc.lattice.data import sensor_for  # noqa: E402
from pcc.utils.tracking import init_wandb  # noqa: E402
from torchsparse import SparseTensor  # noqa: E402

CKPT = ROOT / "outputs/weights/anypcc/AnyPcc/checkpoint/best_model_UCM_kitti.pt"
OFF = 131072.0


def sensor_any(path: str, rot: float = 0.0, with_prev: bool = False):
    """Side information of a scan: KITTI (pcc.lattice.data.sensor_for) or nuScenes (pcc.data.nuscenes.sensor_for,
    ADR-0016: its own time model; no previous-scan prior yet)."""
    if path.endswith(".pcd.bin"):
        from pcc.data import nuscenes
        return nuscenes.sensor_for(path, rot)
    return sensor_for(path, rot, with_prev=with_prev)


K360_DRIVES = ["k3_0003", "k3_0007", "k3_0010"]


def dataset_files(dataset: str, split: str, stride: int) -> list[str]:
    """KITTI: train = 00-10, test = 11-21. nuScenes (ADR-0016): the official splits' keyframes, scene points."""
    if dataset == "nuscenes":
        from pcc.data import nuscenes
        root = ROOT / ("data/nuscenes_test" if split == "test" else "data/nuscenes")
        return nuscenes.split_files(root, split, keyframes_only=True, stride=stride)
    if dataset == "kitti360":                 # 2026-12-16: KITTI-360 in the KITTI layout, final confirmation only (ADR-0018)
        return lidar.semantickitti_files(ROOT / "data/kitti360_seq", K360_DRIVES if split in ("all", "test") else
                                         split.split(","), stride)
    return lidar.semantickitti_files(ROOT / "data/semantickitti", resolve_seqs(split), stride)


def voxels(xyz_m: np.ndarray, posq: float) -> torch.Tensor:
    v = np.unique(np.round((xyz_m.astype(np.float64) * 1000.0 + OFF) / posq).astype(np.int64), axis=0)
    c = np.concatenate([np.zeros((len(v), 1), dtype=np.int64), v], 1)
    return torch.from_numpy(c.astype(np.int32))


def rotate(xyz: np.ndarray, rot: float) -> np.ndarray:
    c, s = math.cos(rot), math.sin(rot)
    return xyz @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T


def est_bits(model: UCMCone, path: str, posq: float, rot: float = 0.0) -> tuple[float, int]:
    xyz = lidar.read_points(path).astype(np.float64)
    if rot:
        xyz = rotate(xyz, rot)
    C = voxels(xyz, posq)
    x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
    sensor = sensor_any(path, rot, with_prev=bool(model.prev)) if (model.cone or model.prev) else None
    bits = model(x, sensor=sensor, posq=posq, return_bits=True)
    return float(bits), len(xyz)


def check_port(model: UCMCone):
    f = str(ROOT / "data/semantickitti/sequences/11/velodyne/000000.bin")
    with torch.no_grad():
        bits, n = est_bits(model, f, 16.0)
    bpp = bits / n
    ok = abs(bpp / 5.299 - 1) < 0.03
    print(f"[check] port on 11/000000 posQ 16: {bpp:.4f} bpp (official coder 5.299) -> {'ok' if ok else 'MISMATCH'}",
          flush=True)
    if not ok:
        raise SystemExit("the ported AnyPcc does not reproduce the official coder - not training")
    return bpp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--cone", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--posq", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--crop", type=float, default=0.5, help="train on a random azimuth sector of this fraction of the "
                    "scan (the full scan at 64 channels / kernel 5 needed > 11 GB, OOM next to another job)")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast for the forward (bits in fp32)")
    ap.add_argument("--prev", choices=["raw", "render", "both"], default=None)
    ap.add_argument("--prev-q", default="4,8,16,32,64", help="posQ of the previous scan's decode, drawn per step")
    ap.add_argument("--cone-max-mm", type=float, default=128.0, help="largest node (mm) that gets the cone features")
    ap.add_argument("--child-split", choices=["z", "sensor"], default="z", help="HB-142: the 4-child stages near / far")
    ap.add_argument("--dataset", choices=["kitti", "nuscenes"], default="kitti",
                    help="nuscenes (ADR-0016): train split keyframes, scene points, nuScenes side information")
    args = ap.parse_args()
    out = ROOT / "outputs/runs" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = UCMCone(64, 5, device="cuda", cone=args.cone, prev=args.prev,
                    max_node_mm=args.cone_max_mm, split=args.child_split).load_upstream(str(CKPT))
    model.eval()
    model.cone, model.prev, model.split = False, None, "z"     # the check runs the upstream path (no sensor)
    check_port(model)
    model.cone, model.prev, model.split = args.cone, args.prev, args.child_split
    if args.check_only:
        return
    files = dataset_files(args.dataset, "train", 1)
    rng = random.Random(args.seed)
    order = [rng.randrange(len(files)) for _ in range(args.steps)]
    rots = [rng.random() * 2 * math.pi for _ in range(args.steps)]
    crops = [rng.random() * 2 * math.pi for _ in range(args.steps)]
    pq = [float(v) for v in args.prev_q.split(",")]
    prev_qs = [pq[rng.randrange(len(pq))] for _ in range(args.steps)]      # drawn last: the lists above are unchanged
    is_new = lambda n: n.startswith(("cone_mlp.", "prev_mlp.", "split_emb."))  # noqa: E731
    new = [p for n, p in model.named_parameters() if is_new(n)]
    old = [p for n, p in model.named_parameters() if not is_new(n)]
    groups = [{"params": old, "lr": args.lr}] + ([{"params": new, "lr": args.lr_new}] if new else [])
    opt = torch.optim.Adam(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    run = init_wandb(args.exp_id, job_type="train", group="M5-anypcc",
                     config=dict(vars(args), base="AnyPcc official KITTI weights (best_model_UCM_kitti.pt)"))
    model.train()
    t0 = time.time()
    ema = None
    for step in range(args.steps):
        f = files[order[step]]
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        xyz0 = lidar.read_points(f).astype(np.float64)
        n_in = len(xyz0)
        if args.crop < 1.0:                       # a random azimuth sector (absolute coordinates kept: cone features valid)
            az = np.mod(np.arctan2(xyz0[:, 1], xyz0[:, 0]) - crops[step], 2 * math.pi)
            xyz0 = xyz0[az < args.crop * 2 * math.pi]
        xyz = rotate(xyz0, rots[step])
        C = voxels(xyz, args.posq)
        x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
        sensor = sensor_any(f, rots[step], with_prev=bool(args.prev)) if (args.cone or args.prev) else None
        if args.prev and sensor is not None:
            sensor["prev_q"] = prev_qs[step]
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            bits = model(x, sensor=sensor, posq=args.posq, return_bits=True)
        loss = bits.float() / max(len(xyz), 1)    # bits per input point of the trained part (as the evaluation)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema = float(loss) if ema is None else 0.99 * ema + 0.01 * float(loss)
        if (step + 1) % 100 == 0:
            print(f"[ft] step {step + 1} bpp {float(loss):.4f} ema {ema:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{(time.time() - t0) / (step + 1):.3f} s/step", flush=True)
            if run:
                run.log({"train/bpp_ema": ema, "lr": opt.param_groups[0]["lr"]}, step=step + 1)
        if (step + 1) % 5000 == 0:
            torch.save(model.state_dict(), out / "ckpt_last.pt")
    torch.save(model.state_dict(), out / "model_final.pt")
    (out / "train_done.json").write_text(json.dumps(dict(steps=args.steps, ema=ema, seconds=time.time() - t0)))
    if run:
        run.finish()


if __name__ == "__main__":
    main()
