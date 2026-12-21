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

HB-207 (2026-12-21, ANA-0025 8): --hybrid-part trains on the hybrid's octree part only - per step 16 azimuth sectors
(the file-azimuth sectors of HB-200) get a split L_s drawn like HB-200's choices at the step's posQ (--posq-list), and
the returns of lasers >= L_s are the coded part; --cond-lattice gives the lattice part (lasers < L_s, decoded losslessly
before the octree part) to the prior's "raw" cue with the identity pose at the step's posQ (needs --prev raw). The two
runs with and without --cond-lattice see the same frames, rotations and splits (all drawn after the lists above).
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


# HB-207: per-sector splits like HB-200's choices on dev (08, lambda 45: posQ 32 mostly 40 / 48 / 36 with ~2.4 changes per
# frame; posQ 64 mostly 0 / 28 / 32 / 20 / 24 with ~4.5 changes) - a few runs of sectors, each run's L from these weights
SPLIT_W = {32.0: {0: .05, 28: .05, 32: .10, 36: .15, 40: .40, 48: .25},
           64.0: {0: .35, 16: .05, 20: .12, 24: .12, 28: .22, 32: .12, 40: .02}}
RUNS_W = {32.0: ([1, 2, 3, 4, 5, 6], [.10, .20, .25, .20, .15, .10]),        # runs of sectors (mean 3.4 / 5.5:
          64.0: ([2, 3, 4, 5, 6, 7, 8, 9], [.05, .10, .15, .20, .20, .15, .10, .05])}   # ~2.5 / ~4.3 changes)
N_SEC = 16


def draw_split(rng: random.Random, q: float) -> list[int]:
    """16 sector splits: circular runs, each run's L drawn from SPLIT_W[q] (an L = 0 run is octree only)."""
    w = SPLIT_W[q]
    n = rng.choices(RUNS_W[q][0], weights=RUNS_W[q][1])[0]
    cuts = sorted(rng.sample(range(N_SEC), n))
    Ls = [0] * N_SEC
    for j, c in enumerate(cuts):
        L = rng.choices(list(w), weights=list(w.values()))[0]
        end = cuts[(j + 1) % n] if n > 1 else c + N_SEC
        for s in range(c, end if end > c else end + N_SEC):
            Ls[s % N_SEC] = L
    return Ls


def hybrid_split(xyz: np.ndarray, laser: np.ndarray, Ls: list[int]) -> np.ndarray:
    """The lattice part's mask: returns of lasers < L_s of their file-azimuth sector (HB-200's file bins)."""
    bins = np.clip(((np.arctan2(xyz[:, 1], xyz[:, 0]) + math.pi) / (2 * math.pi) * N_SEC).astype(np.int64), 0, N_SEC - 1)
    return laser < np.asarray(Ls)[bins]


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
    ap.add_argument("--seqs", default="train", help="KITTI training sequences (alias): train = 00-10 (the test "
                    "protocol), dev_train = 00-07, 09, 10 (the dev protocol, ADR-0018)")
    ap.add_argument("--posq-list", default=None, help="HB-207: the training posQ drawn per step from this list (e.g. "
                    "32,64) instead of --posq")
    ap.add_argument("--hybrid-part", action="store_true", help="HB-207: train on the hybrid's octree part (see above)")
    ap.add_argument("--cond-lattice", action="store_true", help="HB-207: the lattice part as the prior's reference")
    ap.add_argument("--max-prev-mm", type=float, default=512.0, help="largest node (mm) that gets the prior's features")
    ap.add_argument("--lat-cue", action="store_true", help="HB-207 inter: the lattice part through its own pathway "
                    "(UCMCone lat), next to the previous scan of --prev; with --hybrid-part the previous scan is decoded "
                    "at the step's posQ")
    args = ap.parse_args()
    assert not args.cond_lattice or (args.hybrid_part and args.prev == "raw"), "--cond-lattice: --hybrid-part --prev raw"
    assert not args.lat_cue or (args.hybrid_part and not args.cond_lattice), "--lat-cue: --hybrid-part, not --cond-lattice"
    out = ROOT / "outputs/runs" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = UCMCone(64, 5, device="cuda", cone=args.cone, prev=args.prev, max_node_mm=args.cone_max_mm,
                    max_prev_mm=args.max_prev_mm, split=args.child_split, lat=args.lat_cue).load_upstream(str(CKPT))
    model.eval()
    model.cone, model.prev, model.split, model.lat = False, None, "z", False   # the check runs the upstream path
    check_port(model)
    model.cone, model.prev, model.split, model.lat = args.cone, args.prev, args.child_split, args.lat_cue
    if args.check_only:
        return
    files = dataset_files(args.dataset, "train" if args.dataset != "kitti" else args.seqs, 1)
    rng = random.Random(args.seed)
    order = [rng.randrange(len(files)) for _ in range(args.steps)]
    rots = [rng.random() * 2 * math.pi for _ in range(args.steps)]
    crops = [rng.random() * 2 * math.pi for _ in range(args.steps)]
    pq = [float(v) for v in args.prev_q.split(",")]
    prev_qs = [pq[rng.randrange(len(pq))] for _ in range(args.steps)]      # drawn last: the lists above are unchanged
    qs = [args.posq] * args.steps
    splits = [None] * args.steps
    if args.posq_list:                                                    # HB-207 (drawn after all the lists above)
        ql = [float(v) for v in args.posq_list.split(",")]
        qs = [ql[rng.randrange(len(ql))] for _ in range(args.steps)]
    if args.hybrid_part:
        splits = [draw_split(rng, q) for q in qs]
    is_new = lambda n: n.startswith(("cone_mlp.", "prev_mlp.", "split_emb.", "lat_mlp."))  # noqa: E731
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
        q = qs[step]
        ref = None
        if args.hybrid_part:                      # HB-207: the octree part of a drawn split (the lattice part: ref)
            from pcc.lattice.sensor import read_lattice
            xyz0, laser = read_lattice(f)
            keep = hybrid_split(xyz0, laser, splits[step])
            if (~keep).sum() < 100:               # (lasers < 64 found: no octree part) the whole scan, no reference
                keep[:] = False
            ref, xyz0 = xyz0[keep], xyz0[~keep]
        else:
            xyz0 = lidar.read_points(f).astype(np.float64)
        n_in = len(xyz0)
        if args.crop < 1.0:                       # a random azimuth sector (absolute coordinates kept: cone features valid)
            az = np.mod(np.arctan2(xyz0[:, 1], xyz0[:, 0]) - crops[step], 2 * math.pi)
            xyz0 = xyz0[az < args.crop * 2 * math.pi]
        xyz = rotate(xyz0, rots[step])
        C = voxels(xyz, q)
        x = SparseTensor(coords=C.cuda(), feats=torch.ones(len(C), 1, device="cuda"))
        with_prev = bool(args.prev) and not args.cond_lattice
        sensor = sensor_any(f, rots[step], with_prev=with_prev) if (args.cone or args.prev) else None
        if args.prev and sensor is not None and not args.cond_lattice:
            # the previous scan decoded coarsely (drawn); with --hybrid-part at the step's own posQ (the hybrid's rate)
            sensor["prev_q"] = q if args.hybrid_part else prev_qs[step]
        if args.lat_cue:                          # HB-207 inter: the lattice part through its own pathway
            sensor = dict(sensor) if sensor is not None else dict(valid=False, rot=float(rots[step]))
            sensor["lat"] = ref if ref is not None and len(ref) else None
        if args.cond_lattice:                     # the lattice part, decoded at the step's posQ, identity pose
            sensor = dict(sensor) if sensor is not None else dict(valid=False, rot=float(rots[step]))
            sensor.update(prev=ref if ref is not None and len(ref) else None, T=np.eye(4), prev_q=q)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            bits = model(x, sensor=sensor, posq=q, return_bits=True)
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
