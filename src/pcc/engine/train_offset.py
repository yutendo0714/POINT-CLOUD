"""Training of post-decoding offset networks (HB-33; SparsePCGC's offset refinement as the base).

All our codecs are lossless at a given posQ, so the decoded cloud of a frame is its posQ grid: offset networks
are trained and evaluated without running a codec.

Data: SemanticKITTI frames at 1 mm (LidarFrameDataset(posq=1): mm + 2^17 offset as ELiC; duplicates removed,
as SparsePCGC's 1 mm training data), random z-rotation, the same dedicated data-order generator as the codec
trainings. Per step and per posQ in train.posq_list (upstream OffsetTrainer / OffsetModel.forward):
  grid    q = round(x / posQ) (unique voxels, Morton order for the graph context)
  target  mean in-voxel position (x / posQ - q) of the frame's points per voxel (upstream merge_points)
  loss    sum over posQ of the MSE between predicted and target offsets (voxel units)
Training crops (train.crop_sector_deg): a random azimuth sector per step, drawn from a dedicated generator
(identical for every variant). Validation (full frames): per-posQ offset MSE of the model and of the plain grid
(offset 0) on the val frames; the gain
10 log10(MSE_grid / MSE_model) is the D1-like improvement per voxel (D1/D2 themselves: scripts/eval/eval_offset.py).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from pcc.data import lidar
from pcc.engine.oom import retry_on_oom
from pcc.models.elic.model import LevelInfo
from pcc.models.elic.morton import morton3_code
from pcc.models.factory import build_model
from pcc.utils.tracking import REPO_ROOT, git_info, init_wandb


def frame_mm(bxyz_1mm: torch.Tensor) -> torch.Tensor:
    """(M, 4) [0, x, y, z] 1 mm coordinates (incl. the 2^17 offset) -> (M', 3) unique points."""
    return torch.unique(bxyz_1mm[:, 1:], dim=0)


def sector_crop(x1mm: torch.Tensor, start: float, width_deg: float) -> torch.Tensor:
    """Points of the azimuth sector [start, start + width) around the sensor (2^17 mm offset): training crops.
    The offset prediction is local (receptive field about +-18 voxels), so a sector keeps the scan structure
    while cutting the memory of full frames (> 6 GB with GFA-3D at posQ 4) to about width / 360."""
    d = x1mm[:, :2].double() - float(lidar.SENSOR_OFFSET_MM)
    az = torch.remainder(torch.atan2(d[:, 1], d[:, 0]) - start, 2 * math.pi)
    return x1mm[az < math.radians(width_deg)]


def offset_targets(x1mm: torch.Tensor, posq: float) -> tuple[torch.Tensor, torch.Tensor]:
    """posQ grid of a frame (Morton order) and the mean in-voxel position of its points (voxel units)."""
    g = x1mm.double() / posq
    q = torch.round(g)
    err = (g - q).float()
    uq, inv = torch.unique(q.int(), dim=0, return_inverse=True)
    cnt = torch.bincount(inv, minlength=uq.shape[0]).float()
    tgt = torch.zeros((uq.shape[0], 3), device=x1mm.device).index_add_(0, inv, err) / cnt[:, None]
    perm = torch.argsort(morton3_code(uq))
    return uq[perm], tgt[perm]


def grid_level(q: torch.Tensor, posq: float) -> LevelInfo:
    """Decoder-known level info of a posQ grid (finest level of the frame; sensor at 2^17 mm)."""
    b = int(round(math.log2((1 << 18) / posq)))
    return LevelInfo(coords=q, bitdepth=b, total_bitdepth=b, posq=float(posq))


def predict(model, q: torch.Tensor, posq: float) -> torch.Tensor:
    bxyz = torch.cat([torch.zeros_like(q[:, :1]), q], dim=1).int()
    return model(bxyz, grid_level(q, posq))


@torch.no_grad()
def validate(model, files: list[str], posq_list: list[float], device: str) -> dict:
    model.eval()
    sums = {q: [0.0, 0.0, 0] for q in posq_list}   # sum of squared errors (model, grid), number of values
    for f in files:
        x = frame_mm(lidar.LidarFrameDataset([f], posq=1)[0]["bxyz"].to(device))
        for q in posq_list:
            grid, tgt = offset_targets(x, q)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = retry_on_oom(lambda: predict(model, grid, q).float(), what=f"validation posQ{q}")
            sums[q][0] += float(((pred - tgt) ** 2).sum())
            sums[q][1] += float((tgt ** 2).sum())
            sums[q][2] += tgt.numel()
    model.train()
    logs = {}
    for q, (se_m, se_g, n) in sums.items():
        mse_m, mse_g = se_m / n, se_g / n
        logs[f"val/mse_posQ{int(q)}"] = mse_m
        logs[f"val/mse_grid_posQ{int(q)}"] = mse_g
        logs[f"val/gain_db_posQ{int(q)}"] = 10 * math.log10(mse_g / max(mse_m, 1e-12))
    return logs


def run_offset_training(cfg: dict, use_wandb: bool = True) -> Path:
    from pcc.engine.train import dataset_files, seed_everything   # shared protocol helpers

    exp = cfg["exp_id"]
    out_dir = REPO_ROOT / "outputs" / "runs" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    dcfg, tcfg, mcfg = cfg["data"], cfg["train"], cfg["model"]
    device = "cuda"
    seed_everything(int(cfg.get("seed", 0)))
    root = Path(dcfg["root"])
    root = root if root.is_absolute() else REPO_ROOT / root
    train_files, val_files = dataset_files(dcfg, root)

    model = build_model(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if mcfg.get("init_official"):
        from pcc.models.offset import load_official_offset
        load_official_offset(model, str(mcfg["init_official"]))
    print(f"[offset] {exp}: {n_params} params, {len(train_files)} train / {len(val_files)} val frames", flush=True)

    lr = float(tcfg.get("lr", 4e-4))
    ctx_lr_mult = float(tcfg.get("ctx_lr_mult", 1.0))
    if ctx_lr_mult != 1.0:
        ctx_ids = {id(p) for n, p in model.named_parameters() if any(c.startswith("ctx_") for c in n.split("."))}
        groups = [dict(params=[p for p in model.parameters() if id(p) not in ctx_ids], lr_mult=1.0),
                  dict(params=[p for p in model.parameters() if id(p) in ctx_ids], lr_mult=ctx_lr_mult)]
        opt = torch.optim.Adam(groups, lr=lr)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    amp = bool(tcfg.get("amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    max_steps = int(tcfg["max_steps"])
    decay_steps = [int(s) for s in tcfg.get("lr_decay_steps", [])]
    decay = float(tcfg.get("lr_decay", 0.1))
    posq_list = [float(q) for q in tcfg.get("posq_list", [4, 8, 16, 32, 64])]
    val_posq = [float(q) for q in cfg.get("val", {}).get("posq", [4, 16, 64])]
    min_points = int(tcfg.get("min_points", 1000))
    crop_deg = float(tcfg.get("crop_sector_deg", 0))   # 0: full frames
    crop_rng = torch.Generator().manual_seed(int(cfg.get("seed", 0)) + 1)   # same crops for every variant

    step = 0
    ckpt_last = out_dir / "ckpt_last.pt"
    if ckpt_last.exists() and tcfg.get("resume", True):
        st = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, lr = st["step"] + 1, st["lr"]
        print(f"[offset] resumed from step {st['step']}", flush=True)

    resolved = dict(cfg, n_params=n_params, n_train_files=len(train_files), n_val_files=len(val_files))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    run = init_wandb(exp, job_type="train", group=cfg.get("group"), tags=cfg.get("tags"),
                     notes=cfg.get("description"), config=resolved, enabled=use_wandb)
    loader = DataLoader(lidar.LidarFrameDataset(train_files, posq=1, augment=bool(dcfg.get("augment", True))),
                        batch_size=1, shuffle=True, num_workers=int(dcfg.get("num_workers", 6)),
                        collate_fn=lidar.collate_single, persistent_workers=True, prefetch_factor=4,
                        generator=torch.Generator().manual_seed(int(cfg.get("seed", 0))))
    log_every, val_every = int(tcfg.get("log_every", 100)), int(tcfg.get("val_every", 5000))
    ckpt_every = int(tcfg.get("ckpt_every", 5000))

    def save(path: Path) -> None:
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        step=step, lr=lr, cfg=cfg, git=git_info()), path)

    model.train()
    losses, t0, done = [], time.time(), step > max_steps
    torch.cuda.reset_peak_memory_stats()
    while not done:
        for batch in loader:
            x = frame_mm(batch["bxyz"].to(device, non_blocking=True))
            if crop_deg > 0:
                x = sector_crop(x, float(torch.rand(1, generator=crop_rng)) * 2 * math.pi, crop_deg)
            if x.shape[0] < min_points:
                continue
            def one_step():   # retried on the same batch after a CUDA OOM (pcc.engine.oom)
                opt.zero_grad(set_to_none=True)
                total = 0.0
                for q in posq_list:   # one backward per posQ (memory); the loss is their sum, as upstream
                    grid, tgt = offset_targets(x, q)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        pred = predict(model, grid, q)
                    loss = F.mse_loss(pred.float(), tgt)
                    scaler.scale(loss).backward()
                    total += loss.item()
                scaler.step(opt)
                scaler.update()
                return total

            losses.append(retry_on_oom(one_step, what=f"{exp} step {step}"))

            if step % log_every == 0:
                dt = time.time() - t0
                logs = {"train/loss": float(np.mean(losses)), "train/lr": lr,
                        "train/steps_per_s": len(losses) / max(dt, 1e-9),
                        "train/max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
                print(f"[offset] step {step} loss {logs['train/loss']:.5f} lr {lr:.2e} "
                      f"{logs['train/steps_per_s']:.2f} it/s mem {logs['train/max_mem_gb']:.2f}GB", flush=True)
                if run is not None:
                    run.log(logs, step=step)
                losses, t0 = [], time.time()
            if step in decay_steps:
                lr *= decay
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
                print(f"[offset] lr decay at step {step} -> {lr:.2e}", flush=True)
            if step > 0 and step % val_every == 0 and step < max_steps:
                logs = validate(model, val_files, val_posq, device)
                print(f"[val] step {step}: " + "  ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in logs.items()
                                                       if "gain" in k), flush=True)
                if run is not None:
                    run.log(logs, step=step)
            if step > 0 and step % ckpt_every == 0:
                save(ckpt_last)
            step += 1
            if step > max_steps:
                done = True
                break

    torch.save(dict(model=model.state_dict(), cfg=cfg, git=git_info()), out_dir / "model_final.pt")
    save(ckpt_last)
    logs = validate(model, val_files, val_posq, device)
    (out_dir / "final_val.yaml").write_text(yaml.safe_dump(logs, sort_keys=False))
    print("[val] final: " + "  ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in logs.items()), flush=True)
    if run is not None:
        run.log(logs, step=step)
        run.summary.update(logs)
        run.finish()
    return out_dir
