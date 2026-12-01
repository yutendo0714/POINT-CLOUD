"""Training of PCGCv2-type transform codecs (HB-26: graph aggregation inside the analysis / synthesis transforms).

Data: SemanticKITTI frames on the posQ grid with ELiC's quantisation (m -> mm + 2^17, / posQ, rounded), duplicates
removed, Morton order; random z-rotation; the same dedicated data-order generator as the other trainings; optional
random azimuth-sector crops (train.crop_sector_deg, own generator: identical crops for every variant).
Loss (upstream trainer.py): alpha * sum over the 3 decoder stages of the mean occupancy BCE (bits)
                            + beta * latent bits per point (factorised prior, uniform noise in training).
The voxels of the 1/8 scale are coded losslessly (ELiC; their bits do not depend on the transform and are added at
evaluation). Validation (full frames): latent bpp with rounded latents, BCE per stage (decoder with ground truth, as
in training) and the voxel recall of the test-time reconstruction (top-k with the true counts), which decides D1.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from pcc.data import lidar
from pcc.engine.oom import retry_on_oom
from pcc.models.elic.morton import morton3_code
from pcc.models.factory import build_model
from pcc.models.transform.pcgcv2 import isin, stage_bce_bits
from pcc.utils.tracking import REPO_ROOT, git_info, init_wandb


def frame_voxels(bxyz: torch.Tensor) -> torch.Tensor:
    """(M, 4) [0, x, y, z] quantised points -> (N, 3) unique voxels in Morton order."""
    q = torch.unique(bxyz[:, 1:], dim=0)
    return q[torch.argsort(morton3_code(q.long()))]


def sector_crop(q: torch.Tensor, posq: float, start: float, width_deg: float) -> torch.Tensor:
    """Voxels of the azimuth sector [start, start + width) around the sensor (2^17 mm offset)."""
    d = q[:, :2].double() * posq - float(lidar.SENSOR_OFFSET_MM)
    az = torch.remainder(torch.atan2(d[:, 1], d[:, 0]) - start, 2 * math.pi)
    return q[az < math.radians(width_deg)]


def frame_info(posq: float) -> dict:
    """Bit depth of a posQ grid of the 18-bit space (sensor at 2^17 mm) and posQ, for the context modules."""
    return dict(bitdepth=int(round(math.log2((1 << 18) / posq))), posq=float(posq))


def losses(out: dict, n_points: int) -> tuple[list[torch.Tensor], torch.Tensor]:
    bces = stage_bce_bits(out["stages"], out["gts"])
    bpp = -torch.log2(out["likelihood"]).sum() / n_points
    return bces, bpp


@torch.no_grad()
def validate(model, files: list[str], posq: float, device: str, max_frames: int | None = None,
             sector_deg: float = 0.0) -> dict:
    """Full frames, or (sector_deg > 0) each frame in azimuth sectors of that width (identical for every variant:
    the decoder's candidates of a full frame exceed 1.8M, too many for the graph context on a shared GPU)."""
    model.eval()
    info = frame_info(posq)
    bits = n_pts = 0.0
    bce_w = [0.0, 0.0, 0.0]
    correct = 0.0
    for f in files[:max_frames] if max_frames else files:
        q_all = frame_voxels(lidar.LidarFrameDataset([f], posq=posq)[0]["bxyz"].to(device))
        parts = [q_all] if sector_deg <= 0 else [
            sector_crop(q_all, posq, math.radians(k * sector_deg), sector_deg) for k in range(int(round(360 / sector_deg)))]
        for q in parts:
            if q.shape[0] < 8:
                continue
            def run_part(q=q):
                with torch.autocast("cuda", dtype=torch.float16):
                    (c3, y), (c2, _), (c1, _) = model.encode(q, info)
                    y_hat, lik = model.latent_code(y, c3, "round")
                    stages, _ = model.decode(c3, y_hat, [len(c2), len(c1), len(q)], [c2, c1, q], info)   # as in training
                    _, rec = model.decode(c3, y_hat, [len(c2), len(c1), len(q)], None, info)              # test time
                return c3, c2, c1, lik, stages, rec

            c3, c2, c1, lik, stages, rec = retry_on_oom(run_part, what="validation sector")
            bces = stage_bce_bits(stages, [c2, c1, q])
            bits += float(-torch.log2(lik).sum())
            n_pts += q.shape[0]
            for i in range(3):
                bce_w[i] += float(bces[i]) * q.shape[0]
            correct += float(isin(rec, q).float().sum())
    model.train()
    n_pts = max(n_pts, 1.0)
    out = {"bpp": bits / n_pts, "bce0": bce_w[0] / n_pts, "bce1": bce_w[1] / n_pts, "bce2": bce_w[2] / n_pts,
           "recall": correct / n_pts}
    return {f"val/{k}_posQ{int(posq)}": v for k, v in out.items()}


def run_transform_training(cfg: dict, use_wandb: bool = True) -> Path:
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
    posq = float(dcfg.get("posq", 4))
    info = frame_info(posq)

    model = build_model(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if mcfg.get("init_official"):
        from pcc.models.transform import load_official_pcgcv2
        load_official_pcgcv2(model, str(mcfg["init_official"]))
    print(f"[transform] {exp}: {n_params} params, {len(train_files)} train / {len(val_files)} val frames", flush=True)

    lr = float(tcfg.get("lr", 8e-4))
    alpha, beta = float(tcfg.get("alpha", 1.0)), float(tcfg.get("beta", 1.0))
    wd = float(tcfg.get("weight_decay", 1e-4))
    # HB-30 for the transforms: separate learning rate for the context modules (ctx_sites.*). ctx_lr_mult == 1 keeps
    # the original single-group optimiser (bit-identical to the earlier runs).
    ctx_lr_mult = float(tcfg.get("ctx_lr_mult", 1.0))
    if ctx_lr_mult != 1.0:
        ctx_ids = {id(p) for n, p in model.named_parameters() if n.startswith("ctx_sites.")}
        if not ctx_ids:
            raise ValueError("train.ctx_lr_mult set but the model has no context modules")
        groups = [dict(params=[p for p in model.parameters() if id(p) not in ctx_ids], lr_mult=1.0),
                  dict(params=[p for p in model.parameters() if id(p) in ctx_ids], lr_mult=ctx_lr_mult)]
        opt = torch.optim.Adam(groups, lr=lr, betas=(0.9, 0.999), weight_decay=wd)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=wd)
    amp = bool(tcfg.get("amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    max_steps = int(tcfg["max_steps"])
    decay_steps = [int(s) for s in tcfg.get("lr_decay_steps", [])]
    decay = float(tcfg.get("lr_decay", 0.1))
    # linear warm-up of the learning rate over the first lr_warmup_steps steps (0 = none, as the earlier runs). For
    # warm starts: a fresh Adam state at a trained point moves every weight by ~lr in its first steps
    # (2026-11-29 smoke: from EXP-0091 at 8e-4 the loss went 13 -> 91 within a few effective steps).
    warmup = int(tcfg.get("lr_warmup_steps", 0))
    # rate warm-up (HB-67): the latent-bits weight ramps linearly from 0 to beta over rate_warmup_steps (0 = none, as
    # the earlier runs), so the decoder learns to use the latent before the rate pulls it onto the prior. A conditional
    # prior can sharpen fast through its feature weights: without it the skeleton prior's latent fell 32 -> 4 bpp
    # within 300 steps while the stage-1 BCE got worse (2026-12-01 smoke)
    rate_warmup = int(tcfg.get("rate_warmup_steps", 0))
    crop_deg = float(tcfg.get("crop_sector_deg", 0))
    crop_rng = torch.Generator().manual_seed(int(cfg.get("seed", 0)) + 1)
    min_points = int(tcfg.get("min_points", 1000))
    val_frames = cfg.get("val", {}).get("max_frames")
    val_sector = float(cfg.get("val", {}).get("sector_deg", 0))

    step = 0
    ckpt_last = out_dir / "ckpt_last.pt"
    if ckpt_last.exists() and tcfg.get("resume", True):
        st = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, lr = st["step"] + 1, st["lr"]
        print(f"[transform] resumed from step {st['step']}", flush=True)
    elif cfg.get("init_from"):
        # warm start (HB-66): weights of a trained transform (model_final.pt / ckpt). Only context modules may be
        # missing; they are zero-initialised residuals, so the starting function is exactly the loaded model.
        src = Path(str(cfg["init_from"]))
        src = src if src.is_absolute() else REPO_ROOT / src
        sd = torch.load(src, map_location=device)["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or [k for k in missing if not k.startswith("ctx_sites.")]:
            raise RuntimeError(f"init_from mismatch: missing={missing} unexpected={unexpected}")
        print(f"[transform] initialised from {src} ({len(missing)} context tensors new)", flush=True)

    resolved = dict(cfg, n_params=n_params, n_train_files=len(train_files), n_val_files=len(val_files))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    run = init_wandb(exp, job_type="train", group=cfg.get("group"), tags=cfg.get("tags"),
                     notes=cfg.get("description"), config=resolved, enabled=use_wandb)
    loader = DataLoader(lidar.LidarFrameDataset(train_files, posq=posq, augment=bool(dcfg.get("augment", True))),
                        batch_size=1, shuffle=True, num_workers=int(dcfg.get("num_workers", 6)),
                        collate_fn=lidar.collate_single, persistent_workers=True, prefetch_factor=4,
                        generator=torch.Generator().manual_seed(int(cfg.get("seed", 0))))
    log_every, val_every = int(tcfg.get("log_every", 100)), int(tcfg.get("val_every", 5000))
    ckpt_every = int(tcfg.get("ckpt_every", 5000))

    def save(path: Path) -> None:
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        step=step, lr=lr, cfg=cfg, git=git_info()), path)

    model.train()
    hist, t0, done = [], time.time(), step > max_steps
    torch.cuda.reset_peak_memory_stats()
    while not done:
        for batch in loader:
            q = frame_voxels(batch["bxyz"].to(device, non_blocking=True))
            if crop_deg > 0:
                q = sector_crop(q, posq, float(torch.rand(1, generator=crop_rng)) * 2 * math.pi, crop_deg)
            if q.shape[0] < min_points:
                continue
            if warmup > 0 and step <= warmup:
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0) * min(1.0, (step + 1) / warmup)

            def one_step():   # retried on the same batch after a CUDA OOM (pcc.engine.oom)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    out = model(q, info, training=True)
                bces, bpp = losses(out, q.shape[0])
                b = beta * min(1.0, (step + 1) / rate_warmup) if rate_warmup > 0 else beta
                loss = alpha * sum(bces) + b * bpp
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                return [float(loss), float(bpp)] + [float(b) for b in bces]

            hist.append(retry_on_oom(one_step, what=f"{exp} step {step}"))

            if step % log_every == 0:
                h = np.mean(hist, axis=0)
                dt = time.time() - t0
                logs = {"train/loss": h[0], "train/latent_bpp": h[1], "train/bce0": h[2], "train/bce1": h[3],
                        "train/bce2": h[4], "train/lr": opt.param_groups[0]["lr"], "train/steps_per_s": len(hist) / max(dt, 1e-9),
                        "train/max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
                print(f"[transform] step {step} loss {h[0]:.4f} latent_bpp {h[1]:.4f} bce {h[2]:.3f}/{h[3]:.3f}/{h[4]:.3f} "
                      f"lr {logs['train/lr']:.2e} {logs['train/steps_per_s']:.2f} it/s mem {logs['train/max_mem_gb']:.2f}GB", flush=True)
                if run is not None:
                    run.log(logs, step=step)
                hist, t0 = [], time.time()
            if step in decay_steps:
                lr *= decay
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
                print(f"[transform] lr decay at step {step} -> {lr:.2e}", flush=True)
            if step > 0 and step % val_every == 0 and step < max_steps:
                logs = validate(model, val_files, posq, device, val_frames, val_sector)
                print(f"[val] step {step}: " + "  ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in logs.items()), flush=True)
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
    logs = validate(model, val_files, posq, device, None, val_sector)
    (out_dir / "final_val.yaml").write_text(yaml.safe_dump(logs, sort_keys=False))
    print("[val] final: " + "  ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in logs.items()), flush=True)
    if run is not None:
        run.log(logs, step=step)
        run.summary.update(logs)
        run.finish()
    return out_dir
