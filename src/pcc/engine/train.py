"""Training loop (faithful to upstream ELiC train.py, plus lazy loading, validation, wandb, resume).

Upstream: Adam(lr 5e-4), AMP + GradScaler, batch size 1, posQ=4 (16-bit), random z-rotation,
LR x0.1 at the given steps (checked after each step), BoE centres from k-means, all cores initialised
from core 0. Loss = estimated bits per input point.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from pcc.data import lidar
from pcc.engine.oom import retry_on_oom
from pcc.engine.evaluate import estimate_rate, frame_bxyz, summarize
from pcc.models.elic.boe import fit_centers, level_histograms
from pcc.models.factory import build_model
from pcc.utils.tracking import REPO_ROOT, git_info, init_wandb

SEQ_ALIASES = {"train": lidar.KITTI_TRAIN, "test": lidar.KITTI_TEST,
               "dev_train": lidar.KITTI_DEV_TRAIN, "dev_val": lidar.KITTI_DEV_VAL}


def resolve_seqs(v) -> list[str]:
    if isinstance(v, str):
        return SEQ_ALIASES[v] if v in SEQ_ALIASES else [v]
    return [f"{int(s):02d}" if str(s).isdigit() else str(s) for s in v]


def dataset_files(dcfg: dict, root: Path) -> tuple[list[str], list[str]]:
    """Train / val scans of a protocol. data.dataset: semantickitti (default; sequences + strides) |
    nuscenes (official scene split, pcc.data.nuscenes; keyframes unless data.keyframes_only is false)."""
    ds = dcfg.get("dataset", "semantickitti")
    if ds == "semantickitti":
        train_files = lidar.semantickitti_files(root, resolve_seqs(dcfg["train_seqs"]), int(dcfg.get("train_stride", 1)))
        val_files = lidar.semantickitti_files(root, resolve_seqs(dcfg["val_seqs"]), int(dcfg.get("val_stride", 10)))
    elif ds == "nuscenes":
        from pcc.data import nuscenes
        kf = bool(dcfg.get("keyframes_only", True))
        train_files = nuscenes.split_files(root, dcfg.get("train_split", "train"), kf, int(dcfg.get("train_stride", 1)))
        val_files = nuscenes.split_files(root, dcfg.get("val_split", "val"), True, int(dcfg.get("val_stride", 10)))
    else:
        raise ValueError(f"unknown dataset {ds!r}")
    return train_files, val_files[: int(dcfg.get("val_max_frames", len(val_files)))]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_boe_centers(files: list[str], K: int, device: str, posq: float = 4, seed: int = 0,
                        grouping: str = "nibble") -> np.ndarray:
    hists = []
    for f in files:
        bxyz = frame_bxyz(f, posq, prequantized=False, device=device)
        hists += [h.cpu().numpy() for _, h in level_histograms(bxyz, grouping=grouping)]
    return fit_centers(np.stack(hists), K=K, seed=seed)


def run_training(cfg: dict, use_wandb: bool = True) -> Path:
    exp = cfg["exp_id"]
    out_dir = REPO_ROOT / "outputs" / "runs" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    dcfg, tcfg, mcfg = cfg["data"], cfg["train"], cfg["model"]
    device = "cuda"
    seed_everything(int(cfg.get("seed", 0)))

    root = Path(dcfg["root"])
    root = root if root.is_absolute() else REPO_ROOT / root
    train_files, val_files = dataset_files(dcfg, root)
    if not train_files or not val_files:
        raise SystemExit(f"no data under {root}")
    posq = float(dcfg.get("posq", 4))

    model = build_model(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # ---- BoE centres (computed once per experiment, cached in the run directory)
    K = int(mcfg.get("K", 5))
    centers_path = out_dir / f"Centers_{K}.npy"
    bcfg = cfg.get("boe", {})
    src = bcfg.get("centers", "compute")
    init_from = cfg.get("init_from")  # "official:SemanticKITTI" | "official:Ford" | path to a state_dict
    has_boe = hasattr(model, "centers")  # ELiC has a Bag-of-Encoders; RENO does not
    if not has_boe:
        if init_from:
            raise NotImplementedError("init_from is only implemented for ELiC")
    elif init_from:
        # fine-tuning protocol (M6): start from trained ELiC weights (incl. BoE centres); context modules are
        # zero-initialised residuals, so the starting function is exactly the pretrained ELiC.
        from pcc.models.elic import load_official_checkpoint

        if init_from.startswith("official:"):
            path = REPO_ROOT / "third_party/ELiCv1/model" / init_from.split(":", 1)[1] / f"ELiCv1_K{K}.pt"
            load_official_checkpoint(model, str(path))
        else:
            sd = torch.load(REPO_ROOT / init_from if not Path(init_from).is_absolute() else init_from,
                            map_location=device)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if unexpected or [k for k in missing if ".ctx_s" not in k and ".split_q" not in k]:
                raise RuntimeError(f"init_from mismatch: missing={missing} unexpected={unexpected}")
            if any(".split_q" in k for k in missing):   # new split heads start as copies of the stage heads
                model.sync_split_heads()
        model.to(device)
        np.save(centers_path, model.centers.cpu().numpy())
        print(f"[train] initialised from {init_from}", flush=True)
    elif centers_path.exists():
        centers = np.load(centers_path)
    elif src == "compute":
        stride = int(bcfg.get("stride", 10))
        print(f"[boe] computing centres from {len(train_files[::stride])} frames", flush=True)
        centers = compute_boe_centers(train_files[::stride], K, device, posq=posq, seed=int(cfg.get("seed", 0)))
        np.save(centers_path, centers)
    else:
        centers = np.load(Path(src) if Path(src).is_absolute() else REPO_ROOT / src)
        np.save(centers_path, centers)
    if has_boe and not init_from:
        model.centers.copy_(torch.from_numpy(centers).to(device))
        model.copy_params_from_first()

    lr = float(tcfg.get("lr", 5e-4))
    # HB-30: separate learning rate for the context modules (parameters under a "ctx_*" submodule, i.e. the
    # GFA-3D / PE sites). ctx_lr_mult == 1 keeps the original single-group optimiser (bit-identical runs).
    ctx_lr_mult = float(tcfg.get("ctx_lr_mult", 1.0))
    if ctx_lr_mult != 1.0:
        ctx_ids = {id(p) for n, p in model.named_parameters() if any(c.startswith("ctx_") for c in n.split("."))}
        if not ctx_ids:
            raise ValueError("train.ctx_lr_mult set but the model has no ctx_* parameters")
        groups = [dict(params=[p for p in model.parameters() if id(p) not in ctx_ids], lr_mult=1.0),
                  dict(params=[p for p in model.parameters() if id(p) in ctx_ids], lr_mult=ctx_lr_mult)]
        opt = torch.optim.Adam(groups, lr=lr)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        print(f"[train] ctx_lr_mult {ctx_lr_mult}: {sum(p.numel() for p in groups[1]['params'])} ctx params",
              flush=True)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    amp = bool(tcfg.get("amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    max_steps = int(tcfg["max_steps"])
    decay_steps = [int(s) for s in tcfg.get("lr_decay_steps", [])]
    decay = float(tcfg.get("lr_decay", 0.1))

    step = 0
    ckpt_last = out_dir / "ckpt_last.pt"
    if ckpt_last.exists() and tcfg.get("resume", True):
        st = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, lr = st["step"] + 1, st["lr"]
        print(f"[train] resumed from step {st['step']}", flush=True)

    resolved = dict(cfg, n_params=n_params, n_train_files=len(train_files), n_val_files=len(val_files))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    run = init_wandb(exp, job_type="train", group=cfg.get("group"), tags=cfg.get("tags"),
                     notes=cfg.get("description"), config=resolved, enabled=use_wandb)

    # dedicated generator: identical data order and augmentation seeds for every variant of a protocol
    # (the global RNG is advanced differently by different model initialisations)
    # HB-46 multi-rate training: data.posq_train = list of quantisation steps, one drawn per step from a dedicated
    # generator (identical sequence for every variant); absent = upstream single-rate training at data.posq
    posq_train = [float(q) for q in dcfg.get("posq_train") or []]
    rate_rng = torch.Generator().manual_seed(int(cfg.get("seed", 0)) + 2)
    loader = DataLoader(lidar.LidarFrameDataset(train_files, posq=posq, augment=bool(dcfg.get("augment", True)),
                                                return_mm=bool(posq_train)),
                        batch_size=1, shuffle=True, num_workers=int(dcfg.get("num_workers", 6)),
                        collate_fn=lidar.collate_single, persistent_workers=True, prefetch_factor=4,
                        generator=torch.Generator().manual_seed(int(cfg.get("seed", 0))))
    # ANA-0010 / EXP-0140: the scan's sensor model (side information) for the cone prior
    sensor_fn = None
    if dcfg.get("sensor"):
        from pcc.lattice.data import sensor_for

        with_fire = str(dcfg.get("sensor")) == "fire"      # EXP-0147: also the nominal firing azimuths (ray prior)
        with_prev = bool(dcfg.get("prev_scan", False))      # HB-133: the previous scan and the relative pose
        sensor_fn = lambda path, rot=0.0: sensor_for(path, rot, with_fire, with_prev)  # noqa: E731
    log_every, val_every = int(tcfg.get("log_every", 100)), int(tcfg.get("val_every", 5000))
    ckpt_every = int(tcfg.get("ckpt_every", 5000))
    val_posq = [float(q) for q in cfg.get("val", {}).get("posq", [4, 16, 64])]

    def save(path: Path) -> None:
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        step=step, lr=lr, cfg=cfg, git=git_info()), path)

    def validate(tag: str) -> dict:
        t = time.time()
        df = estimate_rate(model, val_files, val_posq, device=device, sensor_fn=sensor_fn)
        sm = summarize(df)
        df.to_csv(out_dir / f"val_{tag}.csv", index=False)
        logs = {}
        for _, r in sm.iterrows():
            q = int(r["posq"])
            logs[f"val/bpp_posQ{q}"] = r["bpp"]
            for c in sm.columns:
                if c.startswith("bpp_b") and not math.isnan(r[c]):
                    logs[f"val_level_posQ{q}/{c}"] = r[c]
        logs["val/time_s"] = time.time() - t
        print(f"[val] step {step}: " + "  ".join(f"posQ{int(r['posq'])}={r['bpp']:.4f}" for _, r in sm.iterrows()),
              flush=True)
        return logs

    model.train()
    losses, t0, done = [], time.time(), step > max_steps
    torch.cuda.reset_peak_memory_stats()
    while not done:
        for batch in loader:
            if posq_train:
                step_posq = posq_train[int(torch.randint(len(posq_train), (1,), generator=rate_rng))]
                q = lidar.quantize_mm(batch["xyz_mm"].to(device, non_blocking=True), step_posq)
                bxyz = torch.cat([torch.zeros_like(q[:, :1]), q], dim=1)
            else:
                step_posq = posq
                bxyz = batch["bxyz"].to(device, non_blocking=True)
            def one_step():   # retried on the same batch after a CUDA OOM (pcc.engine.oom)
                kw = {} if sensor_fn is None else dict(sensor=sensor_fn(batch["path"], batch.get("rot", 0.0)))
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = model(bxyz, posq=step_posq, **kw)["bpp"]
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                return loss.item()

            losses.append(retry_on_oom(one_step, what=f"{cfg['exp_id']} step {step}"))

            if step % log_every == 0:
                dt = time.time() - t0
                logs = {"train/bpp": float(np.mean(losses)), "train/lr": lr,
                        "train/steps_per_s": len(losses) / max(dt, 1e-9),
                        "train/max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
                print(f"[train] step {step} bpp {logs['train/bpp']:.4f} lr {lr:.2e} "
                      f"{logs['train/steps_per_s']:.2f} it/s mem {logs['train/max_mem_gb']:.2f}GB", flush=True)
                if run is not None:
                    run.log(logs, step=step)
                losses, t0 = [], time.time()
            if step in decay_steps:  # same position as upstream: after the update of this step
                lr *= decay
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
                print(f"[train] lr decay at step {step} -> {lr:.2e}", flush=True)
            if step > 0 and step % val_every == 0 and step < max_steps:
                logs = validate(f"step{step:07d}")
                if run is not None:
                    run.log(logs, step=step)
            if step > 0 and step % ckpt_every == 0:
                save(ckpt_last)
            if step >= max_steps:
                done = True
                break
            step += 1

    save(ckpt_last)
    torch.save(model.state_dict(), out_dir / "model_final.pt")
    logs = validate("final")
    if run is not None:
        run.log(logs, step=step)
        for k, v in logs.items():
            run.summary[k] = v
        run.finish()
    (out_dir / "final_val.json").write_text(json.dumps(logs, indent=2))
    return out_dir
