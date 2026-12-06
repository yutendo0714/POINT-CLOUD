"""Train a model from a YAML config.

  source env/activate.sh
  scripts/tmux/launch.sh pcc-<exp> outputs/logs/exp/<EXP-ID>.log python scripts/train.py configs/experiments/<EXP>.yaml

Configs may inherit: `base: configs/experiments/_dev_base.yaml` (deep-merged, the child wins).
Quick overrides: --set train.max_steps=100 exp_id=TEST
"""
import argparse
import os
import sys
from pathlib import Path

# Several trainings share one 16 GB GPU: expandable segments keep the caching allocator from reserving
# far more than it uses (fragmentation). Must be set before torch initialises CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# pcc.engine.train is imported in main() after the skip / hold checks: importing torchsparse initialises CUDA
# (a GPU context of a few hundred MB), which a run waiting for a hold must not hold on to.


def deep_merge(base: dict, child: dict) -> dict:
    out = dict(base)
    for k, v in child.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if "base" in cfg:
        base_path = Path(cfg.pop("base"))
        base_path = base_path if base_path.is_absolute() else ROOT / base_path
        cfg = deep_merge(load_config(str(base_path)), cfg)
    return cfg


def claim_reservation(exp_id: str):
    """Claim one unclaimed outputs/queue/reserve/<name> (atomic rename); returns the claimed path or None."""
    res = ROOT / "outputs" / "queue" / "reserve"
    for f in sorted(res.glob("*")) if res.exists() else []:
        if ".claimed-" in f.name:
            continue
        target = f.with_name(f"{f.name}.claimed-{exp_id}")
        try:
            os.rename(f, target)
            return target
        except FileNotFoundError:   # another run claimed it first
            continue
    return None


def wait_for_free_gpu_memory(cfg: dict) -> None:
    """Start only when train.min_free_mb (default 4000) MiB of GPU memory are free. Three trainings share the GPU;
    on 2026-11-25 four runs started next to two heavy ones and died at steps 700-1000. Peaks later in a run are
    covered by the out-of-memory retry (pcc.engine.oom). Queried with nvidia-smi: no CUDA context while waiting."""
    import subprocess
    import time

    if os.environ.get("PCC_IGNORE_HOLD") == "1":
        return
    need = int(cfg.get("train", {}).get("min_free_mb", 4000))
    t0 = last = time.time()
    while True:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, check=True).stdout.split()
            free = int(out[0])
        except Exception as e:   # no nvidia-smi: do not block
            print(f"[train] free-memory check skipped ({e})", flush=True)
            return
        if free >= need:
            if time.time() - t0 > 1:
                print(f"[train] {cfg.get('exp_id')}: {free} MiB free after {(time.time() - t0) / 60:.0f} min", flush=True)
            return
        if time.time() - last > 600 or last == t0:
            print(f"[train] {cfg.get('exp_id')} waiting for {need} MiB free GPU memory (now {free}; "
                  f"{time.strftime('%F %T')})", flush=True)
            last = time.time()
        time.sleep(60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.max_steps=100 exp_id=TEST")
    args = ap.parse_args()
    cfg = load_config(args.config)
    # Deferred runs: a queued experiment is skipped while outputs/queue/skip/<exp_id> exists
    # (lets running tmux queues pass over it; a later queue re-runs it after removing the marker).
    skip = ROOT / "outputs" / "queue" / "skip" / str(cfg.get("exp_id"))
    if skip.exists():
        print(f"[train] {cfg.get('exp_id')} deferred ({skip} exists) - skipping", flush=True)
        return
    # GPU slot reservation (one slot per evaluation, the running trainings are never interrupted):
    # an evaluation that needs a GPU slot creates outputs/queue/reserve/<name>. The first run that starts claims
    # it (atomic rename to <name>.claimed-<exp_id>) and waits until the evaluation deletes the claimed file;
    # later runs start normally. (The former global hold - outputs/queue/hold, holds/* - blocked every starting
    # run and could idle several slots; new runs no longer honour it.) PCC_IGNORE_HOLD=1: manual tests.
    if os.environ.get("PCC_IGNORE_HOLD") != "1":
        claimed = claim_reservation(str(cfg.get("exp_id")))
        if claimed is not None:
            import time
            print(f"[train] {cfg.get('exp_id')} gave its GPU slot to {claimed.name.split('.claimed-')[0]} "
                  f"({time.strftime('%F %T')}); waiting", flush=True)
            while claimed.exists():
                time.sleep(30)
            print(f"[train] {cfg.get('exp_id')} slot returned ({time.strftime('%F %T')})", flush=True)
    for kv in args.set:
        key, val = kv.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    wait_for_free_gpu_memory(cfg)
    if cfg.get("task", "codec") == "offset":   # post-decoding offset networks (HB-33)
        from pcc.engine.train_offset import run_offset_training
        run_offset_training(cfg, use_wandb=not args.no_wandb)
        return
    if cfg.get("task", "codec") == "transform":   # PCGCv2-type transform coding (HB-26, GLIC-faithful)
        from pcc.engine.train_transform import run_transform_training
        run_transform_training(cfg, use_wandb=not args.no_wandb)
        return
    from pcc.engine.train import run_training
    run_training(cfg, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()
