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

from pcc.engine.train import run_training  # noqa: E402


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
    # GPU hold: while outputs/queue/hold exists, a starting run waits (frees a GPU slot for an evaluation
    # without interrupting trainings that are already running). The run itself is unchanged.
    hold = ROOT / "outputs" / "queue" / "hold"
    if hold.exists():
        import time
        print(f"[train] {cfg.get('exp_id')} waiting: {hold} exists ({time.strftime('%F %T')})", flush=True)
        while hold.exists():
            time.sleep(30)
        print(f"[train] {cfg.get('exp_id')} hold released ({time.strftime('%F %T')})", flush=True)
    for kv in args.set:
        key, val = kv.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    run_training(cfg, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()
