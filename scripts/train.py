"""Train a model from a YAML config.

  source env/activate.sh
  scripts/tmux/launch.sh pcc-<exp> outputs/logs/exp/<EXP-ID>.log python scripts/train.py configs/experiments/<EXP>.yaml
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pcc.engine.train import run_training  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.max_steps=100 exp_id=TEST")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for kv in args.set:  # dotted-key overrides for quick tests
        key, val = kv.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    run_training(cfg, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()
