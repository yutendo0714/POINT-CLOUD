#!/usr/bin/env bash
# EXP-0169 eval-only (2026-12-09): the final checkpoint on the 2,045 test frames with the streaming evaluation (per-frame
# bits, range / lateral split -> eval_final.json). The training run's own final evaluation was stopped (it held all
# frames in RAM: 29.6 GB); its first evaluation (bits per rate) is in history.json and wandb.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/lattice/train_lattice.py configs/lattice/EXP-0169_lattice_test_protocol.yaml --eval-only
