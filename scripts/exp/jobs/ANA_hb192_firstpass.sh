#!/usr/bin/env bash
# HB-192 first pass (2026-12-19): 0238 without retraining with the lasers' horizontal emitter offsets (+-2.6 cm,
# chosen by the step cost on 00), on 08 every 100th (41 frames), CPU. The model's estimate + the real encoder's steps.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
python scripts/lattice/train_lattice.py configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml --eval-only --no-wandb \
  --device cpu --eval-tag hoff2 --set model.h_off=0.026 data.val_stride=100
python scripts/analysis/hoff_steps_table.py --stride 100 --tag hoff2
