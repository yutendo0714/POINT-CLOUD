#!/usr/bin/env bash
# HB-192 (2026-12-19): the tiled dev configurations without retraining with the emitter offsets (41 frames of 08, CPU):
# F2 on dev (0236, tiled intra) and F4 on dev (0237, tiled inter). Model estimate + the real encoder's steps.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
for r in EXP-0236 EXP-0237; do
  c=$(ls configs/lattice/${r}_*.yaml)
  python scripts/lattice/train_lattice.py $c --eval-only --no-wandb --device cpu --eval-tag hoff2 \
    --set model.h_off=0.026 data.val_stride=100
  python scripts/analysis/hoff_steps_table.py --run $r --stride 100 --tag hoff2
done
