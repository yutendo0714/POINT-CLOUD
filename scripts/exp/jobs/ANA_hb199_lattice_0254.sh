#!/usr/bin/env bash
# HB-199 (pre-registered, ANA-0024 4.22): once EXP-0254 has its final checkpoint and dev evaluation, the per-laser bits
# of 0254 on 08 every 20th (CPU), then the hybrid table (criterion 1) and the per-frame choice of L (best_L_*.json).
# Whether 0254 is the decided dev model is decided separately (EXP-0254-0256_dev_joint.md); this only precomputes.
set -e
cd /workspace/POINT-CLOUD
while [ ! -f outputs/runs/EXP-0254/eval_final.json ] || [ ! -f outputs/runs/EXP-0254/ckpt_final.pt ]; do sleep 60; done
sleep 30
source env/activate.sh
export OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=
date
nice -n 19 python scripts/analysis/laser_split_hybrid.py lattice --run EXP-0254 \
  --config EXP-0254_lattice_dev_messages_h_off.yaml --stride 20 --posq 16 32 64
nice -n 19 python scripts/analysis/laser_split_hybrid.py table --run EXP-0254 --stride 20
date
