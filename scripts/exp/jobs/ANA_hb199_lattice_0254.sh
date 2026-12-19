#!/usr/bin/env bash
# HB-199 (pre-registered, ANA-0024 4.22): the per-laser bits of EXP-0254 on 08 every 20th - on the GPU once the
# per-sector octree run is done (at most 2 GPU jobs: the queue's training + one of mine) - then the hybrid table
# (criterion 1, with and without the octree framing) and the per-frame choice of L (best_L_*.json).
set -e
cd /workspace/POINT-CLOUD
while [ ! -f outputs/runs/EXP-0254/eval_final.json ] || [ ! -f outputs/runs/EXP-0254/ckpt_final.pt ]; do sleep 60; done
while [ ! -f outputs/logs/analysis/hb200_sec_octree204_20261219_232108.status ]; do sleep 30; done
source env/activate.sh
export OMP_NUM_THREADS=3
date
nice -n 19 python scripts/analysis/laser_split_hybrid.py lattice --run EXP-0254 \
  --config EXP-0254_lattice_dev_messages_h_off.yaml --stride 20 --posq 16 32 64 --device cuda
CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/analysis/laser_split_hybrid.py table --run EXP-0254 --stride 20
date
