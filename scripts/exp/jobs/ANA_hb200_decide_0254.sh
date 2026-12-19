#!/usr/bin/env bash
# HB-200 dev decision inputs (pre-registered, ANA-0024 4.23, 2026-12-19 23:25). At most 2 GPU jobs (the queue's training
# + one of mine):
#   1. after the per-sector octree (204 frames, GPU): the 0254 per-(laser, bin) lattice bits on the GPU (as the
#      trainer's evaluation; a few minutes),
#   2. after HB-199's real-stream runs (GPU): the DP choice (16 sectors, lambda 45, the octree framing 300 bytes) and
#      its exact recomputation on the actual subsets (the lattice part's context and model on the GPU), posQ 32 / 64.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
while [ ! -f outputs/logs/analysis/hb200_sec_octree204_20261219_232108.status ]; do sleep 30; done
date
nice -n 19 python scripts/analysis/laser_split_sectors.py lattice --run EXP-0254 \
  --config EXP-0254_lattice_dev_messages_h_off.yaml --stride 20 --posq 16 32 64 --device cuda
date
while [ ! -f outputs/runs/ANA-HB199/best_L_EXP-0254_s20.json ]; do sleep 60; done
while ! ls outputs/logs/analysis/hb199_real_0254_20261219_232115.status >/dev/null 2>&1; do sleep 60; done
CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/analysis/laser_split_sectors.py table --run EXP-0254 --stride 20 \
  --lam 45 --oct-framing 300 --tag _lam45_fr300
nice -n 19 python scripts/analysis/laser_split_sectors.py exact --run EXP-0254 \
  --config EXP-0254_lattice_dev_messages_h_off.yaml --stride 20 --posq 32 64 --n-sec 1 16 --lam 45 --oct-framing 300 \
  --tag _lam45_fr300 --device cuda
date
