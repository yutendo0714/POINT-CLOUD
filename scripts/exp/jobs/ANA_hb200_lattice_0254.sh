#!/usr/bin/env bash
# HB-200 (ANA-0024 4.23): after HB-199's per-laser run of EXP-0254 (CPU), the per-(laser, azimuth bin) bits of 0254 on
# 08 every 20th (CPU) for the per-sector split. Sequential with the other CPU jobs (8 cores; the queue trains on the GPU).
set -e
cd /workspace/POINT-CLOUD
while [ ! -f outputs/logs/analysis/hb199_lattice204_0254_20261219_223152.status ]; do sleep 60; done
source env/activate.sh
export OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=
date
nice -n 19 python scripts/analysis/laser_split_sectors.py lattice --run EXP-0254 \
  --config EXP-0254_lattice_dev_messages_h_off.yaml --stride 20 --posq 16 32 64
date
