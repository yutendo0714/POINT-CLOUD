#!/usr/bin/env bash
# HB-200 dev decision inputs (pre-registered, ANA-0024 4.23, 23:25): once the per-sector octree (204 frames), the 0254
# per-(laser, bin) bits and HB-199's real-stream runs (GPU; at most 2 GPU jobs) are done: the DP choice (16 sectors,
# lambda 45, the octree framing 300 bytes) and its exact recomputation on the actual subsets, posQ 32 / 64.
set -e
cd /workspace/POINT-CLOUD
for st in outputs/logs/analysis/hb200_sec_octree204_20261219_232108.status \
          outputs/logs/analysis/hb200_sec_lattice204_0254_20261219_232152.status \
          outputs/logs/analysis/hb199_real_0254_20261219_232115.status; do
  while [ ! -f "$st" ]; do sleep 60; done
done
source env/activate.sh
export OMP_NUM_THREADS=3
date
CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/analysis/laser_split_sectors.py table --run EXP-0254 --stride 20 \
  --lam 45 --oct-framing 300 --tag _lam45_fr300
nice -n 19 python scripts/analysis/laser_split_sectors.py exact --run EXP-0254 \
  --config EXP-0254_lattice_dev_messages_h_off.yaml --stride 20 --posq 32 64 --n-sec 1 16 --lam 45 --oct-framing 300 \
  --tag _lam45_fr300
date
