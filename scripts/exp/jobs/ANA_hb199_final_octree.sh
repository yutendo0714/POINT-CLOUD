#!/usr/bin/env bash
# HB-199 in the final round (ANA-0024 4.22, the procedure of 2026-12-20 01:05): the octree part's estimates on the final
# tables' frames (test 413, KITTI-360 828) for every split L, posQ 32 / 64, with the per-node bits by azimuth bin (the
# same run serves HB-200): 0202 for the intra configurations, 0203 with the previous scan for the inter ones.
# Final confirmation data (ADR-0018): computed for the final tables only, not looked at before them.
# On the GPU after HB-200's dev decision inputs (at most 2 GPU jobs: the queue's training + one of mine).
set -e
cd /workspace/POINT-CLOUD
while ! ls outputs/logs/analysis/hb200_decide_0254_20261220_000501.status >/dev/null 2>&1; do sleep 60; done
source env/activate.sh
export OMP_NUM_THREADS=3
for ds in test kitti360; do
  date; echo "== 0202 $ds"
  nice -n 19 python scripts/analysis/laser_split_sectors.py octree --dataset $ds --posq 32 64 \
    --weights outputs/runs/EXP-0202/model_final.pt
done
for ds in test kitti360; do
  date; echo "== 0203 $ds"
  nice -n 19 python scripts/analysis/laser_split_sectors.py octree --dataset $ds --posq 32 64 \
    --weights outputs/runs/EXP-0203/model_final.pt --prev both
done
date
