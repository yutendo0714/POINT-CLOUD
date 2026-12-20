#!/usr/bin/env bash
# (2026-12-20 18:00) ANA_hyb2_gpu_1220.sh run now: the final round's hybrid job (ANA_hybrid_1220.sh) stopped at 13:23
# (laser_split_sectors.py table on test frames with K < 64, fixed) and is relaunched after this job (one GPU job of
# mine next to the queue's training):
#   1. HB-205 / HB-206: the octree parts' real bytes of every variant's split (dev, 51 frames x 2 rates);
#   2. HB-207's chain-rule bound (the octree part given the lattice part's voxels, ANA-0025).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
date
nice -n 19 python scripts/lattice/hybrid2_codec.py octree --resume
date
nice -n 19 python scripts/analysis/hb207_conditional_octree.py --every 4 --posq 32 64 --splits 16 24 28 32 40
date
