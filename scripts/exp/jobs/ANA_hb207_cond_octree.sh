#!/usr/bin/env bash
# HB-207 first pass (2026-12-20, GPU, dev only): the chain-rule bound of coding the hybrid's octree part given the
# lattice part's voxels - AnyPcc + cone (0202) on the whole frame, the lattice part alone and the octree part alone,
# 08 every 80th scan (51 frames), posQ 32 / 64, splits 16-40 (ANA-0025, the hypothesis bank HB-207). A queue job after
# the final round (the queue's GPU slots).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
python scripts/analysis/hb207_conditional_octree.py --every 4 --posq 32 64 --splits 16 24 28 32 40
