#!/usr/bin/env bash
# HB-199 criterion 3 (pre-registered, ANA-0024 4.22; the procedure note of 22:36): once the 0254 per-laser table has
# written the per-frame choice of L, the real hybrid streams of 0254 on 08 frames 000000 / 001400 / 002800 x posQ 32 / 64
# (the best split with both parts where the choice is L = 0 / 64):
#   1. without the encoder's choices (the band check: lossless, real / estimate per part),
#   2. with them (the finals' setting) and the current system's real bytes on the same frames (lattice alone, octree
#      alone) - information for the decision, not a criterion.
set -e
cd /workspace/POINT-CLOUD
while [ ! -f outputs/runs/ANA-HB199/best_L_EXP-0254_s20.json ]; do sleep 60; done
# at most 2 GPU jobs (the queue's training + one): wait for HB-200's per-sector octree run on the GPU
while [ ! -f outputs/logs/analysis/hb200_sec_octree204_20261219_232108.status ]; do sleep 60; done
source env/activate.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
date
nice -n 19 python scripts/lattice/hybrid_codec.py --run EXP-0254 --frames 000000 001400 002800 --posq 32 64 \
  --L-from outputs/runs/ANA-HB199/best_L_EXP-0254_s20.json --interior \
  --out outputs/runs/ANA-HB199/real_hybrid_0254_nofree.json
date
nice -n 19 python scripts/lattice/hybrid_codec.py --run EXP-0254 --frames 000000 001400 002800 --posq 32 64 \
  --L-from outputs/runs/ANA-HB199/best_L_EXP-0254_s20.json --interior --free --baselines \
  --out outputs/runs/ANA-HB199/real_hybrid_0254_free.json
date
