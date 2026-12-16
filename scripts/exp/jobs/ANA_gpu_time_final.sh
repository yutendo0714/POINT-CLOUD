#!/usr/bin/env bash
# Decode times of the final configurations on the GPU (alone on it; ANA-0022 6): one dev frame (08 / 002000, the frame
# of the earlier step-cost runs), posQ 16, real coder on the GPU path. F1 0192 and F3' 0227 without tiles (sequential
# steps ~3,000 / lead 18), F2 0228 / F4 0229 with their sectors 8 + 8 bands and the geometric surprise.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
OUT=outputs/runs/ANA-0022/gputime_final
mkdir -p $OUT
for r in EXP-0228 EXP-0229 EXP-0192 EXP-0227; do
  env OMP_NUM_THREADS=1 python scripts/lattice/real_codec.py --run $r --seqs 08 --frames 1 --offset 2000 --posq 16 \
    --lead 6 --device cuda --out $OUT/$r.json
done
