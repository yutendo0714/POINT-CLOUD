#!/usr/bin/env bash
# The rest of ANA_gpu_time_final.sh after the GPU-path fix for the inter models (2026-12-17): F4 0229, F1 0192, F3' 0227
# (0228 ran before the failure), and the real bitstreams of F4 on the 45 test frames (GPU path).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
OUT=outputs/runs/ANA-0022/gputime_final
for r in EXP-0229 EXP-0192 EXP-0227; do
  env OMP_NUM_THREADS=1 python scripts/lattice/real_codec.py --run $r --seqs 08 --frames 1 --offset 2000 --posq 16 \
    --lead 6 --device cuda --out $OUT/$r.json
done
env OMP_NUM_THREADS=1 python scripts/lattice/real_codec.py --run EXP-0229 --seqs 11 12 13 14 15 16 17 18 19 20 21 \
  --stride 500 --frames 10 --posq 4 8 16 32 64 --lead 6 --device cuda --out outputs/runs/EXP-0229/real45_gpu.json
