#!/usr/bin/env bash
# HB-214 / EXP-0282 (2026-12-23 14h): the per-point breakdown again with decodable groups (the message of the laser's
# previous return, its agreement with the row above, the roughness of the laser's chain - from 0254's context) and
# symmetric difficulty deciles, to answer the pre-registered reading's question (can a decoder tell apart the points
# where the capacity gain sits). CPU, 2 threads, nice 19, next to the queue's training and my fine-tune. Diagnostic only.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for r in EXP-0254 EXP-0282; do
  date
  nice -n 19 python scripts/analysis/pair_point_bits.py dump --run $r --device cpu --posq 4 16 64 --stride 200 \
    --out outputs/runs/ANA-HB214/ppd_${r#EXP-}.npz
done
python scripts/analysis/pair_point_bits.py compare outputs/runs/ANA-HB214/ppd_0254.npz outputs/runs/ANA-HB214/ppd_0282.npz \
  --out outputs/runs/ANA-HB214/pair_point_bits_decodable.json
date
