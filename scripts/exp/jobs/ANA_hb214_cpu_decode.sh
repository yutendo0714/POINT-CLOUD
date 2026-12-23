#!/usr/bin/env bash
# HB-214 / EXP-0283-0284 doc (report only): does width 1024 slow the CPU-only decoder? The per-step trunk cost depends on
# the points per step, so both models decode with F2's tiles (8 sectors x 8 bands; the rate of these untrained tiles is
# not used, only the time): EXP-0254 (512) and EXP-0282 (1024), 08/002000, posQ 16, CPU only, 1 thread, order A B B A
# (the CPU is shared with the queue's training and my fine-tune; nice 19).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
KWT='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
OUT=outputs/runs/ANA-HB214/cpu
mkdir -p $OUT
i=0
for r in EXP-0254 EXP-0282 EXP-0282 EXP-0254; do
  i=$((i + 1))
  date
  PCC_VEC_WINDOWS=1 nice -n 19 python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --kw "$KWT" \
    --free --warmup 0 --repeat 2 --profile 0 --device cpu --out $OUT/dec_${i}_${r}_s8g8.json
done
date
