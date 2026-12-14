#!/usr/bin/env bash
# GPU path of the per-step cost (2026-12-14, ANA-0022 section 5.6 item 4): the same dev frame as step_cost_sweep.sh
# (08 / 002000, posQ 16) decoded on the GPU (context, trunk and mixture on the device; the coder on the CPU) with the
# tilings sectors 8 / + 4 bands / + 8 bands, for the light (0195) and the final-type (0192) model. Runs from the GPU
# queue between two trainings with an ID ending in "-lat", so that no training shares the GPU while it is timed.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
OUT=outputs/runs/ANA-0022/stepcost_gpu
mkdir -p $OUT
run() {
  local run=$1 tag=$2; shift 2
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/lattice/real_codec.py --run $run --seqs 08 --frames 1 \
    --offset 2000 --posq 16 --lead 6 --device cuda "$@" --out $OUT/${run}_${tag}.json
}
for run in EXP-0195 EXP-0192; do
  run $run s8 --sectors 8
  run $run s8b4 --sectors 8 --bands 16 32 48
  run $run s8b8 --sectors 8 --bands 8 16 24 32 40 48 56
  run $run s16b8 --sectors 16 --bands 8 16 24 32 40 48 56
done
