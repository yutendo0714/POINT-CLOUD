#!/usr/bin/env bash
# Per-step cost of the lattice codec (ANA-0022 section 5.6 item 4, 2026-12-14): one dev frame (08), posQ 16, CPU 1 thread,
# the same model decoded with different tilings (sectors x laser bands) - the points are the same, the sequential steps
# differ, so the time regressed on the steps splits the per-step cost from the rest. Run when the CPU is quiet.
#   scripts/tmux/launch.sh pcc-ana-stepcost outputs/logs/analysis/stepcost_$(date +%Y%m%d_%H%M%S).log bash scripts/analysis/step_cost_sweep.sh
cd /workspace/POINT-CLOUD
source env/activate.sh
OUT=outputs/runs/ANA-0022/stepcost
mkdir -p $OUT
run() {   # run tag args...
  local run=$1 tag=$2; shift 2
  nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python scripts/lattice/real_codec.py --run $run \
    --seqs 08 --frames 1 --offset 2000 --posq 16 --lead 6 "$@" --out $OUT/${run}_${tag}.json
}
for run in EXP-0195 EXP-0192; do
  run $run s8 --sectors 8
  run $run s16 --sectors 16
  run $run s32 --sectors 32
  run $run s8b4 --sectors 8 --bands 16 32 48
  run $run s8b8 --sectors 8 --bands 8 16 24 32 40 48 56
done
