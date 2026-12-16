#!/usr/bin/env bash
# The 5 frames of the 45-frame F1 real-bitstream check whose cone codes were clipped before the side_scales fix
# (2026-12-17): 21 / 000500 .. 002500, all five rates, re-coded with the fixed codec (4 processes).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
P="nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/lattice/real_codec.py --run EXP-0192 --seqs 21 --frames 1"
$P --offset 500 --posq 4 8 16 32 64 --out outputs/runs/EXP-0192/real45fix_500.json &
$P --offset 1000 --posq 4 8 16 32 64 --out outputs/runs/EXP-0192/real45fix_1000.json &
$P --offset 1500 --posq 4 8 16 32 64 --out outputs/runs/EXP-0192/real45fix_1500.json &
$P --offset 2000 --posq 4 8 16 32 64 --out outputs/runs/EXP-0192/real45fix_2000.json &
wait
$P --offset 2500 --posq 4 8 16 32 64 --out outputs/runs/EXP-0192/real45fix_2500.json
