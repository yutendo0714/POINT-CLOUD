#!/usr/bin/env bash
# Final confirmation, real bitstreams of F1 (EXP-0192, the intra rate configuration, no sectors) on the 45 test frames
# (11-21 every 500th) at the five rates, every frame decoded from its bitstream and compared (ANA-0022 6). CPU, 4
# processes. The per-frame estimates of the same frames come from the model (real_codec prints both).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
P="nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/lattice/real_codec.py --run EXP-0192 --stride 500 --frames 10 --posq 4 8 16 32 64"
$P --seqs 11 12 13 --out outputs/runs/EXP-0192/real45_a.json &
$P --seqs 14 15 16 --out outputs/runs/EXP-0192/real45_b.json &
$P --seqs 17 18 --out outputs/runs/EXP-0192/real45_c.json &
$P --seqs 19 20 21 --out outputs/runs/EXP-0192/real45_d.json &
wait
