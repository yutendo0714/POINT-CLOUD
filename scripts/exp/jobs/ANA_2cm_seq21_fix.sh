#!/usr/bin/env bash
# The 2 cm condition on the 45 test frames was measured before the side_scales fix (2026-12-17): its sequence-21
# frames (21 / 000000 .. 002500, every 500th) are re-coded with the fixed codec (0206, ray mode, all decoded), to
# replace those rows of verify_ray45_0206_16.json in the 45-frame mean.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
P="nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/analysis/spindle_protocol.py --run EXP-0206 --seqs 21 --stride 500 --posq 16 --skip-est --roundtrip 1000 --device cpu --ray-tau 0.02"
$P --part 0/2 --out outputs/runs/HB-122/verify_ray45_0206_21fix_p0.json &
$P --part 1/2 --out outputs/runs/HB-122/verify_ray45_0206_21fix_p1.json &
wait
