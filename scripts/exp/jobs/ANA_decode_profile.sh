#!/usr/bin/env bash
# ANA-0024 (the 2026-12-17 review section 4): decode-only profiles on the GPU path, alone on the GPU (queue "-lat" job):
# F2 (0228) and F4 (0229) on the dev frame 08 / 002000 at posQ 16 (the frame of the earlier timings).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
for r in EXP-0228 EXP-0229; do
  python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --out outputs/runs/ANA-0024/prof_decode_${r}.prof
done
