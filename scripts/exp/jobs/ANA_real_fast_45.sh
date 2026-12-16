#!/usr/bin/env bash
# Final confirmation, real bitstreams of the speed configurations F2 (0228) and F4 (0229) on the 45 test frames
# (11-21 every 500th) at the five rates, every frame decoded and compared, on the GPU path (alone on the GPU; decode
# with the device type it was encoded with). With the side_scales fix (2026-12-17).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
for r in EXP-0228 EXP-0229; do
  env OMP_NUM_THREADS=1 python scripts/lattice/real_codec.py --run $r --seqs 11 12 13 14 15 16 17 18 19 20 21 \
    --stride 500 --frames 10 --posq 4 8 16 32 64 --lead 6 --device cuda --out outputs/runs/$r/real45_gpu.json
done
