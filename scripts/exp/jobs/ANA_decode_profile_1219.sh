#!/usr/bin/env bash
# Decode-only GPU times of the new speed configurations F2'' (0239) and F4'' (0240; rows-above windows by decoded
# azimuths, +4% wavefront steps in the simulation), alone on the GPU (queue "-lat" job), on the frame of the earlier
# timings (08 / 002000, posQ 16), and on the 45 test frames' first frames per sequence (posQ 16) for a mean.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
for r in EXP-0239 EXP-0240; do
  python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --out outputs/runs/ANA-0024/prof_decode_${r}.prof
  for s in 11 13 15 17 19 21; do
    python scripts/analysis/profile_decode.py --run $r --frame $s/000500 --posq 16 --repeat 1 \
      --out outputs/runs/ANA-0024/prof_decode_${r}_${s}.prof
  done
done
