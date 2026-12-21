#!/usr/bin/env bash
# Decode-only GPU times of the speed configurations, alone on the GPU (queue "-lat" job), on the frame of the earlier
# timings (08 / 002000, posQ 16), and on the 45 test frames' first frames per sequence (posQ 16) for a mean.
# (2026-12-21: the round-1219 speed finals 0239 / 0240 were never trained - the round 1220 replaced them; profiled are
# the round-1220 speed finals F2''' 0258 and F4''' 0260 - messages + emitter offsets on top of 0239 / 0240's form.)
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
for r in EXP-0258 EXP-0260; do
  python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --out outputs/runs/ANA-0024/prof_decode_${r}.prof
  for s in 11 13 15 17 19 21; do
    python scripts/analysis/profile_decode.py --run $r --frame $s/000500 --posq 16 --repeat 1 \
      --out outputs/runs/ANA-0024/prof_decode_${r}_${s}.prof
  done
done
