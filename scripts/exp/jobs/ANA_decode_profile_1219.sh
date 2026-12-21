#!/usr/bin/env bash
# Decode-only GPU times of the speed configurations, alone on the GPU (queue "-lat" job), on the frame of the earlier
# timings (08 / 002000, posQ 16), and on one non-first scan of each of six test sequences (posQ 16) for a mean.
# (2026-12-21: the round-1219 speed finals 0239 / 0240 were never trained - the round 1220 replaced them; profiled are
# the round-1220 speed finals F2''' 0258 and F4''' 0260. Fixes from the review of 2026-12-21 (ANA-0026, section 4.3):
# sequence 17 has 491 scans (no 000500: its 000250 instead); the times come from decodes after a warm-up with the
# profiler off, the function profile is one more decode; the streams are encoded as the final real bytes (the encoder's
# choices, lat_edge, the compact header). Waits for my GPU job pcc-exp-hb207 so that the GPU is not shared.)
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
while tmux has-session -t '=pcc-exp-hb207' 2>/dev/null; do sleep 60; done
KW='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}'
for r in EXP-0258 EXP-0260; do
  python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --kw "$KW" --free --warmup 1 --repeat 3 \
    --out outputs/runs/ANA-0024/prof_decode_${r}.prof
  for s in 11 13 15 17 19 21; do
    fr=000500
    [ -f data/semantickitti/sequences/$s/velodyne/$fr.bin ] || fr=000250
    python scripts/analysis/profile_decode.py --run $r --frame $s/$fr --posq 16 --kw "$KW" --free --warmup 1 --repeat 2 \
      --profile 0 --out outputs/runs/ANA-0024/prof_decode_${r}_${s}.json
  done
done
date
