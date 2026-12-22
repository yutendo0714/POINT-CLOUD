#!/usr/bin/env bash
# Decode-only GPU times of the speed configurations with the vectorised window placement (codec.VEC_WINDOWS, 2026-12-22:
# byte-identical streams; the window placement was ~45% of the decode in ANA-DECPROF2), alone on the GPU (queue "-lat"
# job): the same frames and options as ANA-DECPROF2 (08 / 002000 and one non-first scan of each of six test sequences,
# posQ 16, the final real bytes' kw and the encoder's choices), so the two runs compare directly. 08 / 002000 also with
# the loop (VEC_WINDOWS=0) in this run, for the speed-up on the same GPU state. Waits for my GPU jobs pcc-exp-0267 and
# pcc-ana-verify1222 (added 2026-12-22 15:30, ANA-0029) and pcc-ana-f4dev (18:30) so that the GPU is not shared.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
# (22:40) and for the short GPU checks of my chain pcc-ana-chain0280 (its flag file; its fine-tunings wait for this job)
while tmux has-session -t '=pcc-exp-0267' 2>/dev/null || tmux has-session -t '=pcc-ana-verify1222' 2>/dev/null \
  || tmux has-session -t '=pcc-ana-f4dev' 2>/dev/null \
  || { tmux has-session -t '=pcc-ana-chain0280' 2>/dev/null && [ ! -f outputs/runs/ANA-0029/chain0280_short_done.flag ]; }; do
  sleep 60; done
date
KW='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}'
for r in EXP-0258 EXP-0260; do
  PCC_VEC_WINDOWS=0 python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --kw "$KW" --free \
    --warmup 1 --repeat 2 --profile 0 --out outputs/runs/ANA-0024/prof3_decode_${r}_loop.json
  PCC_VEC_WINDOWS=1 python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --kw "$KW" --free \
    --warmup 1 --repeat 3 --out outputs/runs/ANA-0024/prof3_decode_${r}.prof
  for s in 11 13 15 17 19 21; do
    fr=000500
    [ -f data/semantickitti/sequences/$s/velodyne/$fr.bin ] || fr=000250
    PCC_VEC_WINDOWS=1 python scripts/analysis/profile_decode.py --run $r --frame $s/$fr --posq 16 --kw "$KW" --free \
      --warmup 1 --repeat 2 --profile 0 --out outputs/runs/ANA-0024/prof3_decode_${r}_${s}.json
  done
done
date
