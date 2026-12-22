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
# (12-23 0:30) and for my pcc-ana-hyb2dev, which stops by itself when the queue's EXP-0266 ends
while tmux has-session -t '=pcc-exp-0267' 2>/dev/null || tmux has-session -t '=pcc-ana-verify1222' 2>/dev/null \
  || tmux has-session -t '=pcc-ana-f4dev' 2>/dev/null \
  || { tmux has-session -t '=pcc-ana-chain0280' 2>/dev/null && [ ! -f outputs/runs/ANA-0029/chain0280_short_done.flag ]; } \
  || tmux has-session -t '=pcc-ana-hyb2dev' 2>/dev/null; do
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

# (2026-12-22 23:55) throughput: P decoding processes at once on the GPU alone (one frame each, OMP 1 each; a step's time
# is mostly Python on the CPU, 8 cores), F2's 0258 at posQ 16 on 08 every 500th frame - each process's decode times under
# contention give the throughput (sum of 1 / median); the latency is the single-process time above. Times only, no
# selection.
mkdir -p outputs/runs/ANA-0024/prof3_par
for P in 2 4 8; do
  pids=()
  for i in $(seq 1 $P); do
    fr=$(printf "%06d" $((i * 500)))
    PCC_VEC_WINDOWS=1 python scripts/analysis/profile_decode.py --run EXP-0258 --frame 08/$fr --posq 16 --kw "$KW" --free \
      --warmup 1 --repeat 3 --profile 0 --out outputs/runs/ANA-0024/prof3_par/P${P}_08_${fr}.json \
      > outputs/runs/ANA-0024/prof3_par/P${P}_08_${fr}.log 2>&1 &
    pids+=($!)
  done
  for p_ in "${pids[@]}"; do wait $p_ || true; done
  date
done
