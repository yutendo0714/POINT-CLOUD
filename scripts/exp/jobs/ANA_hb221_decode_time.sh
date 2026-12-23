#!/usr/bin/env bash
# HB-221 (EXP-0286, report only): does the canonical renormalisation (lat_canon 2: 12 more lateral-head rows per return
# and the on-ray test) slow the decoder? F2's dev model 0255 with its tiles, 08/002000, posQ 16, the encoder's choices
# (as the final real bytes), CPU only, 1 thread, order A C C A; then the GPU (alone is not guaranteed - the queue's
# training shares it; the CPU A C C A is the cleaner number). Waits until my EXP-0286 / nuScenes CPU sessions end.
cd /workspace/POINT-CLOUD
source env/activate.sh
while tmux ls 2>/dev/null | grep -qE '^pcc-ana-canon(C|I|N|real|rng)[0-9a-z]*:'; do sleep 60; done
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
KWA='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
KWC='{"lat_edge":true,"lat_canon":2,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
OUT=outputs/runs/EXP-0286/time
mkdir -p $OUT
i=0
for v in A C C A; do
  i=$((i + 1))
  K=KW$v
  date
  PCC_VEC_WINDOWS=1 nice -n 19 python scripts/analysis/profile_decode.py --run EXP-0255 --frame 08/002000 --posq 16 \
    --kw "${!K}" --free --warmup 0 --repeat 2 --profile 0 --device cpu --out $OUT/dec_${i}_${v}.json
done
date
