#!/usr/bin/env bash
# HB-214 (EXP-0282 doc, 2026-12-23): the decode time of the 1024-wide lattice model EXP-0282 against its pair 0254
# (512 wide), alone on the GPU (queue "-lat" job, right after 0282's training). The same frame and options as the
# decode profiles (08 / 002000, posQ 16, the final real bytes' kw, the encoder's choices, the vectorised windows),
# order A B B A so that a drift of the GPU state falls on both; warm-up 1 and 2 timed decodes per call. Times and the
# lossless check only (no selection).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
[ -f outputs/runs/EXP-0282/ckpt_final.pt ] || { echo "no EXP-0282 checkpoint - stop"; exit 1; }
KW='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}'
OUT=outputs/runs/ANA-HB214
mkdir -p $OUT
date
i=0
for r in EXP-0254 EXP-0282 EXP-0282 EXP-0254; do
  i=$((i + 1))
  PCC_VEC_WINDOWS=1 python scripts/analysis/profile_decode.py --run $r --frame 08/002000 --posq 16 --kw "$KW" --free \
    --warmup 1 --repeat 2 --profile 0 --out $OUT/dec_${i}_${r}.json
  date
done
