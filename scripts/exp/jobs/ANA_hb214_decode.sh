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
# (2026-12-23 02:45, HB-218 / ANA-0029 10: the speed side of finer tiles) the decode time of F2's dev model 0255
# (trained at 8 sectors x 8 bands) with finer tiles on the same frame - the rate with these untrained tiles is not used
# (the rate side is the untrained estimate and the trained runs); the time per step does not depend on the training
OUT2=outputs/runs/ANA-0029/tile_time
mkdir -p $OUT2
b8="[8,16,24,32,40,48,56]"
b16="[4,8,12,16,20,24,28,32,36,40,44,48,52,56,60]"
b32="[2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62]"
for spec in "s8_g8 8 $b8" "s32_g16 32 $b16" "s64_g16 64 $b16" "s64_g32 64 $b32"; do
  set -- $spec
  KWT="{\"lat_edge\":true,\"hdr_table\":\"kitti_hdl64_h026\",\"sectors\":$2,\"bands\":$3}"
  PCC_VEC_WINDOWS=1 python scripts/analysis/profile_decode.py --run EXP-0255 --frame 08/002000 --posq 16 --kw "$KWT" --free \
    --warmup 1 --repeat 2 --profile 0 --out $OUT2/dec_0255_$1.json || echo "tile timing $1: error"
  date
done
# (2026-12-23 03:40) the CPU-only codec (F2's 0258, 08 / 002000, posQ 16): on 2 threads next to a training it decoded in
# 25.0 s (GPU alone 17.2 s), lossless, the same number of bytes as the GPU stream - here with the CPU quiet (this job
# holds the GPU alone, no training's data loaders) on 1 / 4 / 8 threads; a CPU stream decodes on CPUs only
for th in 1 4 8; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th PCC_VEC_WINDOWS=1 python scripts/analysis/profile_decode.py \
    --run EXP-0258 --frame 08/002000 --posq 16 --kw "$KW" --free --warmup 0 --repeat 2 --profile 0 --device cpu \
    --out $OUT2/dec_0258_cpu_t$th.json || echo "cpu timing $th: error"
  date
done
