#!/usr/bin/env bash
# HB-192 (2026-12-19): real bitstreams of 0238 without retraining, without / with the emitter offsets, on 3 dev frames of
# 08 (every 1400th) x 5 rates, the finals' codec settings (encoder choices, edge lateral escapes), CPU; the first frame per
# rate decoded (lossless check). $1 = base | hoff
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
case "$1" in
  base) KW='{"lat_edge":true}';;
  hoff) KW='{"lat_edge":true,"h_off":0.026}';;
esac
python scripts/lattice/real_codec.py --run EXP-0238 --seqs 08 --stride 1400 --frames 3 --posq 4 8 16 32 64 \
  --device cpu --free --decode-first 1 --kw "$KW" --out outputs/runs/ANA-HB192/real_0238_$1.json
