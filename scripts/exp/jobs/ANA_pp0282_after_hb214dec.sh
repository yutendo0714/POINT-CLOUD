#!/usr/bin/env bash
# HB-214 (EXP-0282 doc, the per-point breakdown fixed before the result, 2026-12-23 08:20): after ANA-HB214DEC (the
# GPU-alone timing job right after EXP-0282; its CPU-thread timings need a quiet CPU) dump EXP-0282's per-point bits
# on CPU (2 threads, nice 19, next to the queue's training) and compare with EXP-0254's dump. Diagnostic only.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
while ! ls outputs/logs/exp/ANA-HB214DEC-lat_*.status >/dev/null 2>&1; do sleep 60; done
[ -f outputs/runs/EXP-0282/ckpt_final.pt ] || { echo "no EXP-0282 checkpoint - stop"; exit 1; }
[ -f outputs/runs/ANA-HB214/pp_0254.npz ] || { echo "no EXP-0254 dump - stop"; exit 1; }
date
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 python scripts/analysis/pair_point_bits.py dump \
  --run EXP-0282 --device cpu --posq 4 16 64 --stride 200 --out outputs/runs/ANA-HB214/pp_0282.npz
python scripts/analysis/pair_point_bits.py compare outputs/runs/ANA-HB214/pp_0254.npz outputs/runs/ANA-HB214/pp_0282.npz \
  --out outputs/runs/ANA-HB214/pair_point_bits.json
date
