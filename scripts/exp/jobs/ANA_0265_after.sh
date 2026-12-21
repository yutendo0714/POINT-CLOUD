#!/usr/bin/env bash
# (2026-12-21) after EXP-0265 (the untiled inter dev model, ANA-0026 section 5): its comparisons, CPU only -
#   0265 vs 0254 (the previous scan's gain on the final configuration's dev base) and vs 0256 (the tiles' cost with
#   the previous scan); the gain by ego speed (ANA-0027, the base of HB-210 / EXP-0270); the tile x temporal
#   difference of differences on the final dev models (tile_temporal_dd.py, ANA-0026 section 4).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
while [ ! -f outputs/runs/EXP-0265/eval_final.json ]; do sleep 120; done
date
OUT=outputs/runs/ANA-0026
python scripts/analysis/compare_lattice_runs.py --ref EXP-0254 --runs EXP-0265 > $OUT/cmp_0265_vs_0254.txt 2>&1
python scripts/analysis/compare_lattice_runs.py --ref EXP-0265 --runs EXP-0256 > $OUT/cmp_0256_vs_0265.txt 2>&1
python scripts/analysis/inter_gain_by_speed.py --ref EXP-0254 --run EXP-0265 --dataset kitti \
  --out outputs/runs/ANA-HB209/speed_kitti_0254_0265.json > $OUT/speed_0254_0265.txt 2>&1
nice -n 19 python scripts/analysis/tile_temporal_dd.py \
  --runs intra=EXP-0254,intra_tiles=EXP-0255,inter=EXP-0265,inter_tiles=EXP-0256 \
  --out $OUT/tile_temporal_dd_final.json > $OUT/tile_temporal_dd_final.log 2>&1
date
