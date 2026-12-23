#!/usr/bin/env bash
# HB-209 (EXP-0269-0274 doc, the analysis and its reading fixed before the results, 2026-12-22): the 2 x 2 of the same
# line (0238 intra-64, 0274 inter-64, 0250 intra-32, 0269 inter-32) on dev 08, 408 frames, 5 rates - steps 1-4 of the
# doc, with the per-point bits on the kept lasers' points (--same). Queue "-lat" cmd job right after EXP-0274 (it needs
# 0274's checkpoint; the GPU next to my chain's fine-tune, which takes ~5 GB). Analysis only, no selection.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=4
[ -f outputs/runs/EXP-0274/ckpt_final.pt ] || { echo "no EXP-0274 checkpoint - stop"; exit 1; }
date
python scripts/analysis/temporal_sparsity_2x2.py --same --device cuda --out outputs/runs/ANA-HB209/sparsity_2x2.json
date
