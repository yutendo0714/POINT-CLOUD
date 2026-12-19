#!/usr/bin/env bash
# (2026-12-20 02:10) one GPU job of mine next to the queue's training, in order:
#  1. HB-200 criterion 2 (pre-registered, ANA-0024 4.23): the per-sector hybrid's real streams without the encoder's
#     choices, 08 frames 000000 / 001400 / 002800 x posQ 32 / 64, the 16-sector DP choice of 0254 (lambda 45, framing);
#  2. the final configurations' code path (tiles + inter): a hybrid stream of the dev inter tiled model 0237 with the
#     inter octree 0203 (previous scan), lead 6, GPU, one frame (a smoke test, not a measurement);
#  3. HB-199 in the final round: the octree part's estimates on test / KITTI-360 (scripts/exp/jobs/ANA_hb199_final_octree.sh).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
date
nice -n 19 python scripts/lattice/hybrid_codec.py --run EXP-0254 --frames 000000 001400 002800 --posq 32 64 \
  --sector-choice outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json --n-sec 16 \
  --out outputs/runs/ANA-HB199/real_hybrid200_0254_nofree.json
date
nice -n 19 python scripts/lattice/hybrid_codec.py --run EXP-0237 --frames 001400 --posq 64 --L 24 --lead 6 \
  --device cuda --prev both --weights outputs/runs/EXP-0203/model_final.pt --kw '{"lat_edge":true}' --free \
  --out outputs/runs/ANA-HB199/real_hybrid_smoke_inter_0237.json || echo "INTER SMOKE TEST FAILED"
date
export OMP_NUM_THREADS=3
bash scripts/exp/jobs/ANA_hb199_final_octree.sh
