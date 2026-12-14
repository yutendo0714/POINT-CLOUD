#!/usr/bin/env bash
# Full independent decoding of the nuScenes 2 cm test measurement (2026-12-14, ANA-0022 section 5.5, the strategy
# feedback's 8.1 / 2.4): EXP-0207's ray mode on all 301 test keyframes (every 20th), every frame decoded from its
# bitstream alone and compared with the file's scene points in order (count, order, max error). The 2026-12-13 run
# encoded all 301 and decoded 2. Re-encoding gives the same streams (deterministic CPU path); no selection follows.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
P="nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/analysis/spindle_protocol.py --dataset nuscenes --posq 16 --skip-est --roundtrip 1000 --device cpu --ray-tau 0.02"
for k in 0 1 2; do
  $P --run EXP-0207 --split test --stride 20 --part $k/3 --out outputs/runs/HB-122/verify_nusc_test_ray_0207_part$k.json &
done
wait
