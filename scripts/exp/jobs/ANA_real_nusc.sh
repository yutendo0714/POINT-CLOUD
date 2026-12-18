#!/usr/bin/env bash
# ANA-0024 section 6 (the review of 2026-12-17: "nuScenes: real bitstreams and the shortened real time"): the nuScenes
# lattices from real bytes - 0205 (the intra combination, the table's lattice) on the test keyframes every 200th (31 of
# the 301 of the table, a subset; 0205's test numbers are already reported, nothing is selected here) and 0230 (the
# speed recipe: 8 sectors + 4 bands + geometric surprise) on val every 200th (0230 has not been on test: its test run
# belongs to the final nuScenes round with the inter models 0243 / 0245, ADR-0016), 5 rates, with the encoder's choices
# (HB-144), the first 3 frames per rate decoded and compared. The record keeps the model's estimate of the same frames (est_*), so the
# real / estimate ratio carries over to the 301-frame table. After the KITTI-360 octree run (one GPU job next to the
# training queue).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
# codec settings decided on dev (2026-12-19: HB-176, the lateral escape from the edge classes; ANA-0024 4.10)
CODEC_KW=${CODEC_KW:-'{"lat_edge":true}'}
while tmux has-session -t pcc-ana-octk360 2>/dev/null || tmux has-session -t pcc-ana-hb176dev 2>/dev/null; do sleep 60; done
# 0230 on val with and without the codec setting (ADR-0016: nuScenes decisions on val), then 0205 on test with it
python scripts/lattice/real_codec.py --run EXP-0230 --dataset nuscenes --seqs val --stride 200 --frames 1000 \
  --posq 4 8 16 32 64 --lead 6 --device cuda --free --decode-first 3 --out outputs/runs/EXP-0230/real_val31_free_gpu_base.json
python scripts/lattice/real_codec.py --run EXP-0230 --dataset nuscenes --seqs val --stride 200 --frames 1000 \
  --posq 4 8 16 32 64 --lead 6 --device cuda --free --decode-first 3 --kw "$CODEC_KW" --out outputs/runs/EXP-0230/real_val31_free_gpu.json
python scripts/lattice/real_codec.py --run EXP-0205 --dataset nuscenes --seqs test --stride 200 --frames 1000 \
  --posq 4 8 16 32 64 --device cuda --free --decode-first 3 --kw "$CODEC_KW" --out outputs/runs/EXP-0205/real_test31_free_gpu.json
