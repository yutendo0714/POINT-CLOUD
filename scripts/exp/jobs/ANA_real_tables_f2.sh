#!/usr/bin/env bash
# ANA-0024 check C (2026-12-18): the final table's F2 from real bytes, on the 413 test frames of the tables (11-21 every
# 50th scan) at the five rates - the intra octree (0202) with its side information written in front of each stream
# (pcc.anypcc.side; the model's inputs from the dequantised values; first 5 frames per rate decoded and compared) and
# the intra lattice F2 (0228) on the GPU path (first 3 frames per rate decoded and compared). Started after the
# switching test (one GPU job next to the training queue).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
while tmux has-session -t pcc-ana-seqswitch 2>/dev/null; do sleep 60; done
python scripts/anypcc/real_cone.py --exp-id EXP-0202w --weights outputs/runs/EXP-0202/model_final.pt --cone-max-mm 512 \
  --stride 50 --check 5 --write-side
python scripts/lattice/real_codec.py --run EXP-0228 --seqs 11 12 13 14 15 16 17 18 19 20 21 --stride 50 --frames 1000 \
  --posq 4 8 16 32 64 --lead 6 --device cuda --decode-first 3 --out outputs/runs/EXP-0228/real413_gpu.json
