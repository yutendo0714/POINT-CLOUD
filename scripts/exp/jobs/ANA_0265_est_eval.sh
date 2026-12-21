#!/usr/bin/env bash
# (2026-12-21) HB-212's pair: EXP-0265 (trained with the ground-truth poses) evaluated with the encoder's ICP poses on
# 08 every 10th scan (eval_est.json), CPU only - after 0265's own evaluation and after the ICP poses of the training
# frames are computed (pcc-ana-icptrain), so the CPU is not loaded by both at once.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
while [ ! -f outputs/runs/EXP-0265/eval_final.json ]; do sleep 120; done
while tmux has-session -t '=pcc-ana-icptrain' 2>/dev/null; do sleep 120; done
date
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 python scripts/lattice/train_lattice.py \
  configs/lattice/EXP-0265_lattice_dev_inter_msg_hoff.yaml --eval-only --eval-tag est --device cpu --set data.poses=est
date
