#!/usr/bin/env bash
# HB-207 dev pair (2026-12-21, docs/experiments/EXP-0261-0262_hb207_cond_octree.md): the hybrid's octree part coded
# with (0262) and without (0261) the lattice part as the prior's reference. Same init (AnyPcc's official weights + the
# zero-initialised cone MLP, as 0202), frames (00-07, 09, 10), rotations, per-sector splits and posQ draws (32 / 64),
# 10,000 steps each; then the dev evaluation on 08 (51 frames, HB-200's splits). One GPU job of mine next to the queue.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
COMMON="--cone --cone-max-mm 512 --crop 1.0 --seqs dev_train --posq-list 32,64 --hybrid-part --steps 10000 --seed 0"
python scripts/anypcc/finetune.py --exp-id EXP-0262 $COMMON --prev raw --cond-lattice --max-prev-mm 4096
python scripts/anypcc/finetune.py --exp-id EXP-0261 $COMMON
python scripts/analysis/hb207_eval.py --model 0202=outputs/runs/EXP-0202/model_final.pt \
  ctl=outputs/runs/EXP-0261/model_final.pt cond=outputs/runs/EXP-0262/model_final.pt:cond --ref ctl
date
