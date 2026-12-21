#!/usr/bin/env bash
# HB-207 for the inter configurations (prepared 2026-12-21; launched only if EXP-0262 passes its dev criterion): the
# hybrid's octree part with the previous scan (as 0203: raw + rendered cues, decoded at the step's posQ) without (0267)
# and with (0268) the lattice part through its own pathway (UCMCone lat). Same init (AnyPcc's official weights + the
# zero-initialised MLPs), frames (00-07, 09, 10), rotations, splits and posQ draws (32 / 64), 10,000 steps each; then the
# dev evaluation on 08 (51 frames, HB-200's splits), with 0261 / 0262 (intra) for reference. One GPU job of mine.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
COMMON="--cone --cone-max-mm 512 --crop 1.0 --seqs dev_train --posq-list 32,64 --hybrid-part --steps 10000 --seed 0 --prev both"
# the lattice pathway on the GPU first (TorchSparse needs CUDA): an identity at its zero init, live when perturbed
python -m pytest -q -p no:warnings tests/test_hb207_lat.py
python scripts/anypcc/finetune.py --exp-id EXP-0268 $COMMON --lat-cue
python scripts/anypcc/finetune.py --exp-id EXP-0267 $COMMON
python scripts/analysis/hb207_eval.py --model ctl_i=outputs/runs/EXP-0267/model_final.pt:inter \
  cond_i=outputs/runs/EXP-0268/model_final.pt:inter+lat ctl=outputs/runs/EXP-0261/model_final.pt \
  cond=outputs/runs/EXP-0262/model_final.pt:cond --ref ctl_i --tag _inter
date
