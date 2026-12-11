#!/usr/bin/env bash
# EXP-0203 (2026-12-11): the inter octree side of the system - AnyPcc + cone features up to 512 mm nodes + the previous
# scan as a prior with both cues (raw voxels and the rendering; EXP-0188 was the best of the three: -1.0..-3.7% vs cone
# only at 5k steps), 10,000 steps. Estimate and real bitstreams on the 413 test frames (ICP poses on 11-21).
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0203 --cone --cone-max-mm 512 --prev both --crop 0.5 --amp --steps 10000
python scripts/anypcc/eval_est.py --exp-id EXP-0203e --weights outputs/runs/EXP-0203/model_final.pt --cone --cone-max-mm 512 --prev both
python scripts/anypcc/real_cone.py --exp-id EXP-0203r --weights outputs/runs/EXP-0203/model_final.pt --cone-max-mm 512 --prev both --stride 50
