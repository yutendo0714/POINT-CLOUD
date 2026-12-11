#!/usr/bin/env bash
# EXP-0202 (2026-12-11): the intra octree side of the system - AnyPcc + cone features up to 512 mm nodes (EXP-0190: -0.4..-1.6%
# vs 128 mm at 5k steps), 10,000 steps (0185: 20k vs 5k gave -0.3..-0.6%). Estimate and real bitstreams on the 413 test frames.
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0202 --cone --cone-max-mm 512 --crop 0.5 --amp --steps 10000
python scripts/anypcc/eval_est.py --exp-id EXP-0202e --weights outputs/runs/EXP-0202/model_final.pt --cone --cone-max-mm 512
python scripts/anypcc/real_cone.py --exp-id EXP-0202r --weights outputs/runs/EXP-0202/model_final.pt --cone-max-mm 512 --stride 50
