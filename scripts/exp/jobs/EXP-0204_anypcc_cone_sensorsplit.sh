#!/usr/bin/env bash
# EXP-0204 (2026-12-11, HB-142): AnyPcc + cone with the two 4-child stages of every node split along the sensor's
# direction (near half first, then the far half; upstream: lower then upper). Pair: EXP-0184 (cone, same fine-tuning:
# official weights, 5,000 steps, half scans, fp16, seed 0). Estimate on the 413 test frames.
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0204 --cone --child-split sensor --crop 0.5 --amp --steps 5000
python scripts/anypcc/eval_est.py --exp-id EXP-0204e --weights outputs/runs/EXP-0204/model_final.pt --cone --child-split sensor
