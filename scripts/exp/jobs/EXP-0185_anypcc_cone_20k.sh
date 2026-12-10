#!/usr/bin/env bash
# EXP-0185 (2026-12-10): AnyPcc + cone fine-tuned 20,000 steps (EXP-0184 had 5,000: -12.1 .. -3.7% vs its control;
# the control showed that the fine-tuning alone does not help), then the estimate and the real bitstreams (reference
# coder + cone) on the 413 test frames.
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0185 --cone --crop 0.5 --amp --steps 20000
python scripts/anypcc/eval_est.py --exp-id EXP-0185e --weights outputs/runs/EXP-0185/model_final.pt --cone
python scripts/anypcc/real_cone.py --exp-id EXP-0185r --weights outputs/runs/EXP-0185/model_final.pt --stride 50
