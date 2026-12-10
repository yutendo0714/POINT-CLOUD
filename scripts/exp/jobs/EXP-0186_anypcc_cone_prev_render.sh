#!/usr/bin/env bash
# EXP-0186 (2026-12-10, HB-143 / HB-133, inter): AnyPcc + cone + the previous scan as a prior, cue "render" (raw = the
# decoded previous scan moved by the pose, EXP-0178's cue; render = the previous scan's acquisition graph cut by this
# scan's cones; both = side by side). Same fine-tuning as EXP-0184 (cone only: official weights, 5,000 steps, half
# scans, fp16, seed 0, same frames / rotations / crops); the previous scan's decode posQ is drawn per step from
# 4..64. Then the estimate on the 413 test frames (ICP poses on 11-21; the first scan of a sequence has no prior).
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0186 --cone --prev render --crop 0.5 --amp --steps 5000
python scripts/anypcc/eval_est.py --exp-id EXP-0186e --weights outputs/runs/EXP-0186/model_final.pt --cone --prev render
