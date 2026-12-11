#!/usr/bin/env bash
# EXP-0198 (ADR-0016): AnyPcc fine-tuned on nuScenes train keyframes (scene points) from the official weights, no cone (the retrained baseline).
# 10,000 steps, whole scans (~25k points), fp16; the pair 0198 / 0199 differs only in the cone MLP. Then the estimate on
# val and test (every 20th keyframe).
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0198 --dataset nuscenes  --crop 1.0 --amp --steps 10000
python scripts/anypcc/eval_est.py --exp-id EXP-0198v --weights outputs/runs/EXP-0198/model_final.pt  --dataset nuscenes --split val --stride 20
python scripts/anypcc/eval_est.py --exp-id EXP-0198t --weights outputs/runs/EXP-0198/model_final.pt  --dataset nuscenes --split test --stride 20
