#!/usr/bin/env bash
# EXP-0199 (ADR-0016): AnyPcc fine-tuned on nuScenes train keyframes (scene points) from the official weights, with the cone prior (ours).
# Cone features up to 512 mm nodes (EXP-0190: better than 128 mm at coarse rates). 10,000 steps, whole scans (~25k points), fp16; the pair 0198 / 0199 differs only in the cone MLP. Then the estimate on
# val and test (every 20th keyframe) and the real bitstreams on test.
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0199 --dataset nuscenes --cone --cone-max-mm 512 --crop 1.0 --amp --steps 10000
python scripts/anypcc/eval_est.py --exp-id EXP-0199v --weights outputs/runs/EXP-0199/model_final.pt --cone --cone-max-mm 512 --dataset nuscenes --split val --stride 20
python scripts/anypcc/eval_est.py --exp-id EXP-0199t --weights outputs/runs/EXP-0199/model_final.pt --cone --cone-max-mm 512 --dataset nuscenes --split test --stride 20
python scripts/anypcc/real_cone.py --exp-id EXP-0199r --weights outputs/runs/EXP-0199/model_final.pt --cone-max-mm 512 --dataset nuscenes --split test --stride 20
