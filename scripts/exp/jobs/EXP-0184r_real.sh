#!/usr/bin/env bash
# EXP-0184r (2026-12-10): real bitstreams of AnyPcc + cone (the fine-tuned EXP-0184 weights) with upstream's reference
# coder, its target_resnet wrapped with the cone prior; 413 test frames, 5 rates, 5 decoded per rate.
python scripts/anypcc/real_cone.py --exp-id EXP-0184r --weights outputs/runs/EXP-0184/model_final.pt --stride 50
