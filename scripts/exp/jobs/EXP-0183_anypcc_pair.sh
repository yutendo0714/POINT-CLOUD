#!/usr/bin/env bash
# EXP-0183 / 0184 (2026-12-10): AnyPcc's official KITTI weights fine-tuned on 00-10 without (0183) and with (0184) the
# laser-cone prior, the same frames, order and schedule; then the estimated rate of both and of the official weights on
# the 413 test frames (0170e / 0183e / 0184e). The port is checked against the official coder first (finetune.py
# --check-only); set -e stops everything on a mismatch, so a wrong port trains nothing.
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/eval_est.py --exp-id EXP-0170e
python scripts/anypcc/finetune.py --exp-id EXP-0184 --cone
python scripts/anypcc/eval_est.py --exp-id EXP-0184e --weights outputs/runs/EXP-0184/model_final.pt --cone
python scripts/anypcc/finetune.py --exp-id EXP-0183
python scripts/anypcc/eval_est.py --exp-id EXP-0183e --weights outputs/runs/EXP-0183/model_final.pt
