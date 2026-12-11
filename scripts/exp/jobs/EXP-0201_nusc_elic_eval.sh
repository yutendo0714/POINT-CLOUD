#!/usr/bin/env bash
# EXP-0201 (ADR-0016): ELiC on nuScenes keyframes (scene points), every 20th keyframe of val and test: the official
# weights (SemanticKITTI) and EXP-0200 (A retrained on nuScenes scene points).
set -e
python scripts/eval/eval_rate.py --exp-id EXP-0201ov --official SemanticKITTI --dataset nuscenes --seqs val --stride 20
python scripts/eval/eval_rate.py --exp-id EXP-0201ot --official SemanticKITTI --dataset nuscenes --seqs test --stride 20
python scripts/eval/eval_rate.py --exp-id EXP-0201av --run EXP-0200 --dataset nuscenes --seqs val --stride 20
python scripts/eval/eval_rate.py --exp-id EXP-0201at --run EXP-0200 --dataset nuscenes --seqs test --stride 20
