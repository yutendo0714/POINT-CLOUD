#!/usr/bin/env bash
# EXP-0197 (ADR-0016): the official AnyPcc weights (KITTI) on nuScenes keyframes, scene points: the estimate on val and
# test (every 20th keyframe) and the real bitstreams of the reference coder on test.
set -e
python scripts/anypcc/eval_est.py --exp-id EXP-0197v --dataset nuscenes --split val --stride 20
python scripts/anypcc/eval_est.py --exp-id EXP-0197t --dataset nuscenes --split test --stride 20
python scripts/eval/anypcc_eval.py --exp-id EXP-0197r --dataset nuscenes --seqs test --stride 20 --tag nusc_test301
