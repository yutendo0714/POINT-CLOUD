#!/usr/bin/env bash
# EXP-0210 (2026-12-13): the baselines at posQ 1 / 2 mm on the 413 test frames (11-21, every 50th scan) - estimates:
# ELiC official (its posQ-4 model at every rate, as upstream), AnyPcc official, and our octree (AnyPcc + cone 512,
# intra 0202 / inter 0203) for the per-frame system.
set -e
python scripts/eval/eval_rate.py --exp-id EXP-0210e --official SemanticKITTI --seqs test --stride 50 --posq 1 2
python scripts/anypcc/eval_est.py --exp-id EXP-0210a --posq 1 2
python scripts/anypcc/eval_est.py --exp-id EXP-0210c --weights outputs/runs/EXP-0202/model_final.pt --cone --cone-max-mm 512 --posq 1 2
python scripts/anypcc/eval_est.py --exp-id EXP-0210p --weights outputs/runs/EXP-0203/model_final.pt --cone --cone-max-mm 512 --prev both --posq 1 2
