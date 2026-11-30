#!/usr/bin/env bash
# GPU smoke (2026-11-30) before the lane C queue qC2 starts: the stack EXP-0106 (parity + 5^3 kernels, no GFA) and the
# combination EXP-0107 (two stacked C1g + parity + 5^3; this mix of kernel size and GFA sites has not run before).
# 3 training steps and a 1-frame validation each; exits non-zero on any failure, so the queue does not start.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fails=0
for cfg in EXP-0107_dev_C1g_stacked_parity_k5 EXP-0106_dev_A_parity_k5; do
  PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/$cfg.yaml --no-wandb \
    --set exp_id=TEST-K5-SMOKE train.max_steps=3 train.log_every=1 train.val_every=100000 train.ckpt_every=100000 \
    data.val_max_frames=1 || fails=$((fails + 1))
  rm -rf outputs/runs/TEST-K5-SMOKE
done
echo "[gpu-checks-k5] failures: $fails"
[ "$fails" -eq 0 ]
