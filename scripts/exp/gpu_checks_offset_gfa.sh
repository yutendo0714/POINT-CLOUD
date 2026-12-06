#!/usr/bin/env bash
# One-off GPU checks for code that so far was only tested on the CPU (2026-11-21): borrows one queue slot.
#   1. offset-network training smoke (EXP-0061 setup: GFA-3D in the offset net, 90-degree sector crops),
#      30 steps on the dev protocol, then the D1/D2 evaluation on 2 val frames
#   (the new GFA-3D option tests passed on 2026-11-21 01:16)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/exp/gpu_slot.sh
gpu_slot_reserve GPU-CHECKS 4000 --claimed
# shellcheck disable=SC1091
source env/activate.sh
fails=0
PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/EXP-0061_dev_offset_C1g.yaml --no-wandb \
  --set exp_id=TEST-OFFSET-SMOKE train.max_steps=30 train.val_every=15 train.log_every=5 train.ckpt_every=15 \
  data.val_max_frames=4 || fails=$((fails + 1))
python scripts/eval/eval_offset.py --exp-id TEST-OFFSET-SMOKE --frames dev_val --max-frames 2 --posq 16 64 \
  --model grid --model official --model O-C1g=outputs/runs/TEST-OFFSET-SMOKE/model_final.pt --no-wandb || fails=$((fails + 1))
echo "[gpu-checks] $(date -Is) done, failures: $fails"
rm -rf outputs/runs/TEST-OFFSET-SMOKE
[ "$fails" -eq 0 ]
