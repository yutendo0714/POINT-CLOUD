#!/usr/bin/env bash
# GPU checks of the fixed transform codec (2026-11-25): the PCGCv2 port test (likelihood now compared on the
# reference latent) and 10-step smokes of EXP-0084 / 0085 / 0086 with AMP (the half-precision index_add bug).
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fails=0
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "[gpu-checks-transform] free GPU memory: ${free} MiB"
[ "$free" -ge 4500 ] || { echo "[gpu-checks-transform] not enough free memory"; exit 2; }
python -m pytest -q tests/test_pcgcv2_port.py -p no:cacheprovider || fails=$((fails + 1))
for cfg in EXP-0085_dev_T_C1g EXP-0086_dev_T_learned EXP-0084_dev_T_A; do
  PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/$cfg.yaml --no-wandb \
    --set exp_id=TEST-TRANSFORM-SMOKE train.max_steps=10 train.log_every=2 train.val_every=10000 train.ckpt_every=10000 \
    data.val_max_frames=1 || fails=$((fails + 1))
  rm -rf outputs/runs/TEST-TRANSFORM-SMOKE
done
echo "[gpu-checks-transform] failures: $fails"
[ "$fails" -eq 0 ]
