#!/usr/bin/env bash
# Pending GPU checks (2026-11-21), run in one lent slot by scripts/exp/run_with_slot.sh:
#   1. HB-37 / HB-38 / HB-10 options on the full model (identity at init + AMP steps); ELiC identity re-check
#      + codec round trips (incl. HB-48 parity grouping)
#   2. nuScenes protocol smoke: 10 training steps + validation on 2 frames (EXP-0064 setup)
#   3. multi-rate training smoke (HB-46, EXP-0079 setup)
set -uo pipefail
fails=0
python -m pytest -q tests/test_gfa3d.py -k "global_quota_and_gpool or entropy_degree or identity_at_init or rope" -p no:cacheprovider || fails=$((fails + 1))
python -m pytest -q tests/test_codec.py -p no:cacheprovider || fails=$((fails + 1))   # stage1 now caches the Q1 logits
PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/EXP-0064_nusc_A_elic.yaml --no-wandb \
  --set exp_id=TEST-NUSC-SMOKE train.max_steps=10 train.log_every=5 train.val_every=10000 train.ckpt_every=10000 \
  data.val_max_frames=2 || fails=$((fails + 1))
rm -rf outputs/runs/TEST-NUSC-SMOKE
PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/EXP-0079_dev_C1g_multirate.yaml --no-wandb \
  --set exp_id=TEST-MULTIRATE-SMOKE train.max_steps=10 train.log_every=2 train.val_every=10000 train.ckpt_every=10000 \
  data.val_max_frames=2 || fails=$((fails + 1))   # HB-46: per-step posQ
rm -rf outputs/runs/TEST-MULTIRATE-SMOKE
echo "[gpu-checks-pending] failures: $fails"
[ "$fails" -eq 0 ]
