#!/usr/bin/env bash
# Lent-slot GPU job (2026-11-24), run by scripts/exp/run_with_slot.sh:
#   0. GLIC-faithful track (HB-26, ADR-0007): the PCGCv2 port against the official ME model (tests/test_pcgcv2_port.py)
#      and 10-step smokes of the transform runs EXP-0084 / 0085 / 0086 (memory with 90-degree sector crops)
#   1. smoke of the combination EXP-0083 (learned selection + parity + from bit depth 9 + s2): 10 steps, memory
#   2. D1/D2 of the offset networks at equal bits on the dev val frames: grid, official, O-A (EXP-0060), O-C1g (EXP-0061)
#   3. the same on SparsePCGC's 110 KITTI test frames, with ELiC's bits (EXP-0054) -> BD-rate of ELiC + refinement vs ELiC
set -uo pipefail
fails=0
python -m pytest -q tests/test_pcgcv2_port.py -p no:cacheprovider || fails=$((fails + 1))
for cfg in EXP-0084_dev_T_A EXP-0085_dev_T_C1g EXP-0086_dev_T_learned; do
  PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/$cfg.yaml --no-wandb \
    --set exp_id=TEST-TRANSFORM-SMOKE train.max_steps=10 train.log_every=2 train.val_every=10000 train.ckpt_every=10000 \
    data.val_max_frames=2 || fails=$((fails + 1))
  rm -rf outputs/runs/TEST-TRANSFORM-SMOKE
done
PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/EXP-0083_dev_learned_parity_b9_s2.yaml --no-wandb \
  --set exp_id=TEST-COMBO-SMOKE train.max_steps=10 train.log_every=2 train.val_every=10000 train.ckpt_every=10000 \
  data.val_max_frames=2 || fails=$((fails + 1))
rm -rf outputs/runs/TEST-COMBO-SMOKE
M=(--model grid --model official --model O-A=outputs/runs/EXP-0060/model_final.pt --model O-C1g=outputs/runs/EXP-0061/model_final.pt)
python scripts/eval/eval_offset.py --exp-id EXP-0061 --frames dev_val --tag dev_val --posq 4 8 16 32 64 "${M[@]}" \
  || fails=$((fails + 1))
python scripts/eval/eval_offset.py --exp-id EXP-0061 --frames "outputs/runs/EXP-0054/inputs/KITTI_q1mm/*.ply" --max-frames 110 \
  --tag kitti110 --posq 4 8 16 32 64 "${M[@]}" --bpp-csv outputs/runs/EXP-0054/KITTI_q1mm/summary.csv || fails=$((fails + 1))
echo "[gpu-jobs-offset-eval] failures: $fails"
[ "$fails" -eq 0 ]
