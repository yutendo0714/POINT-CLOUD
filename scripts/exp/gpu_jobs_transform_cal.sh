#!/usr/bin/env bash
# Lent-slot GPU job (2026-11-27): (1) alpha calibration of the transform codec (EXP-0088..0090, T-A, 8k steps each;
# calibration only), (2) D1/D2 of the offset networks incl. the two-site GFA version (EXP-0062) at ELiC's bits.
set -uo pipefail
fails=0
for cfg in EXP-0088_dev_T_A_cal_a8 EXP-0089_dev_T_A_cal_a32 EXP-0090_dev_T_A_cal_a128; do
  PCC_IGNORE_HOLD=1 python scripts/train.py configs/experiments/$cfg.yaml || fails=$((fails + 1))
done
M=(--model grid --model official --model O-C1g=outputs/runs/EXP-0061/model_final.pt --model O-C1g2=outputs/runs/EXP-0062/model_final.pt)
python scripts/eval/eval_offset.py --exp-id EXP-0062 --frames "outputs/runs/EXP-0054/inputs/KITTI_q1mm/*.ply" --max-frames 110 \
  --tag kitti110 --posq 4 8 16 32 64 "${M[@]}" --bpp-csv outputs/runs/EXP-0054/KITTI_q1mm/summary.csv || fails=$((fails + 1))
echo "[gpu-jobs-transform-cal] failures: $fails"
[ "$fails" -eq 0 ]
