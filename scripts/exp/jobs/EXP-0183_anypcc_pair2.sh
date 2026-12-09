#!/usr/bin/env bash
# EXP-0183 / 0184, second start (2026-12-10 01:30): the first fine-tuning ran out of GPU memory next to EXP-0178 (the
# full scan at 64 channels / kernel 5 needed > 11 GB). Now a random half of each scan (azimuth sector) and fp16
# autocast, 5,000 steps each (1.05 s / step next to 0178: 20k would take 6 h per run; on ELiC the cone showed in 3-6k
# steps, EXP-0140). The official weights' estimate (EXP-0170e) is done. The port check runs first (set -e).
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0184 --cone --crop 0.5 --amp --steps 5000
python scripts/anypcc/eval_est.py --exp-id EXP-0184e --weights outputs/runs/EXP-0184/model_final.pt --cone
python scripts/anypcc/finetune.py --exp-id EXP-0183 --crop 0.5 --amp --steps 5000
python scripts/anypcc/eval_est.py --exp-id EXP-0183e --weights outputs/runs/EXP-0183/model_final.pt
