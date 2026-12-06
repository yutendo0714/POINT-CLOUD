#!/usr/bin/env bash
# EXP-0153 (0123 + cone prior, from scratch, ADR-0005) after EXP-0152 has started; scripts/train.py waits for memory
cd /workspace/POINT-CLOUD
until tmux has-session -t =pcc-exp-0152 2>/dev/null || [ -f outputs/runs/EXP-0152/eval_final.json ]; do sleep 60; done
sleep 600
TS=$(date +%Y%m%d_%H%M%S)
scripts/tmux/launch.sh pcc-exp-0153 outputs/logs/exp/EXP-0153_${TS}.log bash -c "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0153_dev_W1_parity_k5_cone.yaml"
