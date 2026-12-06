#!/usr/bin/env bash
# EXP-0150 (graph-free control of the ray prior) next to EXP-0147: start 6 minutes after 0147 has started
cd /workspace/POINT-CLOUD
until tmux has-session -t =pcc-exp-0147 2>/dev/null; do sleep 30; done
sleep 360
TS=$(date +%Y%m%d_%H%M%S)
scripts/tmux/launch.sh pcc-exp-0150 outputs/logs/exp/EXP-0150_${TS}.log bash -c "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0150_ft0123_ray_prior_nolock.yaml"
