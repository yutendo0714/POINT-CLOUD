#!/usr/bin/env bash
# EXP-0152 after EXP-0151 has started, when memory allows
cd /workspace/POINT-CLOUD
until tmux has-session -t =pcc-exp-0151 2>/dev/null || [ -f outputs/runs/EXP-0151/eval_final.json ]; do sleep 60; done
sleep 300
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 6500 ]; do sleep 60; done
TS=$(date +%Y%m%d_%H%M%S)
scripts/tmux/launch.sh pcc-exp-0152 outputs/logs/exp/EXP-0152_${TS}.log bash -c "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/EXP-0152_lattice_wide_anchors_voxseg.yaml"
