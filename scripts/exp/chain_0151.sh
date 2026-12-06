#!/usr/bin/env bash
# EXP-0151 (lattice trained on the voxel-along-the-ray symbol) after the queue has started EXP-0143, when memory allows
cd /workspace/POINT-CLOUD
until tmux has-session -t =pcc-exp-0143 2>/dev/null || [ -f outputs/runs/EXP-0143/eval_final.json ]; do sleep 60; done
sleep 300
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 6500 ]; do sleep 60; done
TS=$(date +%Y%m%d_%H%M%S)
scripts/tmux/launch.sh pcc-exp-0151 outputs/logs/exp/EXP-0151_${TS}.log bash -c "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/EXP-0151_lattice_raster_graph_voxseg.yaml"
