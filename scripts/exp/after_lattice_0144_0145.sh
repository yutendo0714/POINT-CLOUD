#!/usr/bin/env bash
# wait until EXP-0142 and EXP-0143 have started and ended, then start EXP-0144 (interleaved order) and EXP-0145 (raster twin)
cd /workspace/POINT-CLOUD
until [ -f outputs/runs/EXP-0143/history.json ] || tmux has-session -t =pcc-exp-0143 2>/dev/null; do sleep 30; done
until ! tmux has-session -t =pcc-exp-0142 2>/dev/null && ! tmux has-session -t =pcc-exp-0143 2>/dev/null; do sleep 30; done
TS=$(date +%Y%m%d_%H%M%S)
for E in EXP-0144_lattice_interleave2 EXP-0145_lattice_raster_rows4; do ID=${E%%_*}; scripts/tmux/launch.sh pcc-${ID,,} outputs/logs/exp/${ID}_${TS}.log bash -c "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/$E.yaml"; sleep 60; done
echo "launched at $TS"
