#!/usr/bin/env bash
# wait until both lattice runs end, then start EXP-0141 (control) and the wide lattice runs
cd /workspace/POINT-CLOUD
until ! tmux has-session -t =pcc-exp-0138 2>/dev/null && ! tmux has-session -t =pcc-exp-0139 2>/dev/null; do sleep 30; done
TS=$(date +%Y%m%d_%H%M%S)
scripts/tmux/launch.sh pcc-exp-0141 outputs/logs/exp/EXP-0141_${TS}.log bash -c "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0141_ft0123_control.yaml"
sleep 120
for E in EXP-0142_lattice_wide EXP-0143_lattice_wide_anchors; do ID=${E%%_*}; scripts/tmux/launch.sh pcc-${ID,,} outputs/logs/exp/${ID}_${TS}.log bash -c "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/$E.yaml"; sleep 60; done
echo "launched at $TS"
