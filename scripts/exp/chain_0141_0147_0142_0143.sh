#!/usr/bin/env bash
# 1) after the lattice runs EXP-0138 / 0139: EXP-0141 (control of the cone / ray probes) and EXP-0147 (ray prior)
#    (scripts/train.py waits for free GPU memory itself)
# 2) after EXP-0140 (cone probe): the wide lattice runs EXP-0142 / 0143
cd /workspace/POINT-CLOUD
until ! tmux has-session -t =pcc-exp-0138 2>/dev/null && ! tmux has-session -t =pcc-exp-0139 2>/dev/null; do sleep 30; done
TS=$(date +%Y%m%d_%H%M%S)
scripts/tmux/launch.sh pcc-exp-0141 outputs/logs/exp/EXP-0141_${TS}.log bash -c "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0141_ft0123_control.yaml"
sleep 150
scripts/tmux/launch.sh pcc-exp-0147 outputs/logs/exp/EXP-0147_${TS}.log bash -c "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0147_ft0123_ray_prior.yaml"
echo "0141 / 0147 launched at $TS"
until ! tmux has-session -t =pcc-exp-0140 2>/dev/null; do sleep 60; done
TS=$(date +%Y%m%d_%H%M%S)
for E in EXP-0142_lattice_wide EXP-0143_lattice_wide_anchors; do ID=${E%%_*}; scripts/tmux/launch.sh pcc-${ID,,} outputs/logs/exp/${ID}_${TS}.log bash -c "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/$E.yaml"; sleep 60; done
echo "0142 / 0143 launched at $TS"
