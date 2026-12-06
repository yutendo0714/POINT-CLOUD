#!/usr/bin/env bash
# GPU queue of 2026-12-07 (memory-bound): after the lattice runs EXP-0138 / 0139, start the jobs one at a time, each
# when >= NEED MiB are free, 5 minutes apart (scripts/train.py also waits for free memory itself).
cd /workspace/POINT-CLOUD
NEED=6500
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
launch() {  # session log cmd...
  local s=$1 l=$2; shift 2
  until [ "$(free_mb)" -ge "$NEED" ]; do sleep 60; done
  scripts/tmux/launch.sh "$s" "$l" "$@"; sleep 300
}
until ! tmux has-session -t =pcc-exp-0138 2>/dev/null && ! tmux has-session -t =pcc-exp-0139 2>/dev/null; do sleep 30; done
TS=$(date +%Y%m%d_%H%M%S)
launch pcc-exp-0141 outputs/logs/exp/EXP-0141_${TS}.log bash -c "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0141_ft0123_control.yaml"
launch pcc-exp-0147 outputs/logs/exp/EXP-0147_${TS}.log bash -c "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0147_ft0123_ray_prior.yaml"
for E in EXP-0148_lattice_interleave_fire EXP-0149_lattice_raster_next EXP-0142_lattice_wide EXP-0143_lattice_wide_anchors; do
  ID=${E%%_*}
  launch pcc-${ID,,} outputs/logs/exp/${ID}_$(date +%Y%m%d_%H%M%S).log bash -c "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/$E.yaml"
done
echo "queue done at $(date)"
