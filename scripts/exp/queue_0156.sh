#!/usr/bin/env bash
# Queue of 2026-12-08 (EXP-0156 already started at 02:12 by the first version of this queue; 0153 running): new
# hypotheses first - EXP-0156 (physical
# hypotheses as anchored mixture components, HB-115), EXP-0159 (temporal slots, HB-119), EXP-0160 (learned lateral
# correction, HB-91), EXP-0161 (+ Kalman azimuth), EXP-0157 (the neighbours'
# surprise as a feature, HB-114) - then
# the from-scratch decision run EXP-0158 (0123 + the decoder-side ray prior, ADR-0005; pair 0153).
# At most 2 jobs at once; stops if nvidia-smi cannot see the GPU.
cd /workspace/POINT-CLOUD
MAXJ=2
gpu_ok() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits >/dev/null 2>&1; }
running() { tmux ls 2>/dev/null | grep -c '^pcc-exp-'; }
JOBS=(
  "EXP-0159 lattice configs/lattice/EXP-0159_lattice_wide_anchors_temporal.yaml"
  "EXP-0160 lattice configs/lattice/EXP-0160_lattice_wide_anchors_voxseg_lateral.yaml"
  "EXP-0161 lattice configs/lattice/EXP-0161_lattice_wide_anchors_voxseg_lateral_kalman.yaml"
  "EXP-0157 lattice configs/lattice/EXP-0157_lattice_wide_anchors_feedback.yaml"
  "EXP-0158 octree configs/experiments/EXP-0158_dev_W1_parity_k5_ray_decoder.yaml"
)
for j in "${JOBS[@]}"; do
  set -- $j; ID=$1; KIND=$2; CFG=$3
  until [ "$(running)" -lt "$MAXJ" ]; do sleep 60; done
  if ! gpu_ok; then echo "$(date) GPU not visible - stopping the queue before $ID"; exit 1; fi
  rm -rf "outputs/runs/$ID/ckpt_last.pt" 2>/dev/null   # crashed runs restart from scratch (same seed / data order)
  if [ "$KIND" = lattice ]; then CMD="python scripts/lattice/train_lattice.py $CFG"; else CMD="python scripts/train.py $CFG"; fi
  scripts/tmux/launch.sh "pcc-exp-${ID,,}" "outputs/logs/exp/${ID}_$(date +%Y%m%d_%H%M%S).log" bash -c "source env/activate.sh && $CMD"
  sleep 180
done
echo "$(date) queue done"
