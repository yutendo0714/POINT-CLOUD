#!/usr/bin/env bash
# Queue of 2026-12-07 17:40 (replaces queue_after_reboot.sh; 0149 done, 0143 / 0142 running): EXP-0155 (L10: the
# ray prior with the firing lattice inferred by the decoder, ANA-0014) first, then the rest of the earlier queue.
# At most 2 jobs at once; stops if nvidia-smi cannot see the GPU.
cd /workspace/POINT-CLOUD
MAXJ=2
gpu_ok() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits >/dev/null 2>&1; }
running() { tmux ls 2>/dev/null | grep -c '^pcc-exp-'; }
JOBS=(
  "EXP-0155 octree configs/experiments/EXP-0155_ft0123_ray_prior_decoder.yaml"
  "EXP-0151 lattice configs/lattice/EXP-0151_lattice_raster_graph_voxseg.yaml"
  "EXP-0146 lattice configs/lattice/EXP-0146_lattice_raster_graph_planes.yaml"
  "EXP-0154 lattice configs/lattice/EXP-0154_lattice_raster_graph_selfsim.yaml"
  "EXP-0152 lattice configs/lattice/EXP-0152_lattice_wide_anchors_voxseg.yaml"
  "EXP-0153 octree configs/experiments/EXP-0153_dev_W1_parity_k5_cone.yaml"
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
