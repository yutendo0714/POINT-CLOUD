#!/usr/bin/env bash
# Queue of 2026-12-08 (restarted 23:55: + EXP-0169, the test-protocol training of 0161 (ADR-0014 headline), before 0166; restarted 22:34: + EXP-0166, laser-parity order on 0143, HB-128 / L07; restarted 21:35: TEST-A-REPRO matched EXP-0002 exactly; 0163 died of OOM next to 0162 - two
# temporal + lateral lattice runs (8.6 GiB each) do not fit together - so 0163 waits for 0162, then 0164.
# Restarted 21:00, ADR-0014: the octree runs move onto plain ELiC A - a reproducibility check of A,
# 0162, 0163, then 0165 / 0164 from scratch on A; 0158 (on 0123) is not run. Restarted 19:50: 0157 running -> 0162, 0163 (+ feedback), 0158; restarted 13:55: 0156 / 0159 / 0160 done, 0161 and 0153 running): EXP-0157, then the combination
# EXP-0162 (temporal + learned lateral + Kalman), then 0158. Earlier versions: new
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
  "EXP-0163 lattice configs/lattice/EXP-0163_lattice_combo_feedback.yaml"
  "EXP-0164 octree configs/experiments/EXP-0164_dev_A_cone.yaml"
  "EXP-0169 lattice configs/lattice/EXP-0169_lattice_test_protocol.yaml"
  "EXP-0166 lattice configs/lattice/EXP-0166_lattice_anchors_interleave2.yaml"
)
for j in "${JOBS[@]}"; do
  set -- $j; ID=$1; KIND=$2; CFG=$3
  until [ "$(running)" -lt "$MAXJ" ]; do sleep 60; done
  if [ "$KIND" = lattice ]; then until ! tmux ls 2>/dev/null | grep -q '^pcc-exp-exp-016[2369]'; do sleep 60; done; fi
  if ! gpu_ok; then echo "$(date) GPU not visible - stopping the queue before $ID"; exit 1; fi
  rm -rf "outputs/runs/$ID/ckpt_last.pt" 2>/dev/null   # crashed runs restart from scratch (same seed / data order)
  if [ "$KIND" = lattice ]; then CMD="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/lattice/train_lattice.py $CFG"; else CMD="python scripts/train.py $CFG"; fi
  scripts/tmux/launch.sh "pcc-exp-${ID,,}" "outputs/logs/exp/${ID}_$(date +%Y%m%d_%H%M%S).log" bash -c "source env/activate.sh && $CMD"
  sleep 180
done
echo "$(date) queue done"
