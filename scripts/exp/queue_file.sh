#!/usr/bin/env bash
# File-driven GPU queue (2026-12-09): jobs are lines "EXP-ID KIND CONFIG" in a jobs file (KIND = lattice | octree |
# cmd; for cmd, CONFIG is a bash script run as is, e.g. an evaluation);
# lines starting with # are skipped; a started job is appended to <jobs>.started, so lines can be added while the
# queue runs. Rules as queue_0156.sh: at most 2 GPU jobs (tmux sessions pcc-exp-*), no two lattice runs at once
# (memory), stop if nvidia-smi cannot see the GPU. Waits first for the session given by WAIT_FOR (default pcc-queue,
# the earlier queue) to end. Exits when no unstarted line is left after IDLE_EXIT seconds (default 6 h).
#   scripts/tmux/launch.sh pcc-queue2 outputs/logs/exp/queue2_$(date +%Y%m%d_%H%M%S).log bash scripts/exp/queue_file.sh scripts/exp/jobs_2026-12-09.txt
cd /workspace/POINT-CLOUD
JOBS_FILE=$1
STARTED="${JOBS_FILE}.started"
touch "$STARTED"
MAXJ=2
WAIT_FOR=${WAIT_FOR:-pcc-queue}
IDLE_EXIT=${IDLE_EXIT:-21600}
gpu_ok() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits >/dev/null 2>&1; }
running() { tmux ls 2>/dev/null | grep -c '^pcc-exp-'; }
lattice_running() { tmux ls 2>/dev/null | grep -q '^pcc-exp-exp-01[0-9][0-9]-lat\|^pcc-exp-exp-016[2369]\|^pcc-exp-exp-0166'; }
until ! tmux ls 2>/dev/null | grep -q "^${WAIT_FOR}:"; do sleep 60; done
idle=0
while true; do
  next=$(grep -v '^\s*#' "$JOBS_FILE" | grep -v '^\s*$' | while read -r id kind cfg; do
           grep -qx "$id" "$STARTED" || { echo "$id $kind $cfg"; break; }; done)
  if [ -z "$next" ]; then
    sleep 60; idle=$((idle + 60))
    [ "$idle" -ge "$IDLE_EXIT" ] && { echo "$(date) no jobs for $IDLE_EXIT s - queue done"; exit 0; }
    continue
  fi
  idle=0
  set -- $next; ID=$1; KIND=$2; CFG=$3
  until [ "$(running)" -lt "$MAXJ" ]; do sleep 60; done
  if [ "$KIND" = lattice ]; then until ! lattice_running; do sleep 60; done; fi
  until [ "$(running)" -lt "$MAXJ" ]; do sleep 60; done
  if ! gpu_ok; then echo "$(date) GPU not visible - stopping the queue before $ID"; exit 1; fi
  # crashed training runs restart from scratch (same seed / data order); never for cmd jobs (they may read a run's files)
  if [ "$KIND" != cmd ]; then rm -f "outputs/runs/$ID/ckpt_last.pt"; fi
  if [ "$KIND" = lattice ]; then
    SESSION="pcc-exp-${ID,,}-lat"
    CMD="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/lattice/train_lattice.py $CFG"
  elif [ "$KIND" = cmd ]; then
    SESSION="pcc-exp-${ID,,}"
    CMD="bash $CFG"
  else
    SESSION="pcc-exp-${ID,,}"
    CMD="python scripts/train.py $CFG"
  fi
  echo "$(date) start $ID ($KIND) $CFG"
  echo "$ID" >> "$STARTED"
  scripts/tmux/launch.sh "$SESSION" "outputs/logs/exp/${ID}_$(date +%Y%m%d_%H%M%S).log" bash -c "source env/activate.sh && $CMD"
  sleep 180
done
