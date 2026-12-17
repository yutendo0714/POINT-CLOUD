#!/usr/bin/env bash
# File-driven GPU queue (2026-12-09): jobs are lines "EXP-ID KIND CONFIG" in a jobs file (KIND = lattice | octree |
# cmd; for cmd, CONFIG is a bash script run as is, e.g. an evaluation); lines starting with # are skipped; a started job
# is appended to <jobs>.started, so lines can be added or reordered while the queue runs.
# Rules as queue_0156.sh: at most 2 GPU jobs (tmux sessions pcc-exp-*), no two lattice runs at once (memory), stop if
# nvidia-smi cannot see the GPU. When a slot is free, the first unstarted line that can run now is started (a lattice
# line waits while another lattice run is on, and later octree / cmd lines may start meanwhile). The jobs file is read
# after the slot frees, so late edits count (the first version picked the next line before waiting for the slot).
# Waits first for the session WAIT_FOR (default pcc-queue) to end; exits after IDLE_EXIT seconds (default 6 h) without
# unstarted lines.
#   scripts/tmux/launch.sh pcc-queue2 outputs/logs/exp/queue2_$(date +%Y%m%d_%H%M%S).log bash scripts/exp/queue_file.sh scripts/exp/jobs_2026-12-09.txt
cd /workspace/POINT-CLOUD
JOBS_FILE=$1
STARTED="${JOBS_FILE}.started"
touch "$STARTED"
MAXJ=2
WAIT_FOR=${WAIT_FOR:-pcc-queue}
IDLE_EXIT=${IDLE_EXIT:-21600}
gpu_ok() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits >/dev/null 2>&1; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
# free memory a job needs before it starts (2026-12-10: 0181 / 0180, ~8.8 GB, ran out of memory next to the AnyPcc
# fine-tuning, 6.8 GB; the other way round is as tight: a fine-tuning next to a lattice run leaves ~0.4 GB, so other jobs
# need 8 GB (a lattice run leaves 7.5-7.9 GB) - two fine-tunings still fit, ~9.1 GB free next to one)
# small: training runs that need little memory (ELiC on nuScenes: 0.8 GB, 2026-12-11) - they may run next to a lattice run
need_mb() { case "$1" in lattice) echo 9500;; small) echo 2000;; *) echo 8000;; esac; }
running() { tmux ls 2>/dev/null | grep -c '^pcc-exp-'; }
# any lattice session (2026-12-10: the pattern missed "0173b-lat", so 0181 / 0180 started next to it and ran out of memory)
lattice_running() { tmux ls 2>/dev/null | grep -q '^pcc-exp-[a-z0-9-]*-lat:\|^pcc-exp-exp-016[2369]:\|^pcc-exp-exp-0166:'; }
exclusive_running() { tmux ls 2>/dev/null | grep -q '^pcc-exp-ana-[a-z0-9-]*-lat:'; }
pick() {   # the first unstarted line that can start now
  grep -v '^\s*#' "$JOBS_FILE" | grep -v '^\s*$' | while read -r id kind cfg; do
    grep -qx "$id" "$STARTED" && continue
    if [ "$kind" = lattice ] && lattice_running; then continue; fi
    # 2026-12-17: a cmd job whose ID ends in -lat (timing / profiling, "alone on the GPU", session pcc-exp-ana-...-lat)
    # starts only when no other job runs, and nothing starts next to it (before, a second -lat cmd job started next to
    # one and overlapped a timing run)
    if exclusive_running; then continue; fi
    if [ "$kind" = cmd ]; then case "$id" in *-lat) [ "$(running)" -gt 0 ] && continue;; esac; fi
    if [ "$(running)" -gt 0 ] && [ "$(gpu_free_mb)" -lt "$(need_mb "$kind")" ]; then continue; fi
    echo "$id $kind $cfg"; break
  done
}
pending() { grep -v '^\s*#' "$JOBS_FILE" | grep -v '^\s*$' | while read -r id kind cfg; do grep -qx "$id" "$STARTED" || echo "$id"; done | wc -l; }
until ! tmux ls 2>/dev/null | grep -q "^${WAIT_FOR}:"; do sleep 60; done
idle=0
while true; do
  until [ "$(running)" -lt "$MAXJ" ]; do sleep 60; done
  next=$(pick)
  if [ -z "$next" ]; then
    if [ "$(pending)" -eq 0 ]; then
      idle=$((idle + 60))
      [ "$idle" -ge "$IDLE_EXIT" ] && { echo "$(date) no jobs for $IDLE_EXIT s - queue done"; exit 0; }
    fi
    sleep 60
    continue
  fi
  idle=0
  set -- $next; ID=$1; KIND=$2; CFG=$3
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
