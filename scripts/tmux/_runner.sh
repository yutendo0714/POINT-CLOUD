#!/usr/bin/env bash
# Internal helper for scripts/tmux/launch.sh: run "$@", tee output to $PCC_JOB_LOG,
# and write the exit code to $PCC_JOB_STATUS.
set -o pipefail
echo "[job] start $(date -Is) host=$(hostname) cmd: $*" | tee -a "$PCC_JOB_LOG"
"$@" 2>&1 | tee -a "$PCC_JOB_LOG"
code=${PIPESTATUS[0]}
echo "[job] end $(date -Is) exit=$code" | tee -a "$PCC_JOB_LOG"
echo "$code" > "$PCC_JOB_STATUS"
