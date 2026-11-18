#!/usr/bin/env bash
# Launch a long-running job in a detached tmux session (one session per job).
#
#   scripts/tmux/launch.sh <session> <log-file> <command> [args...]
#
# - The session exists exactly while the job runs (it closes when the command exits).
# - stdout/stderr are appended to <log-file>; the exit code is written to <log-file without .log>.status
# - Session names use the "pcc-" prefix so they never collide with unrelated tmux sessions.
# Attach with: tmux attach -t <session>   (detach: Ctrl-b d)
set -euo pipefail

if [ $# -lt 3 ]; then
  echo "usage: $0 <session> <log-file> <command> [args...]" >&2
  exit 2
fi
session="$1"; log="$2"; shift 2
case "$session" in pcc-*) ;; *) echo "session name must start with 'pcc-'" >&2; exit 2 ;; esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$(dirname "$log")"
log="$(cd "$(dirname "$log")" && pwd)/$(basename "$log")"
status="${log%.log}.status"
rm -f "$status"

if tmux has-session -t "=$session" 2>/dev/null; then
  echo "tmux session '$session' already exists" >&2
  exit 1
fi

tmux new-session -d -s "$session" -c "$ROOT" \
  -e PCC_JOB_LOG="$log" -e PCC_JOB_STATUS="$status" \
  "$ROOT/scripts/tmux/_runner.sh" "$@"
echo "launched tmux session '$session'  log=$log  status=$status"
