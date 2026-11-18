#!/usr/bin/env bash
# Wait until tmux session <session> has ended, then run a training queue (keeps <= 3 trainings on the GPU).
#   scripts/tmux/launch.sh pcc-q4 outputs/logs/exp/queue4.log scripts/exp/after_session.sh pcc-q2 cfgA.yaml ...
set -uo pipefail
session="$1"; shift
while tmux has-session -t "=$session" 2>/dev/null; do sleep 60; done
echo "[after] $(date -Is) $session ended -> starting queue: $*"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_queue.sh" "$@"
