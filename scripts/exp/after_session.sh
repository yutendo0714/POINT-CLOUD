#!/usr/bin/env bash
# Wait until tmux session <session> has ended, then run a training queue (keeps <= 3 trainings on the GPU).
#   scripts/tmux/launch.sh pcc-q4 outputs/logs/exp/queue4.log scripts/exp/after_session.sh pcc-q2 cfgA.yaml ...
#   ... after_session.sh pcc-q2 --clear-skip EXP-0031,EXP-0032 cfgA.yaml ...
# --clear-skip removes deferral markers (outputs/queue/skip/<ID>) once <session> is over, so experiments that
# the earlier queue passed over are run by this one.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
session="$1"; shift
clear=""
if [ "${1:-}" = "--clear-skip" ]; then clear="$2"; shift 2; fi
while tmux has-session -t "=$session" 2>/dev/null; do sleep 60; done
for id in ${clear//,/ }; do rm -f "$ROOT/outputs/queue/skip/$id" && echo "[after] cleared deferral of $id"; done
echo "[after] $(date -Is) $session ended -> starting queue: $*"
exec "$ROOT/scripts/exp/run_queue.sh" "$@"
