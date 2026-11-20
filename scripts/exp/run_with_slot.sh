#!/usr/bin/env bash
# Run a one-off GPU command in a slot lent by the training queues (see scripts/exp/gpu_slot.sh).
#   scripts/tmux/launch.sh pcc-<name> outputs/logs/eval/<name>_<ts>.log \
#       scripts/exp/run_with_slot.sh <NAME> <NEED_MIB> -- <cmd> [args...]
# Waits until a starting training run has claimed the reservation (so a whole slot is free), runs the command
# in the main environment, then returns the slot (also on failure).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
NAME="$1"; NEED="$2"; shift 2
[ "${1:-}" = "--" ] && shift
# shellcheck disable=SC1091
source scripts/exp/gpu_slot.sh
gpu_slot_reserve "$NAME" "$NEED" --claimed
# shellcheck disable=SC1091
source env/activate.sh
echo "[run_with_slot] $(date -Is) $NAME: $*"
"$@"
code=$?
echo "[run_with_slot] $(date -Is) $NAME exit=$code"
exit $code
