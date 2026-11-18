#!/usr/bin/env bash
# Run several training configs one after another (one tmux session = one queue).
#   scripts/tmux/launch.sh pcc-q1 outputs/logs/exp/queue1.log scripts/exp/run_queue.sh cfgA.yaml cfgB.yaml ...
# Each config logs to outputs/logs/exp/<config-stem>.log and writes <config-stem>.status (exit code).
# A failing config does not stop the queue.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source env/activate.sh
for cfg in "$@"; do
  stem="$(basename "$cfg" .yaml)"
  log="outputs/logs/exp/${stem}.log"
  echo "[queue] $(date -Is) start $cfg -> $log"
  python scripts/train.py "$cfg" >>"$log" 2>&1
  code=$?
  echo "$code" > "outputs/logs/exp/${stem}.status"
  echo "[queue] $(date -Is) end $cfg exit=$code"
done
