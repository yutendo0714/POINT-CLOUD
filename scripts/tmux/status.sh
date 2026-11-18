#!/usr/bin/env bash
# Show running project jobs (pcc-* tmux sessions) and the most recent job status files.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
echo "== running pcc-* sessions =="
tmux ls -F '#{session_name}  created=#{t:session_created}' 2>/dev/null | grep '^pcc-' || echo "(none)"
echo "== recent job status files (exit codes) =="
find "$ROOT/outputs/logs" -name '*.status' -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -10 | \
  while read -r _ f; do printf '%-4s %s\n' "$(cat "$f")" "${f#"$ROOT"/}"; done
