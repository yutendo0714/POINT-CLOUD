#!/usr/bin/env bash
# ANA-0004: G-PCC anchor sensitivity (CPU only, low priority). Runs one after another:
#   KITTI 110 frames: bundled ELiC/RENO cfg but duplicate points kept (mergeDuplicatedPoints=0)
#   Ford 60 frames (EXP-0054 inputs, 1 mm MPEG ply): bundled cfg (merge on), and with duplicates kept
set -u
cd "$(dirname "$0")/../.."
source env/activate.sh
A=(nice -n 19 python scripts/eval/gpcc_anchor.py --workers 2)
KITTI=(--seqs test --stride 50 --max-frame 450)
FORD=(--input-glob "outputs/runs/EXP-0054/inputs/Ford/*.ply")   # quoted: expanded by the script, not the shell
fails=()
run() {  # run <name> <cmd...>; skipped when outputs/runs/ANA-0004-<name>/summary.csv exists
  local name=$1; shift
  if [ -f "outputs/runs/ANA-0004-$name/summary.csv" ]; then echo "[ANA-0004] skip $name (done)"; return; fi
  echo "[ANA-0004] $(date -Is) >>> $name"; "$@" || fails+=("$name")
}
run v23-keepdup "${A[@]}" --exp-id ANA-0004-v23-keepdup "${KITTI[@]}" --tmc3-arg=--mergeDuplicatedPoints=0
run v23-ford "${A[@]}" --exp-id ANA-0004-v23-ford "${FORD[@]}"
run v23-ford-keepdup "${A[@]}" --exp-id ANA-0004-v23-ford-keepdup "${FORD[@]}" --tmc3-arg=--mergeDuplicatedPoints=0
echo "[ANA-0004] $(date -Is) finished; failed: ${fails[*]:-none}"
[ ${#fails[@]} -eq 0 ]
