#!/usr/bin/env bash
# EXP-0055: ELiC (official) + SparsePCGC's offset network (official), applied after decoding - no training.
# Same bitstreams as ELiC (EXP-0054's ELiC runs), refined reconstruction; scored on the same frames as EXP-0054.
#   scripts/tmux/launch.sh pcc-exp0055 outputs/logs/eval/EXP-0055_<ts>.log scripts/exp/exp0055_elic_plus_offset.sh
# GPU: holds outputs/queue/holds/EXP-0055 from the start, so the training that EXP-0054 kept waiting keeps
# waiting until this GPU part is done too.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
EXP=EXP-0055
R54=outputs/runs/EXP-0054
R=outputs/runs/$EXP
mkdir -p outputs/queue/holds "$R"
# SCORE_ONLY=1: the refined clouds exist already -> no GPU, no hold; only (re-)score after EXP-0054
SCORE_ONLY="${SCORE_ONLY:-0}"
if [ "$SCORE_ONLY" != 1 ]; then
  touch outputs/queue/holds/$EXP
  trap 'rm -f outputs/queue/holds/EXP-0055; echo "[EXP-0055] $(date -Is) hold released"' EXIT
fi
fails=()
step() {
  local name="$1"; shift
  echo "[$EXP] $(date -Is) >>> $name"
  "$@"; local code=$?
  echo "[$EXP] $(date -Is) <<< $name exit=$code"
  [ "$code" -eq 0 ] || fails+=("$name")
  return 0
}

L54=$(ls -t outputs/logs/eval/EXP-0054_*.log | head -1)
if [ "$SCORE_ONLY" != 1 ]; then
  echo "[$EXP] $(date -Is) waiting for the GPU part of EXP-0054 ($L54)"
  until grep -q "hold released" "$L54"; do sleep 60; done
  ME_PY="$ROOT/.venv-me/bin/python"
  step refine_kitti "$ME_PY" scripts/eval/offset_refine.py --src $R54/KITTI_q1mm --dst $R/KITTI_q1mm
  step refine_ford  "$ME_PY" scripts/eval/offset_refine.py --src $R54/Ford --dst $R/Ford
  rm -f outputs/queue/holds/$EXP; echo "[$EXP] $(date -Is) hold released (GPU part done)"
fi
echo "[$EXP] $(date -Is) waiting for EXP-0054 to finish ($L54)"

# wait for EXP-0054's own scoring (it writes the rebuilt no-offset clouds), then score all codecs together
until [ -f "${L54%.log}.status" ]; do sleep 60; done
# shellcheck disable=SC1091
source env/activate.sh
step score_kitti python scripts/eval/rd_same_frames.py --exp-id $EXP --tag KITTI --ref spcgc --anchor ELiC --workers 6 \
  --sparsepcgc SparsePCGC+offset=$R54/spcgc_kitti_offset_data110.csv \
  --sparsepcgc-nooffset SparsePCGC=$R54/spcgc_kitti_offset_data110.csv \
  --elic ELiC=$R54/KITTI_q1mm ELiC+offset=$R/KITTI_q1mm
for ref in spcgc input; do
  step score_ford_$ref python scripts/eval/rd_same_frames.py --exp-id $EXP --tag Ford --ref $ref --anchor ELiC --workers 6 \
    --sparsepcgc SparsePCGC+offset=$R54/spcgc_ford_offset_data60.csv \
    --sparsepcgc-nooffset SparsePCGC=$R54/spcgc_ford_offset_data60.csv \
    --elic ELiC=$R54/Ford ELiC+offset=$R/Ford
done
echo "[$EXP] $(date -Is) finished; failed steps: ${fails[*]:-none}"
[ ${#fails[@]} -eq 0 ]
