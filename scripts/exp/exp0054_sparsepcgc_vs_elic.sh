#!/usr/bin/env bash
# EXP-0054: SparsePCGC (TPAMI 2022, official checkpoints) vs ELiC (official checkpoints) on the same frames,
# scored with the same metric (scripts/eval/rd_same_frames.py); also the EXP-0055 comparison (ELiC + SparsePCGC's
# offset network). Run 3 (2026-11-21): SparsePCGC through scripts/eval/sparsepcgc_codec.py - upstream's coder
# classes, step by step as test_ours_sparse.py lossy_gpcc, without the metric inside the coding loop (checked
# identical to the upstream script: bits and decoded clouds, with and without offset, on the smoke frame).
#   scripts/tmux/launch.sh pcc-exp0054 outputs/logs/eval/EXP-0054_<ts>.log scripts/exp/exp0054_sparsepcgc_vs_elic.sh
# GPU: one slot is lent through the legacy hold outputs/queue/hold (only EXP-0021, already waiting on it with the
# old scripts/train.py, honours it); released after the GPU part and on exit.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
EXP=EXP-0054
R=outputs/runs/$EXP
R55=outputs/runs/EXP-0055
KITTI=$R/inputs/KITTI_q1mm   # SparsePCGC's KITTI test frames: seq 11-21, every 50th frame (110), 1 mm
FORD=$R/inputs/Ford          # Ford_02 + Ford_03 (60); Ford_01 is the training sequence of ELiC's Ford model
NEED_MIB="${NEED_MIB:-4500}"
trap 'rm -f outputs/queue/hold; echo "[$EXP] $(date -Is) hold released"' EXIT
fails=()
step() {  # step <name> <cmd...>: log, run, keep going on failure
  local name="$1"; shift
  echo "[$EXP] $(date -Is) >>> $name"
  "$@"; local code=$?
  echo "[$EXP] $(date -Is) <<< $name exit=$code"
  [ "$code" -eq 0 ] || fails+=("$name")
  return 0
}
gpu_free() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $2-$1}'; }
echo "[$EXP] inputs: KITTI $(ls "$KITTI" | wc -l) frames, Ford $(ls "$FORD" | wc -l) frames"
echo "[$EXP] $(date -Is) waiting for >= ${NEED_MIB} MiB free GPU memory (now $(gpu_free))"
until [ "$(gpu_free)" -ge "$NEED_MIB" ]; do sleep 60; done
ME_PY="$ROOT/.venv-me/bin/python"

# 1) SparsePCGC, sequential (a second process does not fit next to the KITTI one and the two trainings)
step spcgc_kitti "$ME_PY" scripts/eval/sparsepcgc_codec.py --inputs "$KITTI/*.ply" --out $R/spcgc/KITTI_q1mm
step spcgc_ford "$ME_PY" scripts/eval/sparsepcgc_codec.py --inputs "$FORD/*.ply" --out $R/spcgc/Ford
step spcgc_kitti_lossless scripts/eval/sparsepcgc_upstream.sh $EXP spcgc_kitti_lossless lossless $KITTI
# 2) ELiC ran in run 1 (outputs/runs/EXP-0054/{KITTI_q1mm,Ford}; lossless at every posQ)
rm -f outputs/queue/hold; echo "[$EXP] $(date -Is) hold released (GPU part done)"

# 3) same-frame scoring (CPU, cached pc_error): EXP-0054 = ELiC vs SparsePCGC; EXP-0055 adds ELiC + offset
# shellcheck disable=SC1091
source env/activate.sh
for exp in EXP-0054 EXP-0055; do
  extra_k=(); extra_f=()
  [ $exp = EXP-0055 ] && extra_k=(ELiC+offset=$R55/KITTI_q1mm) && extra_f=(ELiC+offset=$R55/Ford)
  step score_${exp}_kitti python scripts/eval/rd_same_frames.py --exp-id $exp --tag KITTI --ref spcgc \
    --ref-dir $R/spcgc/KITTI_q1mm/ref --anchor ELiC --workers 6 \
    --elic ELiC=$R/KITTI_q1mm SparsePCGC=$R/spcgc/KITTI_q1mm/nooffset SparsePCGC+offset=$R/spcgc/KITTI_q1mm/offset "${extra_k[@]}"
  step score_${exp}_ford_spcgc python scripts/eval/rd_same_frames.py --exp-id $exp --tag Ford --ref spcgc \
    --ref-dir $R/spcgc/Ford/ref --anchor ELiC --workers 6 \
    --elic ELiC=$R/Ford SparsePCGC=$R/spcgc/Ford/nooffset SparsePCGC+offset=$R/spcgc/Ford/offset "${extra_f[@]}"
  step score_${exp}_ford_input python scripts/eval/rd_same_frames.py --exp-id $exp --tag Ford --ref input \
    --anchor ELiC --workers 6 \
    --elic ELiC=$R/Ford SparsePCGC=$R/spcgc/Ford/nooffset SparsePCGC+offset=$R/spcgc/Ford/offset "${extra_f[@]}"
done
echo "[$EXP] $(date -Is) finished; failed steps: ${fails[*]:-none}"
[ ${#fails[@]} -eq 0 ]
