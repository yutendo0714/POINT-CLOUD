#!/usr/bin/env bash
# EXP-0054: SparsePCGC (TPAMI 2022, official checkpoints) vs ELiC (official checkpoints) on the same frames,
# scored with the same metric (scripts/eval/rd_same_frames.py). Both codecs run through their unmodified
# upstream test scripts.
#   scripts/tmux/launch.sh pcc-exp0054 outputs/logs/eval/EXP-0054_<ts>.log scripts/exp/exp0054_sparsepcgc_vs_elic.sh
# GPU: the three trainings fill the 16 GB card, so this waits until outputs/queue/hold has kept the next queued
# training from starting and enough memory is free; the hold is always released on exit.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
EXP=EXP-0054
R=outputs/runs/$EXP
KITTI=$R/inputs/KITTI_q1mm   # SparsePCGC's KITTI test frames: seq 11-21, every 50th frame (110), 1 mm
FORD=$R/inputs/Ford          # Ford_02 + Ford_03 (60); Ford_01 is the training sequence of ELiC's Ford model
SMOKE=outputs/runs/$EXP-smoke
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

mkdir -p "$KITTI" "$FORD"
for f in /dpl/sparsepcgc/testdata/KITTI_q1mm/*/velodyne/*.ply; do
  s=$(basename "$(dirname "$(dirname "$f")")"); ln -sfn "$f" "$KITTI/${s}_$(basename "$f")"   # unique names
done
for f in /dpl/sparsepcgc/testdata/Ford/Ford_0[23]_q_1mm/*.ply; do ln -sfn "$f" "$FORD/"; done
echo "[$EXP] inputs: KITTI $(ls "$KITTI" | wc -l) frames, Ford $(ls "$FORD" | wc -l) frames"

[ -f outputs/queue/hold ] || touch outputs/queue/hold
echo "[$EXP] $(date -Is) waiting for >= ${NEED_MIB} MiB free GPU memory (now $(gpu_free))"
until [ "$(gpu_free)" -ge "$NEED_MIB" ]; do sleep 60; done
echo "[$EXP] $(date -Is) GPU free: $(gpu_free) MiB"
ME_PY="$ROOT/.venv-me/bin/python"

# 0) smoke checks on one subsampled frame: pipeline + the rebuilt no-offset decoding == upstream no-offset run
step smoke_offset   scripts/eval/sparsepcgc_upstream.sh $EXP-smoke smoke_offset lossy_gpcc $SMOKE/inputs/KITTI_smoke --offset
step smoke_nooffset scripts/eval/sparsepcgc_upstream.sh $EXP-smoke smoke_nooffset lossy_gpcc $SMOKE/inputs/KITTI_smoke
step smoke_rebuild  "$ME_PY" scripts/eval/rd_same_frames.py --exp-id $EXP-smoke --tag smoke --rebuild-only --anchor x \
  --sparsepcgc-nooffset rebuilt=$SMOKE/smoke_offset_data1.csv
step smoke_compare  "$ME_PY" - "$SMOKE/codec/smoke_nooffset" "$SMOKE/codec/smoke_offset_nooffset-rebuilt" <<'EOF'
import sys, glob, os
import numpy as np, open3d as o3d
a_dir, b_dir = sys.argv[1], sys.argv[2]
files = sorted(f for f in glob.glob(f"{a_dir}/*_R[0-9].ply"))
ok = True
for fa in files:
    fb = os.path.join(b_dir, os.path.basename(fa))
    pa = np.unique(np.asarray(o3d.io.read_point_cloud(fa).points), axis=0)
    pb = np.unique(np.asarray(o3d.io.read_point_cloud(fb).points), axis=0)
    same = pa.shape == pb.shape and np.array_equal(pa, pb)
    ok &= same
    print(os.path.basename(fa), pa.shape[0], pb.shape[0], "identical" if same else "DIFFERENT")
print("rebuilt no-offset == upstream no-offset:", ok)
sys.exit(0 if ok and files else 1)
EOF

# 1) SparsePCGC, unmodified test script (.venv-me)
step spcgc_kitti_offset    scripts/eval/sparsepcgc_upstream.sh $EXP spcgc_kitti_offset lossy_gpcc $KITTI --offset
step spcgc_ford_offset     scripts/eval/sparsepcgc_upstream.sh $EXP spcgc_ford_offset lossy_gpcc $FORD --offset
step spcgc_kitti_lossless  scripts/eval/sparsepcgc_upstream.sh $EXP spcgc_kitti_lossless lossless $KITTI

# 2) ELiC, unmodified upstream compress/decompress/eval (main .venv)
# shellcheck disable=SC1091
source env/activate.sh
# (a re-run of the chain keeps finished ELiC runs: they do not depend on the SparsePCGC steps)
[ -f $R/KITTI_q1mm/summary.csv ] && echo "[$EXP] ELiC KITTI already done" || \
step elic_kitti python scripts/eval/elic_upstream_rd.py --exp-id $EXP --dataset KITTI_q1mm --input-glob "$ROOT/$KITTI/*.ply" \
  --posq 4 8 16 32 64 128 256 512
[ -f $R/Ford/summary.csv ] && echo "[$EXP] ELiC Ford already done" || \
step elic_ford  python scripts/eval/elic_upstream_rd.py --exp-id $EXP --dataset Ford --input-glob "$ROOT/$FORD/*.ply" \
  --posq 4 8 16 32 64 128 256 512

# the GPU part is over: let the queued training start
rm -f outputs/queue/hold; echo "[$EXP] $(date -Is) hold released (GPU part done)"

# 3) same-frame scoring (CPU): rebuild no-offset clouds in .venv-me, then score everything in the main .venv
step rebuild_nooffset "$ME_PY" scripts/eval/rd_same_frames.py --exp-id $EXP --tag rebuild --rebuild-only --anchor x \
  --sparsepcgc-nooffset a=$R/spcgc_kitti_offset_data110.csv b=$R/spcgc_ford_offset_data60.csv --workers 6
step score_kitti python scripts/eval/rd_same_frames.py --exp-id $EXP --tag KITTI --ref spcgc --anchor ELiC --workers 6 \
  --sparsepcgc SparsePCGC+offset=$R/spcgc_kitti_offset_data110.csv \
  --sparsepcgc-nooffset SparsePCGC=$R/spcgc_kitti_offset_data110.csv --elic ELiC=$R/KITTI_q1mm
for ref in spcgc input; do
  step score_ford_$ref python scripts/eval/rd_same_frames.py --exp-id $EXP --tag Ford --ref $ref --anchor ELiC --workers 6 \
    --sparsepcgc SparsePCGC+offset=$R/spcgc_ford_offset_data60.csv \
    --sparsepcgc-nooffset SparsePCGC=$R/spcgc_ford_offset_data60.csv --elic ELiC=$R/Ford
done

echo "[$EXP] $(date -Is) finished; failed steps: ${fails[*]:-none}"
[ ${#fails[@]} -eq 0 ]
