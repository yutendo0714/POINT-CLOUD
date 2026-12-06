#!/usr/bin/env bash
# Run the *unmodified* SparsePCGC test script (third_party/SparsePCGC/test/test_ours_sparse.py) with the
# authors' checkpoints (/dpl/sparsepcgc/ckpts, see scripts/data/download_sparsepcgc_assets.sh).
#   scripts/eval/sparsepcgc_upstream.sh <EXP-ID> <run name> <mode: lossless|lossy_gpcc> <input dir> [--offset]
# Results: outputs/runs/<EXP-ID>/<run name>_data<N>.csv, codec files in outputs/runs/<EXP-ID>/codec/<run name>/.
# Runs from a copy in outputs/work/SparsePCGC (the upstream tree stays untouched). The copy gets the exec bit
# on extension/pc_error_d (shipped without it) and one torch-1.13 device fix (below). Uses the .venv-me environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="$1"; NAME="$2"; MODE="$3"; DATA="$(cd "$4" && pwd)"; shift 4   # absolute: the script runs from the copy
CK=/dpl/sparsepcgc/ckpts
WORK="$ROOT/outputs/work/SparsePCGC"
mkdir -p "$WORK"
# no --delete: several runs may use the copy at the same time
rsync -a --exclude .git --exclude __pycache__ "$ROOT/third_party/SparsePCGC/" "$WORK/"
chmod +x "$WORK/extension/pc_error_d"   # same binary as ELiC's third_party/pc_error_d
# torch >= 1.13 no longer indexes a CPU tensor with CUDA indices (older torch moved them implicitly); upstream's
# sort_sparse_tensor relies on it. Same values: index on the CPU with the indices moved there.
sed -i 's|features=sparse_tensor.F.cpu()\[indices\],|features=sparse_tensor.F.cpu()[indices.cpu()],|' \
  "$WORK/data_utils/sparse_tensor.py"
grep -q 'F.cpu()\[indices.cpu()\]' "$WORK/data_utils/sparse_tensor.py" || { echo "[sparsepcgc] patch failed"; exit 1; }
OUT="$ROOT/outputs/runs/$EXP"
mkdir -p "$OUT"
# shellcheck disable=SC1091
source "$ROOT/.venv-me/bin/activate"
cd "$WORK"
echo "[sparsepcgc] $(date -Is) $NAME mode=$MODE data=$DATA extra=$*"
python test/test_ours_sparse.py --mode="$MODE" --filedir="$DATA" \
  --ckptdir_low="$CK/sparse_low/epoch_last.pth" --ckptdir_high="$CK/sparse_high/epoch_last.pth" \
  --ckptdir_offset="$CK/sparse_offset/epoch_last.pth" --outdir="$OUT/codec" --resultdir="$OUT" \
  --prefix="$NAME" "$@"
echo "[sparsepcgc] $(date -Is) done: $(ls "$OUT"/"$NAME"_data*.csv)"
