#!/usr/bin/env bash
# SparsePCGC (NJUVISION, TPAMI 2022) public assets from the authors' NJU Box shares (README links):
#   pretrained checkpoints (ckpts.zip) and test data (KITTI*, Ford* zips).
#   scripts/data/download_sparsepcgc_assets.sh [DATA_ROOT]     (default: $PCC_DATA_ROOT or /dpl)
# Result: $DATA_ROOT/sparsepcgc/{raw/*.zip, ckpts/, testdata/<name>/}
set -euo pipefail
DATA_ROOT="${1:-${PCC_DATA_ROOT:-/dpl}}"
DST="$DATA_ROOT/sparsepcgc"
RAW="$DST/raw"
mkdir -p "$RAW" "$DST/testdata"
dl() {  # url out
  [ -s "$RAW/$2" ] || curl -sSfL --retry 3 --max-time 3600 -o "$RAW/$2" "$1"
  echo "[sparsepcgc] $2 $(stat -c %s "$RAW/$2") bytes"
}
dl "https://box.nju.edu.cn/f/3bf11a6700fd4466be5c/?dl=1" ckpts.zip
for f in KITTI KITTI_float32 KITTI_q1mm KITTI_q2cm Ford Ford_q2cm; do
  dl "https://box.nju.edu.cn/d/80f52336bbf04ab1a9a6/files/?p=%2F$f.zip&dl=1" "$f.zip"
done
[ -d "$DST/ckpts" ] || unzip -q -n "$RAW/ckpts.zip" -d "$DST"
for f in KITTI KITTI_float32 KITTI_q1mm KITTI_q2cm Ford Ford_q2cm; do
  [ -f "$DST/testdata/.extracted_$f" ] && continue
  unzip -q -n "$RAW/$f.zip" -d "$DST/testdata"
  touch "$DST/testdata/.extracted_$f"
done
find "$DST" -maxdepth 3 -type d | sort | head -40
for d in "$DST"/testdata/*/; do echo "[sparsepcgc] $(basename "$d"): $(find "$d" -type f | wc -l) files"; done
