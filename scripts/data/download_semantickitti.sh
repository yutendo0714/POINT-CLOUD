#!/usr/bin/env bash
# Download + extract the KITTI odometry Velodyne scans (= SemanticKITTI point clouds, sequences 00-21).
# Source: official KITTI S3 bucket (no authentication needed for the archive itself).
#
#   scripts/data/download_semantickitti.sh [DATA_ROOT]      (default: $PCC_DATA_ROOT or /dpl)
#
# Result: $DATA_ROOT/semantickitti/dataset/sequences/{00..21}/velodyne/*.bin  (float32 x,y,z,intensity)
# Split used by ELiC/RENO-style papers: train 00-10 (23,201 scans), test 11-21 (20,351 scans).
set -euo pipefail
DATA_ROOT="${1:-${PCC_DATA_ROOT:-/dpl}}"
DST="$DATA_ROOT/semantickitti"
RAW="$DST/raw"
URL_BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti"
declare -A SIZE=([data_odometry_velodyne.zip]=84786535790 [data_odometry_calib.zip]=600238)

mkdir -p "$RAW"
for f in data_odometry_calib.zip data_odometry_velodyne.zip; do
  if [ -f "$RAW/$f" ] && [ "$(stat -c %s "$RAW/$f")" = "${SIZE[$f]}" ] && [ ! -f "$RAW/$f.aria2" ]; then
    echo "[kitti] $f already complete"
    continue
  fi
  echo "[kitti] downloading $f"
  aria2c -x 16 -s 16 -k 64M -c --file-allocation=none --summary-interval=120 --console-log-level=warn \
    -d "$RAW" -o "$f" "$URL_BASE/$f"
  actual="$(stat -c %s "$RAW/$f")"
  [ "$actual" = "${SIZE[$f]}" ] || { echo "[kitti] size mismatch for $f: $actual != ${SIZE[$f]}" >&2; exit 1; }
done

if [ ! -f "$DST/.extracted" ]; then
  echo "[kitti] extracting"
  unzip -q -n "$RAW/data_odometry_calib.zip" -d "$DST"
  unzip -q -n "$RAW/data_odometry_velodyne.zip" -d "$DST"
  touch "$DST/.extracted"
fi

total=0
for s in $(seq -w 0 21); do
  n=$(find "$DST/dataset/sequences/$s/velodyne" -name '*.bin' | wc -l)
  total=$((total + n))
  echo "[kitti] seq $s: $n scans"
done
echo "[kitti] total scans: $total (expected 43552)"
