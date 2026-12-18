#!/usr/bin/env bash
# SemanticKITTI point-wise labels (sequences 00-10; one uint32 per point: semantic class in the lower 16 bits, instance in
# the upper 16), official site (data_odometry_labels.zip, 179 MB, CC BY-NC-SA 4.0). For analyses only (which classes
# carry the bits); the codecs never read them. New directory, existing datasets are not touched.
#   scripts/data/download_semantickitti_labels.sh [/dpl]  ->  /dpl/semantickitti_labels/dataset/sequences/{00..10}/labels/*.label
set -euo pipefail
DATA_ROOT="${1:-${PCC_DATA_ROOT:-/dpl}}"
DST="$DATA_ROOT/semantickitti_labels"
URL="https://www.semantic-kitti.org/assets/data_odometry_labels.zip"
mkdir -p "$DST/raw"
if [ ! -f "$DST/raw/data_odometry_labels.zip" ]; then
  curl -fsSL --retry 3 -o "$DST/raw/data_odometry_labels.zip.part" "$URL"
  mv "$DST/raw/data_odometry_labels.zip.part" "$DST/raw/data_odometry_labels.zip"
fi
unzip -q -n "$DST/raw/data_odometry_labels.zip" -d "$DST"
ls "$DST/dataset/sequences" | head -n 12
