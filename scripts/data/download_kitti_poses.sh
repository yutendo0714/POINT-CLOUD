#!/usr/bin/env bash
# KITTI odometry ground-truth poses (sequences 00-10; camera-0 frame, one 3x4 row-major matrix per scan), official S3.
# Used by the temporal first pass (G14, ADR-0013). New directory, existing datasets are not touched.
#   scripts/data/download_kitti_poses.sh [/dpl]  ->  /dpl/kitti_odometry_poses/dataset/poses/{00..10}.txt
set -euo pipefail
DATA_ROOT="${1:-${PCC_DATA_ROOT:-/dpl}}"
DST="$DATA_ROOT/kitti_odometry_poses"
URL="https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip"
mkdir -p "$DST/raw"
if [ ! -f "$DST/raw/data_odometry_poses.zip" ]; then
  curl -fsSL --retry 3 -o "$DST/raw/data_odometry_poses.zip.part" "$URL"
  mv "$DST/raw/data_odometry_poses.zip.part" "$DST/raw/data_odometry_poses.zip"
fi
unzip -q -n "$DST/raw/data_odometry_poses.zip" -d "$DST"
ls "$DST/dataset/poses" | head -n 12
