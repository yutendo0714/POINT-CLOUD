#!/usr/bin/env bash
# Fetch single demo LiDAR frames used for quick, dataset-free analyses (docs/analysis/ANA-0001).
#   scripts/data/fetch_lidar_samples.sh [DATA_ROOT]   (default: $PCC_DATA_ROOT or /dpl)
# Sources: mmdetection3d demo data (KITTI 000008: camera-FOV-reduced HDL-64E scan;
#          nuScenes LIDAR_TOP: full HDL-32E sweep with ring index in column 5).
set -euo pipefail
DATA_ROOT="${1:-${PCC_DATA_ROOT:-/dpl}}"
DST="$DATA_ROOT/lidar_samples/mmdet3d_demo"
BASE="https://raw.githubusercontent.com/open-mmlab/mmdetection3d/main/demo/data"
mkdir -p "$DST"
fetch() {  # url  out  sha256
  if [ ! -f "$DST/$2" ]; then curl -sSfL --max-time 120 -o "$DST/$2" "$1"; fi
  echo "$3  $DST/$2" | sha256sum -c -
}
fetch "$BASE/kitti/000008.bin" kitti_000008.bin \
  3b9de6cc966534900f6a1bdc93b21772e47a334eb2ef18082021956520d902d1
fetch "$BASE/nuscenes/n015-2018-07-24-11-22-45%2B0800__LIDAR_TOP__1532402927647951.pcd.bin" nusc_lidar_top.pcd.bin \
  5f8f9b1b199ceff7d41cd319021a7a7b02dcd44d41f622a9e65a6a4a6be3cbdb
