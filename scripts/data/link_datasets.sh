#!/usr/bin/env bash
# (Re)create the data/ symlinks that point into $PCC_DATA_ROOT (default /dpl).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${PCC_DATA_ROOT:-/dpl}"
link() {  # name  target
  # 2026-12-15: leave a link that already points to its target alone - re-creating it (ln -sfn = unlink + symlink)
  # leaves a moment without the link, and a training run reading through it failed (EXP-0216)
  if [ "$(readlink "$ROOT/data/$1" 2>/dev/null)" = "$2" ]; then echo "data/$1 -> $2 (kept)"; return; fi
  if [ -e "$2" ]; then ln -sfn "$2" "$ROOT/data/$1"; echo "data/$1 -> $2"; else echo "skip data/$1 ($2 missing)"; fi
}
link semantickitti "$DATA_ROOT/semantickitti/dataset"
link lidar_samples "$DATA_ROOT/lidar_samples"
link nuscenes_mini "$DATA_ROOT/nuscenes/v1.0-mini"
link nuscenes      "$DATA_ROOT/nuscenes/v1.0-trainval"
link nuscenes_test "$DATA_ROOT/nuscenes/v1.0-test"
link ford          "$DATA_ROOT/ford"
link kitti_poses   "$DATA_ROOT/kitti_odometry_poses/dataset/poses"
link kitti360      "$DATA_ROOT/kitti360/data_3d_raw"
link kitti360_seq  "$DATA_ROOT/kitti360/kitti_layout"
link semantickitti_labels "$DATA_ROOT/semantickitti_labels/dataset"
