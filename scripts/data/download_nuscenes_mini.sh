#!/usr/bin/env bash
# nuScenes v1.0-mini (10 scenes, 4.2 GB) from the public link used by the official devkit tutorial.
# License: CC BY-NC-SA 4.0 (non-commercial research). The full trainval split needs a (free) nuScenes account.
#
#   scripts/data/download_nuscenes_mini.sh [DATA_ROOT]      (default: $PCC_DATA_ROOT or /dpl)
#
# Result: $DATA_ROOT/nuscenes/v1.0-mini/{samples,sweeps}/LIDAR_TOP/*.pcd.bin  (float32 x,y,z,intensity,ring)
set -euo pipefail
DATA_ROOT="${1:-${PCC_DATA_ROOT:-/dpl}}"
DST="$DATA_ROOT/nuscenes"
RAW="$DST/raw"
URL="https://www.nuscenes.org/data/v1.0-mini.tgz"
SIZE=4167696325

mkdir -p "$RAW"
if [ ! -f "$RAW/v1.0-mini.tgz" ] || [ "$(stat -c %s "$RAW/v1.0-mini.tgz")" != "$SIZE" ] || [ -f "$RAW/v1.0-mini.tgz.aria2" ]; then
  aria2c -x 8 -s 8 -c --file-allocation=none --summary-interval=60 --console-log-level=warn \
    -d "$RAW" -o v1.0-mini.tgz "$URL"
fi
[ "$(stat -c %s "$RAW/v1.0-mini.tgz")" = "$SIZE" ] || { echo "[nuscenes] size mismatch" >&2; exit 1; }

if [ ! -f "$DST/.extracted_mini" ]; then
  mkdir -p "$DST/v1.0-mini"
  tar -xzf "$RAW/v1.0-mini.tgz" -C "$DST/v1.0-mini"
  touch "$DST/.extracted_mini"
fi
for d in samples sweeps; do
  echo "[nuscenes] $d/LIDAR_TOP: $(find "$DST/v1.0-mini/$d/LIDAR_TOP" -name '*.pcd.bin' 2>/dev/null | wc -l) scans"
done
