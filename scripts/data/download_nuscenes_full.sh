#!/usr/bin/env bash
# nuScenes full release (v1.0) from the time-limited download links of the logged-in nuScenes website.
# The user logs in on nuscenes.org (account + terms of use are theirs) and saves the links, one per line, in a
# text file; no password is ever passed to this machine.
#
#   scripts/data/download_nuscenes_full.sh <urls.txt> [DATA_ROOT]     (DATA_ROOT default: $PCC_DATA_ROOT or /dpl)
#
# Needed: v1.0-trainval_meta.tgz + v1.0-trainval{01..10}_blobs.tgz (optional: v1.0-test_meta.tgz, v1.0-test_blobs.tgz)
# Result: $DATA_ROOT/nuscenes/v1.0-trainval/{v1.0-trainval/*.json, samples/LIDAR_TOP, sweeps/LIDAR_TOP}
#         (only LIDAR_TOP is extracted from the blobs; the archives stay in raw/ for other sensors later)
# License: CC BY-NC-SA 4.0 (non-commercial).
set -euo pipefail
URLS="$1"
DATA_ROOT="${2:-${PCC_DATA_ROOT:-/dpl}}"
DST="$DATA_ROOT/nuscenes"
RAW="$DST/raw"
mkdir -p "$RAW"

# 1) download everything first (links expire): file name = last path component without the query string
aria2c -x 8 -s 8 -j 4 -c --file-allocation=none --summary-interval=120 --console-log-level=warn \
  --auto-file-renaming=false -d "$RAW" -i <(grep -E '^https?://' "$URLS" | while read -r u; do
    n="$(basename "${u%%\?*}")"; printf '%s\n  out=%s\n' "$u" "$n"; done)

# 2) integrity + extraction
for f in "$RAW"/v1.0-*.tgz; do
  [ "$(basename "$f")" = "v1.0-mini.tgz" ] && continue
  gzip -t "$f" || { echo "[nuscenes] corrupt archive: $f" >&2; exit 1; }
  split="v1.0-trainval"; case "$(basename "$f")" in v1.0-test*) split="v1.0-test" ;; esac
  out="$DST/$split"; mark="$out/.extracted_$(basename "$f" .tgz)"
  mkdir -p "$out"
  [ -f "$mark" ] && continue
  case "$(basename "$f")" in
    *_meta.tgz) tar -xzf "$f" -C "$out" ;;
    *) tar -xzf "$f" -C "$out" --wildcards 'samples/LIDAR_TOP/*' 'sweeps/LIDAR_TOP/*' ;;
  esac
  touch "$mark"
  echo "[nuscenes] extracted $(basename "$f") -> $out"
done
for split in v1.0-trainval v1.0-test; do
  [ -d "$DST/$split" ] || continue
  for d in samples sweeps; do
    echo "[nuscenes] $split $d/LIDAR_TOP: $(find "$DST/$split/$d/LIDAR_TOP" -name '*.pcd.bin' 2>/dev/null | wc -l) scans"
  done
done
