"""nuScenes LIDAR_TOP scans by official split, without the devkit.

Scene lists: nuscenes_splits.json (from nuscenes-devkit's splits.py, parsed as data). File -> scene goes through
the release metadata: sample_data.json (filename, sample_token; 1.3 GB, scanned line by line) -> sample.json
(scene_token) -> scene.json (name). The index is built once per release and cached in outputs/cache/.

  files = split_files("data/nuscenes", "val")                      # 6019 keyframe scans of the 150 val scenes
  files = split_files("data/nuscenes", "train", keyframes_only=False, stride=5)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPLITS = json.loads((Path(__file__).with_name("nuscenes_splits.json")).read_text())


def _release_meta(root: Path) -> Path:
    metas = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("v1.0-")]
    if len(metas) != 1:
        raise FileNotFoundError(f"expected one v1.0-* metadata folder in {root}, found {metas}")
    return metas[0]


def build_index(root: str | Path) -> list[dict]:
    """[{filename, scene, keyframe}] of every LIDAR_TOP scan of a release (cached as CSV)."""
    root = Path(root).resolve()
    meta = _release_meta(root)
    cache = ROOT / "outputs" / "cache" / f"nuscenes_lidar_index_{meta.name}.csv"
    if cache.exists():
        with open(cache) as f:
            return [dict(r, keyframe=r["keyframe"] == "1") for r in csv.DictReader(f)]
    scenes = {s["token"]: s["name"] for s in json.loads((meta / "scene.json").read_text())}
    sample_scene = {s["token"]: scenes[s["scene_token"]] for s in json.loads((meta / "sample.json").read_text())}
    rows, tok = [], None
    with open(meta / "sample_data.json") as f:   # one key per line: keep memory small
        for line in f:
            line = line.strip()
            if line.startswith('"sample_token"'):
                tok = line.split('"')[3]
            elif line.startswith('"filename"') and "LIDAR_TOP" in line:
                fn = line.split('"')[3]
                rows.append(dict(filename=fn, scene=sample_scene[tok], keyframe=fn.startswith("samples/")))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "scene", "keyframe"])
        w.writeheader()
        w.writerows([dict(r, keyframe=int(r["keyframe"])) for r in rows])
    return rows


def split_files(root: str | Path, split: str, keyframes_only: bool = True, stride: int = 1) -> list[str]:
    """Sorted absolute paths of the LIDAR_TOP scans of an official split (train / val / test / mini_*)."""
    root = Path(root) if Path(root).is_absolute() else ROOT / root
    names = set(SPLITS[split])
    files = sorted(str(root / r["filename"]) for r in build_index(root)
                   if r["scene"] in names and (r["keyframe"] or not keyframes_only))
    return files[::stride]
