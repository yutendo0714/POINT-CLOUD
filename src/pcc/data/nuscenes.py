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

import numpy as np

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


# ADR-0016 (2026-12-10): the coded points are the scene points - the ego vehicle's roof box is excluded (the returns of
# the roof / mount and the no-return firings stored there: 20-22% of a scan; all points within 2 m of the sensor fall in
# x +-0.68, y -1.22..1.82, z -0.94..0.01 m on 20 train scans; the box adds a margin). LIDAR_TOP frame: x right,
# y forward, z up.
EGO_BOX = dict(x=(-0.7, 0.7), y=(-1.3, 1.95), z=(-1.0, 0.05))
N_RINGS = 32


def read_scan(path: str):
    """(xyz float64 (N, 3), ring int64 (N,), firing int64 (N,)) of the scene points of one LIDAR_TOP .pcd.bin. The file
    holds every firing of every ring, firing-major (rings 0-31 per firing); firing = the index of the point within its
    ring in file order (the firing index of the sensor), kept for the points that remain after the ego box is removed."""
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
    xyz = raw[:, :3].astype(np.float64)
    ring = raw[:, 4].astype(np.int64)
    firing = np.zeros(len(ring), dtype=np.int64)
    for k in range(N_RINGS):
        idx = np.where(ring == k)[0]
        firing[idx] = np.arange(len(idx))
    b = EGO_BOX
    ego = ((xyz[:, 0] >= b["x"][0]) & (xyz[:, 0] <= b["x"][1]) & (xyz[:, 1] >= b["y"][0]) & (xyz[:, 1] <= b["y"][1])
           & (xyz[:, 2] >= b["z"][0]) & (xyz[:, 2] <= b["z"][1]))
    keep = ~ego
    return xyz[keep], ring[keep], firing[keep]


def firings_per_ring(path: str) -> int:
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
    return int(np.bincount(raw[:, 4].astype(np.int64), minlength=N_RINGS).max())


_SENSOR: dict[str, dict] = {}
TIME_MODEL = (-1.0, -1.0)          # sweeps run clockwise from azimuth pi, points compensated to the sweep end (ADR-0016)


def sensor_for(path: str, rot: float = 0.0) -> dict | None:
    """Side information of a nuScenes keyframe for the octree's cone prior (as pcc.lattice.data.sensor_for on KITTI):
    dict(m, a, c, rot, valid, time) from outputs/cache/nuscenes_sensor/<split>.npz (scripts/data/build_nuscenes_sensor.py);
    None if the scan is not cached."""
    p = Path(path)
    rel = None
    for split in ("train", "val", "test"):
        if split not in _SENSOR:
            f = ROOT / "outputs" / "cache" / "nuscenes_sensor" / f"{split}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            _SENSOR[split] = dict(idx={n: i for i, n in enumerate(z["files"].tolist())}, m=z["m"], a=z["a"], c=z["c"])
        rel = "/".join(p.parts[-3:])                                   # samples/LIDAR_TOP/<name>
        i = _SENSOR[split]["idx"].get(rel)
        if i is not None:
            d = _SENSOR[split]
            return dict(m=d["m"][i], a=d["a"][i], c=d["c"][i], rot=float(rot), valid=True, time=TIME_MODEL)
    return None
