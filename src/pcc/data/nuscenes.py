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


# --------------------------------------------------------------------------------- previous sweeps (HB-154, 2026-12-18)
def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _pose(rot, trans) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _quat_matrix(rot), np.asarray(trans, dtype=np.float64)
    return T


_POSES: dict[str, dict] = {}


def lidar_poses(root: str | Path) -> dict:
    """Every LIDAR_TOP sample_data of a release: dict(index: filename -> row, prev: row of the previous LIDAR_TOP
    sample_data of the same scene or -1, G: (N, 4, 4) global <- lidar at the record's timestamp (ego pose x calibrated
    sensor)). The metadata (sample_data.json 1.3 GB, ego_pose.json 0.65 GB) is read line by line (one key per line) and
    the result cached in outputs/cache/."""
    root = Path(root) if Path(root).is_absolute() else ROOT / root
    root = root.resolve()
    meta = _release_meta(root)
    if meta.name in _POSES:
        return _POSES[meta.name]
    cache = ROOT / "outputs" / "cache" / f"nuscenes_lidar_poses_{meta.name}.npz"
    if not cache.exists():
        recs, cur = [], {}
        with open(meta / "sample_data.json") as f:
            for line in f:
                s = line.strip()
                if s.startswith('"') and ":" in s:
                    k = s.split('"')[1]
                    if k in ("token", "ego_pose_token", "calibrated_sensor_token", "filename", "prev"):
                        cur[k] = s.split('"')[3]
                elif s.startswith("}"):
                    if "LIDAR_TOP" in cur.get("filename", ""):
                        recs.append(cur)
                    cur = {}
        want = {r["ego_pose_token"] for r in recs}
        ego, cur, arr, key = {}, {}, None, None
        with open(meta / "ego_pose.json") as f:
            for line in f:
                s = line.strip().rstrip(",")
                if arr is not None:
                    if s.startswith("]"):
                        cur[key], arr = arr, None
                    else:
                        arr.append(float(s))
                    continue
                if s.startswith('"token"'):
                    cur["token"] = s.split('"')[3]
                elif s.startswith('"rotation"') or s.startswith('"translation"'):
                    key, arr = s.split('"')[1], []
                elif s.startswith("}"):
                    if cur.get("token") in want:
                        ego[cur["token"]] = (cur["rotation"], cur["translation"])
                    cur = {}
        calib = {c["token"]: _pose(c["rotation"], c["translation"])
                 for c in json.loads((meta / "calibrated_sensor.json").read_text())}
        tok_row = {r["token"]: i for i, r in enumerate(recs)}
        G = np.stack([_pose(*ego[r["ego_pose_token"]]) @ calib[r["calibrated_sensor_token"]] for r in recs])
        prev = np.array([tok_row.get(r["prev"], -1) for r in recs], dtype=np.int64)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, files=np.array([r["filename"] for r in recs]), prev=prev, G=G)
    z = np.load(cache)
    out = dict(index={n: i for i, n in enumerate(z["files"].tolist())}, files=z["files"], prev=z["prev"], G=z["G"])
    _POSES[meta.name] = out
    return out


def prev_sweep(path: str, back: str = "sweep") -> tuple[str | None, np.ndarray | None]:
    """The previous LIDAR_TOP sweep of a scan (its absolute path) and the transform from its lidar frame into this
    scan's (ground-truth ego poses; 4 x 4), or (None, None) at a scene's first scan. back="keyframe" (2026-12-21, the
    2 Hz analysis of HB-154): the previous keyframe instead (about 0.5 s earlier; walks back over the sweeps)."""
    p = Path(path)
    root = p.parents[2]
    P = lidar_poses(root)
    i = P["index"].get("/".join(p.parts[-3:]))
    if i is None or P["prev"][i] < 0:
        return None, None
    j = int(P["prev"][i])
    if back == "keyframe":
        while j >= 0 and not str(P["files"][j]).startswith("samples/"):
            j = int(P["prev"][j])
        if j < 0:
            return None, None
    elif back.startswith("sweep") and back[5:].isdigit():      # "sweepN": N sweeps back (0.05 N s; the gap analysis)
        for _ in range(int(back[5:]) - 1):
            j = int(P["prev"][j])
            if j < 0:
                return None, None
    else:
        assert back == "sweep", back
    T = np.linalg.inv(P["G"][i]) @ P["G"][j]
    return str(root / str(P["files"][j])), T
