"""LiDAR frame loading and quantisation (identical arithmetic to upstream ELiC, but lazy loading).

Upstream (`third_party/ELiCv1/src/dataset.py`) reads *all* training frames into RAM up front
(~33 GB for SemanticKITTI 00-10); here each frame is read on demand inside DataLoader workers.
"""
from __future__ import annotations

import math
from glob import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SENSOR_OFFSET_MM = 131072

# SemanticKITTI / KITTI odometry splits
KITTI_TRAIN = [f"{i:02d}" for i in range(0, 11)]      # 00-10 (ELiC / RENO training split)
KITTI_TEST = [f"{i:02d}" for i in range(11, 22)]      # 11-21 (ELiC test split)
KITTI_DEV_TRAIN = [s for s in KITTI_TRAIN if s != "08"]  # development protocol (ADR-0003)
KITTI_DEV_VAL = ["08"]
# split aliases (moved here from pcc.engine.train on 2026-12-14, which imports torchsparse - a GPU at import -,
# so that CPU-only scripts can resolve them; pcc.engine.train re-exports both)
KITTI360_DRIVES = ["k3_0003", "k3_0007", "k3_0010"]       # KITTI-360 in the KITTI layout (data/kitti360_seq, ADR-0018)
SEQ_ALIASES = {"train": KITTI_TRAIN, "test": KITTI_TEST, "dev_train": KITTI_DEV_TRAIN, "dev_val": KITTI_DEV_VAL,
               "k360": KITTI360_DRIVES}


def resolve_seqs(v) -> list[str]:
    if isinstance(v, str):
        if "," in v:                                          # "a,b,c" (2026-12-16)
            return [x for part in v.split(",") for x in resolve_seqs(part.strip())]
        return SEQ_ALIASES[v] if v in SEQ_ALIASES else [v]
    return [f"{int(s):02d}" if str(s).isdigit() else str(s) for s in v]


def semantickitti_files(root: str | Path, seqs: list[str], stride: int = 1, offset: int = 0) -> list[str]:
    """Sorted velodyne .bin paths of the given sequences, taking every `stride`-th scan per sequence."""
    files: list[str] = []
    for s in seqs:
        seq_files = sorted(glob(str(Path(root) / "sequences" / s / "velodyne" / "*.bin")))
        files += seq_files[offset::stride]
    return files


def nuscenes_files(root: str | Path, kinds: tuple[str, ...] = ("samples", "sweeps"), stride: int = 1) -> list[str]:
    """Sorted LIDAR_TOP scans of a nuScenes release directory (e.g. /dpl/nuscenes/v1.0-mini)."""
    files: list[str] = []
    for k in kinds:
        files += sorted(glob(str(Path(root) / k / "LIDAR_TOP" / "*.pcd.bin")))[::stride]
    return files


def read_points(path: str, all_points: bool = False) -> np.ndarray:
    """xyz of one frame: KITTI .bin (float32 x,y,z,i), nuScenes .pcd.bin (float32 x,y,z,i,ring) or ASCII .ply
    (same parser semantics as upstream). nuScenes: the scene points - the ego vehicle's roof box excluded (ADR-0016,
    2026-12-11; all_points=True gives the whole file, as the closed GLIC-era runs EXP-0064 / 0065 read it)."""
    if path.endswith(".pcd.bin"):
        xyz = np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :3]
        if all_points:
            return xyz
        from pcc.data.nuscenes import EGO_BOX as b
        ego = ((xyz[:, 0] >= b["x"][0]) & (xyz[:, 0] <= b["x"][1]) & (xyz[:, 1] >= b["y"][0]) & (xyz[:, 1] <= b["y"][1])
               & (xyz[:, 2] >= b["z"][0]) & (xyz[:, 2] <= b["z"][1]))
        return xyz[~ego]
    if path.endswith(".bin"):
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    with open(path) as f:
        header_lines = 0
        for line in f:
            header_lines += 1
            if line.strip() == "end_header":
                break
    return np.loadtxt(path, skiprows=header_lines, usecols=(0, 1, 2), dtype=np.float64).reshape(-1, 3)


def quantize(xyz: torch.Tensor, posq: float, prequantized: bool = False) -> torch.Tensor:
    """Upstream training quantisation: (m -> mm) + 2^17 offset, divide by posQ, round -> int32 (N, 3)."""
    if not prequantized:
        xyz = xyz / 0.001
    return torch.round((xyz + SENSOR_OFFSET_MM) / posq).int()


def quantize_mm(xyz_mm: torch.Tensor, posq: float) -> torch.Tensor:
    """quantize() for coordinates already in mm (LidarFrameDataset(return_mm=True)): identical arithmetic."""
    return torch.round((xyz_mm + SENSOR_OFFSET_MM) / posq).int()


def rotate_z(xyz: torch.Tensor, angle_rad: float) -> torch.Tensor:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=xyz.dtype)
    return xyz @ R.T


class LidarFrameDataset(Dataset):
    """Returns (N, 4) int32 [0, x, y, z] quantised coordinates of one frame (duplicates kept, as upstream)."""

    def __init__(self, files: list[str], posq: float = 4, prequantized: bool = False, augment: bool = False,
                 return_mm: bool = False):
        self.files = list(files)
        self.posq = posq
        self.prequantized = prequantized
        self.augment = augment
        # return_mm: (N, 3) float32 millimetres instead of quantised coordinates, for callers that choose the
        # quantisation step per sample (multi-rate training, HB-46); quantise with quantize_mm() - same arithmetic
        self.return_mm = return_mm

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        xyz = torch.from_numpy(np.ascontiguousarray(read_points(self.files[idx]), dtype=np.float32))
        rot = 0.0
        if self.augment:  # random rotation about the sensor's z axis (upstream augmentation)
            rot = torch.rand(1).item() * 2 * math.pi
            xyz = rotate_z(xyz, rot)
        if self.return_mm:
            return {"xyz_mm": xyz if self.prequantized else xyz / 0.001, "path": self.files[idx], "rot": rot}
        q = quantize(xyz, self.posq, self.prequantized)
        bxyz = torch.cat([torch.zeros_like(q[:, :1]), q], dim=1)
        return {"bxyz": bxyz, "path": self.files[idx], "rot": rot}


def collate_single(batch: list[dict]) -> dict:
    """Batch size 1 only (as upstream)."""
    assert len(batch) == 1, "only batch_size=1 is supported"
    return batch[0]
