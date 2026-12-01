"""Reproducible seminar illustrations from a bundled, unmodified LiDAR scan.

Run from the repository root after ``source env/activate.sh``. These are
illustrations of the input and scalar quantization, not codec reconstructions
or experimental results. No external dataset directories are read.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "third_party/ELiCv1/data/SemanticKITTIExample/sample_0001.ply"
OUT = ROOT / "outputs/slides/2026-12-02/assets/revised"
CMAP = LinearSegmentedColormap.from_list(
    "lidar_height", ["#507088", "#326a91", "#197d9b", "#55a59c", "#d39e46", "#934052"]
)


def read_xyz(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        line_count = 0
        count = None
        while True:
            line = handle.readline().decode("ascii")
            line_count += 1
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            if line.strip() == "end_header":
                break
        xyz = np.loadtxt(handle, max_rows=count, usecols=(0, 1, 2))
    assert xyz.shape == (count, 3)
    return xyz


def scatter_oblique(xyz: np.ndarray, path: Path, yaw=32, elev=32) -> None:
    """Deterministic orthographic camera; point ordering provides occlusion."""
    yaw, elev = np.deg2rad([yaw, elev])
    screen_right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    screen_up = np.array([-np.sin(yaw) * np.sin(elev), np.cos(yaw) * np.sin(elev), np.cos(elev)])
    depth = np.cross(screen_right, screen_up)
    p = xyz[np.argsort(xyz @ depth)]
    xy = np.column_stack([p @ screen_right, p @ screen_up])
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=220)
    ax.scatter(xy[:, 0], xy[:, 1], c=p[:, 2], cmap=CMAP,
               norm=Normalize(-2.5, 2.4), s=0.65, alpha=.96,
               linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(np.quantile(xy[:, 0], [.002, .998]) + np.array([-.7, .7]))
    ax.set_ylim(np.quantile(xy[:, 1], [.001, .999]) + np.array([-.7, .7]))
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def ground_patch(xyz: np.ndarray, path: Path, limits, dots=6, grid=None) -> int:
    xmin, xmax, ymin, ymax = limits
    p = xyz[(xyz[:, 0] >= xmin) & (xyz[:, 0] <= xmax) &
            (xyz[:, 1] >= ymin) & (xyz[:, 1] <= ymax) & (xyz[:, 2] < -.8)]
    if grid is not None:
        p = np.unique(np.round(p / grid) * grid, axis=0)
    fig, ax = plt.subplots(figsize=(6.6, 6.6), dpi=200)
    ax.scatter(p[:, 0], p[:, 1], c=p[:, 2], cmap=CMAP,
               norm=Normalize(-2.5, 2.4), s=dots, alpha=.95, linewidths=0)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)
    return len(p)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    xyz = read_xyz(SOURCE)
    scene = xyz[(np.abs(xyz[:, 0]) < 26) & (xyz[:, 1] > -24) & (xyz[:, 1] < 29) & (xyz[:, 2] > -3)]
    scatter_oblique(scene, OUT / "lidar_scene.png")
    scatter_oblique(xyz, OUT / "lidar_scene_full.png", yaw=25, elev=40)
    ring_limits = (-12.0, -2.0, -10.0, 0.0)
    ring_count = ground_patch(xyz, OUT / "lidar_scan_rings.png", ring_limits, dots=4)
    quant_limits = (-7.0, -5.0, -7.0, -5.0)
    quant = {}
    for label, spacing in [("input", None), ("q004", .004), ("q064", .064), ("q256", .256)]:
        quant[label] = ground_patch(xyz, OUT / f"quantization_{label}.png", quant_limits, dots=12, grid=spacing)
    metadata = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "num_input_points": len(xyz),
        "coordinate_units": "metres (as supplied by the bundled SemanticKITTI example)",
        "description": "Real bundled scan, orthographic projections; color indicates sensor-frame height. No interpolation or artificial point creation.",
        "lidar_scene": {"crop": "abs(x)<26, -24<y<29, z>-3 metres", "yaw_degrees": 32, "elevation_degrees": 32, "points": len(scene)},
        "lidar_scene_full": {"crop": "full bundled scan", "yaw_degrees": 25, "elevation_degrees": 40},
        "lidar_scan_rings": {"crop_xy_metres": ring_limits, "z_filter_metres": "z < -0.8", "view": "top-down", "points": ring_count},
        "quantization": {"crop_xy_metres": quant_limits, "z_filter_metres": "z < -0.8", "view": "top-down",
                         "spacing_metres": {"input": None, "q004": .004, "q064": .064, "q256": .256}, "counts": quant,
                         "formula": "round(xyz / spacing) * spacing, duplicate 3-D voxels removed",
                         "caution": "Illustrative scalar quantization only; not output of any trained codec. The 256 mm view is deliberately coarse and is not one of the reported experimental rate points."},
    }
    (OUT / "pointcloud_provenance.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"generated": str(OUT), "input_points": len(xyz), "ring_points": ring_count, "quantization_counts": quant}, ensure_ascii=False))


if __name__ == "__main__":
    main()
