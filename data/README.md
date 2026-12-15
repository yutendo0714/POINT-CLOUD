# data/ (git-ignored)

Datasets live under `/dpl` (`$PCC_DATA_ROOT`); this directory only holds symlinks so that
paths inside the repo stay short. Create them with `scripts/data/link_datasets.sh`.

| link | target | how to obtain |
|---|---|---|
| `data/semantickitti` | `/dpl/semantickitti/dataset` | `scripts/data/download_semantickitti.sh` (KITTI odometry Velodyne, official S3) |
| `data/lidar_samples` | `/dpl/lidar_samples` | `scripts/data/fetch_lidar_samples.sh` (single demo frames for quick analyses) |
| `data/nuscenes_mini` | `/dpl/nuscenes/v1.0-mini` | `scripts/data/download_nuscenes_mini.sh` (public link of the official devkit tutorial, 10 scenes, HDL-32E, ring index in column 5). License CC BY-NC-SA 4.0. The full trainval split needs a free nuScenes account |
| `data/nuscenes` | `/dpl/nuscenes/v1.0-trainval` (+ `/dpl/nuscenes/v1.0-test`) | `scripts/data/download_nuscenes_lidar.py`: the user's nuScenes account (EMAIL / PASSWORD in the git-ignored `.env`, never printed or committed) -> official site API -> metadata + "Lidar blobs only" archives (13 files, 159.5 GB). License CC BY-NC-SA 4.0. Downloaded 2026-11-20: trainval 34,149 keyframe + 297,737 sweep scans, test 6,008 + 52,423; `data/nuscenes_test` links the test release. Official splits (scene lists of nuscenes-devkit, `src/pcc/data/nuscenes_splits.json`) via `pcc.data.nuscenes.split_files(root, 'train'|'val'|'test')`: 28,130 / 6,019 / 6,008 keyframes (index cached in `outputs/cache/`) |
| `data/sparsepcgc` | `/dpl/sparsepcgc` | `scripts/data/download_sparsepcgc_assets.sh`: SparsePCGC authors' public NJU Box shares. ckpts/（sparse_low / high / offset, dense_*）と testdata/: KITTI 11–21（110 frames; raw / float32 / q1mm / q2cm）, **Ford_01/02/03_q_1mm（30 frames each, 90 total）** |
| `data/kitti_poses` | `/dpl/kitti_odometry_poses/dataset/poses` | `scripts/data/download_kitti_poses.sh` (official KITTI S3, `data_odometry_poses.zip`, 1.3 MB, 2026-12-07): ground-truth poses of sequences 00-10, one 3x4 row-major matrix per scan in the camera-0 frame (`calib.txt` Tr maps velodyne -> camera). Used by the temporal first pass (G14, ADR-0013) |
| `data/kitti360` | `/dpl/kitti360/data_3d_raw` | `scripts/data/download_kitti360.py`: the user's KITTI-360 account (KITTI360_EMAIL / KITTI360_PASSWORD in the git-ignored `.env`, never printed or committed; delete `.env` afterwards) -> the download page as that user -> the official Velodyne script's per-drive archives (S3). 2026-12-15: drives 0003 / 0007 / 0010 (1.4 / 4.5 / 4.9 GB zipped; 0003 = 1,031 scans), raw Velodyne HDL-64E scans (`<drive>/velodyne_points/data/<10 digits>.bin`, x y z reflectance float32) + timestamps. Same native order as KITTI (64 lasers from the azimuth wraps, top first, azimuth increasing within a laser; not motion-compensated). **Use: the independent final confirmation only (ADR-0018)** |
| `data/kitti360_seq` | `/dpl/kitti360/kitti_layout` | `scripts/data/kitti360_layout.py`: the KITTI-360 drives in the SemanticKITTI layout (`sequences/k3_<drive>/velodyne/<6 digits>.bin`, symlinks to the raw scans; frames numbered 0..N-1 without gaps), so the lattice / octree tools read them as KITTI. Sensor cache: `fit_sensor_cache.py --root data/kitti360_seq --seqs k3_0003 k3_0007 k3_0010` |
| `data/ford` | `/dpl/ford` | MPEG CTC Ford_01/02/03 (vox1mm). Hosted on the **MPEG content repository** `mpegfs.int-evry.fr/ws-mpegcontent/MPEG-I/Part05-PointCloudCompression/dataSets_new/Dynamic_Acquisition/Ford` (HTTP Basic auth, realm "Restricted area for MPEG members"; separate from the MPEG document system dms.mpeg.expert). **Not available: no MPEG repository access (2026-11-18)** |

## PCGCv2 の公式の重み（2026-11-24）
- `/dpl/pcgcv2/ckpts/ckpts/r{1..7}_*.pth`: third_party/PCGCv2 に同梱の `ckpts.zip` を展開したもの（密な点群向け、7 レート）。
- 用途: TorchSparse への移植が公式と一致するかの確認だけ（`tests/test_pcgcv2_port.py`）。LiDAR 用の重みはないので、KITTI で学習し直す。
