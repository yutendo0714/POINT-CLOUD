# data/ (git-ignored)

Datasets live under `/dpl` (`$PCC_DATA_ROOT`); this directory only holds symlinks so that
paths inside the repo stay short. Create them with `scripts/data/link_datasets.sh`.

| link | target | how to obtain |
|---|---|---|
| `data/semantickitti` | `/dpl/semantickitti/dataset` | `scripts/data/download_semantickitti.sh` (KITTI odometry Velodyne, official S3) |
| `data/lidar_samples` | `/dpl/lidar_samples` | `scripts/data/fetch_lidar_samples.sh` (single demo frames for quick analyses) |
| `data/ford` | `/dpl/ford` | MPEG CTC Ford_01/02/03 (vox1mm). Hosted on the **MPEG content repository** `mpegfs.int-evry.fr/ws-mpegcontent/MPEG-I/Part05-PointCloudCompression/dataSets_new/Dynamic_Acquisition/Ford` (HTTP Basic auth, realm "Restricted area for MPEG members"; separate from the MPEG document system dms.mpeg.expert). Not available yet |
