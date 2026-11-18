# POINT-CLOUD

疎な LiDAR 点群のジオメトリ（可逆）圧縮の研究用リポジトリ。

**現在のテーマ**: GLIC（CVPR 2026）の内容適応グラフ（どこを見るか・何点見るか）を、ELiC（CVPR 2026）級の実時間コーデックに持ち込み、RD 性能を上げる。
概要は [docs/research/00_overview.md](docs/research/00_overview.md)、作業ルールは [CLAUDE.md](CLAUDE.md)。

## クイックスタート
```bash
bash env/setup_env.sh          # 初回のみ: venv、torch 2.2.1+cu118、TorchSparse、依存パッケージ
source env/activate.sh         # 毎回
python env/check_env.py        # GPU と TorchSparse の動作確認
scripts/data/download_semantickitti.sh   # SemanticKITTI（約 85GB）→ /dpl/semantickitti
scripts/data/link_datasets.sh            # data/ にシンボリックリンクを作る
```
長時間のジョブは tmux で動かす: `scripts/tmux/launch.sh pcc-<name> outputs/logs/<area>/<name>.log <cmd...>`。
状態は `scripts/tmux/status.sh` で確認する。

## 構成
```
POINT-CLOUD/
├── CLAUDE.md                 作業ルール（参照範囲、環境、tmux、wandb、ドキュメント、git）
├── env/                      環境構築（setup_env.sh, activate.sh, build_torchsparse.sh, check_env.py）
├── requirements/             torch-cu118.txt / base.txt / graph.txt / constraints.txt / lock.txt
├── configs/                  datasets/、experiments/（実験設定の YAML）
├── src/pcc/                  研究コード（pip install -e .）
│   ├── data/                 読み込み、量子化、分割
│   ├── models/               ELiC の移植と GFA-3D
│   ├── graph/                近傍探索（Morton 窓、走査近傍）、次数配分
│   ├── coding/               算術符号化
│   ├── analysis/             統計や診断のための共通関数
│   └── utils/                wandb、シード、計時など
├── scripts/                  実行スクリプト（data/、analysis/、tmux/）
├── tests/                    単体テスト（近傍探索の決定性、符号化の往復など）
├── third_party/              upstream（submodule で固定、改変しない）: ELiCv1, torchsparse, GLIC
├── docs/                     research/, experiments/, analysis/, decisions/, worklog/, templates/
├── data/                     /dpl へのシンボリックリンク（git 管理外）
└── outputs/                  runs/, logs/, wandb/（git 管理外）
```

## 実験管理
- wandb の project は `POINT-CLOUD`。run 名には実験 ID（EXP-XXXX）を使う。
- 各実験は [docs/experiments/](docs/experiments/) に記録し、wandb run・コミット・出力先を紐づける。
