# ADR-0002: 実行環境（Python 3.10.20 + torch 2.2.1+cu118 + TorchSparse ソースビルド）

- 日付: 2026-11-18
- 状態: 採用

## 背景
- GPU は RTX 4070 Ti SUPER（16GB、Ada、sm_89）。ドライバは 570.148 で、CUDA 12.8 までしか対応しない。
- システムの torch 2.12+cu130 は、このドライバでは CUDA を使えない。
- CUDA toolkit は /opt/cuda-11.8 にある（nvcc 11.8）。
- OS は Ubuntu 26.04 で、システムの gcc は 15。nvcc 11.8 が対応するのは gcc 11 まで。
- ELiC と RENO は TorchSparse 2.1 に依存する。RENO の推奨は python 3.10 + torch 2.2.1 + cu118。

## 決定
- Python 3.10.20（pyenv にインストール済み）。`.python-version` で固定し、venv は `.venv`。
- `torch==2.2.1+cu118`。`requirements/constraints.txt` を `PIP_CONSTRAINT` として、torch・numpy・setuptools を全 pip 呼び出しで固定する。
- TorchSparse は `third_party/torchsparse`（master 385f5ce、v2.1.0）からビルドする。
  - ビルド条件: `CC=gcc-11 CXX=g++-11`、`CUDA_HOME=/opt/cuda-11.8`、`TORCH_CUDA_ARCH_LIST=8.9`、`--no-deps`。
- apt で `gcc-11 g++-11 libsparsehash-dev` を入れる。
- 手順はすべて `env/setup_env.sh` に書き、実際に入った版は `requirements/lock.txt` に記録する。

## 経緯（ハマりどころ）
- TorchSparse の setup.py は torchvision を版指定なしで要求する。そのまま入れると最新の torchvision が torch 2.14（CUDA 13）を引き込み、環境が壊れる。初回のセットアップで発生しかけ、途中で止めた。
  - torchvision はコードから import されていない。そこで `--no-deps` にし、実際に使う依存（rootpath、backports.cached_property など）を明示的に入れる。
- torch 2.2 の cpp_extension は `pkg_resources.packaging` を import するので、setuptools < 70 に固定する。

## 検討した代替案
| 案 | 見送った理由 |
|---|---|
| torch 2.0.1+cu118 | 動くはずだが、RENO の推奨（2.2.1）に合わせた |
| CUDA 12.x の toolkit と新しい torch | TorchSparse 2.1 とのビルド互換が未知。結局 gcc ≤ 13 か 14 も必要 |
| システムの Python 3.10.12 | pyenv で版を固定した方が再現しやすい |
