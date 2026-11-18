# EXP-0001: ELiC 公式重みの動作確認（同梱サンプル）

- 日付: 2026-11-18
- マイルストーン / ブランチ: M1 / m1/elic-repro
- wandb:
  - [EXP-0001-KITTI](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/o8qnk1zt)
  - [EXP-0001-Ford](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/eo0anshv)
  - run `hapuot7q` はラッパーのバグで失敗した試行なので無視してよい。
- 出力: `outputs/runs/EXP-0001/{KITTI,Ford}/summary.csv`
- 状態: 完了

## 目的
公式コード（`third_party/ELiCv1`、無改変）と公式重みが、この環境で正しく動くか確かめる。
- 確認すること: 圧縮 → 伸長 → 評価が通るか、可逆か、速度はどの程度か。
- ベンチマークの値（論文値）との照合は、テストセット全体で別途行う。

## 設定
| 項目 | 値 |
|---|---|
| モデル | ELiC（D=32、K=5）。公式チェックポイント `model/{SemanticKITTI,Ford}/ELiCv1_K5.pt` |
| データ | ELiC 同梱のサンプル各 2 フレーム（SemanticKITTI 約 12.6 万点、Ford 約 8 万点） |
| レート | posQ = 4/8/16/32/64（SemanticKITTI では 16〜12 bit） |
| 評価 | upstream の compress.py / decompress.py / eval.py（pc_error、peak は KITTI 59.70、Ford 30000） |
| GPU | RTX 4070 Ti SUPER |

## 実行コマンド
```bash
source env/activate.sh
python scripts/eval/elic_upstream_rd.py --exp-id EXP-0001 --dataset KITTI --input-glob 'third_party/ELiCv1/data/SemanticKITTIExample/*.ply'
python scripts/eval/elic_upstream_rd.py --exp-id EXP-0001 --dataset Ford  --input-glob 'third_party/ELiCv1/data/FordExample/*.ply'
```
（実際には tmux のセッション `pcc-exp0001` で実行。ログは `outputs/logs/exp/EXP-0001.log`）

## 結果
| データ | posQ | bpp | D1 PSNR [dB] | 符号化 [s] | 復号 [s] | 可逆 |
|---|---|---|---|---|---|---|
| KITTI | 4 | 9.955 | 94.26 | 0.101 | 0.103 | ✓ |
| KITTI | 8 | 7.699 | 88.25 | 0.084 | 0.086 | ✓ |
| KITTI | 16 | 5.633 | 82.23 | 0.067 | 0.067 | ✓ |
| KITTI | 32 | 3.650 | 76.21 | 0.063 | 0.050 | ✓ |
| KITTI | 64 | 1.998 | 70.18 | 0.043 | 0.041 | ✓ |
| Ford | 4 | 12.984 | 87.80 | 0.086 | 0.087 | ✓ |
| Ford | 8 | 10.549 | 82.14 | 0.075 | 0.074 | ✓ |
| Ford | 16 | 8.288 | 76.21 | 0.068 | 0.064 | ✓ |
| Ford | 32 | 6.319 | 70.23 | 0.056 | 0.052 | ✓ |
| Ford | 64 | 4.407 | 64.25 | 0.046 | 0.041 | ✓ |

- 「可逆」は、復号した点集合が、その posQ で量子化した入力の点集合と完全に一致すること。
- 速度は論文（RTX 3090 で 0.11–0.12 s / フレーム）と同程度。

## 考察
- 公式のコード・重み・算術符号化器・pc_error は、この環境で正しく動く。
- 自前の移植（`src/pcc/models/elic`）が upstream と推定 bpp で一致することは、`tests/test_elic_port.py` で確認済み（相対誤差 1e-5 以内）。

## つまずいた点
- upstream の eval.py は、復号した .ply が .bin と同じフォルダにあることを前提にしている。
- 同梱の pc_error_d / tmc3 には実行権限が付いていない。`outputs/tools/` に実行権限付きでコピーして使う。
- 入力ファイルのパスに "KITTI" / "Ford" が含まれないと、upstream の CSV の名前がずれる。ラッパーで吸収している。

## 次のアクション
- SemanticKITTI のテストセット（11–21）で公式重みを評価し、論文値と照合する（M1 の本番）。
- 入力は .ply が必要（pc_error のため）。
