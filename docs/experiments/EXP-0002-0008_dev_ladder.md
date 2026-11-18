# EXP-0002〜0008: 開発プロトコルでの比較（A / B / C1 / C2 / C3 / D / P）

- 開始: 2026-11-18
- マイルストーン / ブランチ: M3–M5 / m4/gfa3d
- 設定: `configs/experiments/_dev_base.yaml` と、実験ごとの `EXP-000N_*.yaml`
- wandb: project `POINT-CLOUD`、group `M4-dev-ablation`（run 名 = 実験 ID）
- 出力: `outputs/runs/EXP-000N/`（チェックポイント、検証 CSV、config.yaml）
- 状態: 準備完了。SemanticKITTI の展開待ち

## 目的・仮説（[03_plan](../research/03_plan.md) の go/no-go）
- **G2**: B（素の kNN グラフ）が A（ELiC）より推定 bpp で ≥ 2% 下がるか。下がらなければ受容野はボトルネックではない。
- **G3**: C1（走査候補とコサイン選別）、C2（GLIC の適応次数）、C3（親の符号量による適応次数）が、同じ平均次数で B よりさらに ≥ 1% 下がるか。
- **D**: 適応次数（C2 / C3）は、素朴な距離比例の割当に勝つか。
- **P**: グラフなしの絶対球面位置エンコーディングで、どこまで取れるか。GFA-3D は P に勝つ必要がある（ANA-0003）。

## 共通設定
| 項目 | 値 |
|---|---|
| 学習データ | SemanticKITTI 00–07, 09, 10（全スキャン）、posQ=4（16 bit）、z 軸のランダム回転 |
| 検証データ | 08 を 10 スキャンおきに使い、先頭 200 枚。posQ = 4 / 16 / 64 |
| BoE 中心 | 開発用の学習分割から 10 スキャンおきに k-means（K=5）。`outputs/runs/BOE-dev/Centers_5.npy` を全 run で共有 |
| 学習 | 40k ステップ、Adam 5e-4、30k / 37k で ×0.1、AMP、バッチ 1、seed 0 |
| GFA-3D | bit depth ≥ 11 で s0 と s1 に挿入、k̄=12、ヘッド 4、グラフは s0 と s1 で共有、メッセージに相対位置を加算。B だけは辺の幾何を直交座標のみにする |

## 実験一覧
| ID | 変種 | ctx 設定 | wandb | 状態 | 検証 bpp（posQ 4 / 16 / 64） |
|---|---|---|---|---|---|
| EXP-0002 | A: ELiC | なし | — | 未実行 | — |
| EXP-0003 | B: kNN（直交座標のみ。先行研究相当） | gfa3d select=dist degree=uniform rpb_spherical=false | — | 未実行 | — |
| EXP-0004 | C1: 走査候補 + cos + 球面の相対幾何 | select=cos degree=uniform | — | 未実行 | — |
| EXP-0005 | C2: + feature 次数 | select=cos degree=feature | — | 未実行 | — |
| EXP-0006 | C3: + 親の符号量の次数 | select=cos degree=parent_bits | — | 未実行 | — |
| EXP-0007 | D: 距離比例の次数 | select=cos degree=range | — | 未実行 | — |
| EXP-0008 | P: 球面 PE（グラフなし） | spe | — | 未実行 | — |

## 実行コマンド
```bash
source env/activate.sh
python scripts/compute_boe_centers.py --seqs dev_train --stride 10 --K 5 --out outputs/runs/BOE-dev/Centers_5.npy
scripts/tmux/launch.sh pcc-exp0002 outputs/logs/exp/EXP-0002.log python scripts/train.py configs/experiments/EXP-0002_dev_A_elic.yaml
# 以下同様（EXP-0003 … EXP-0008）
```

## 結果
（学習の完了ごとに追記）

## 考察
（追記）
