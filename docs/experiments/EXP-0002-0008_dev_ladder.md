# EXP-0002〜0008: 開発プロトコルでの比較（A / B / C1 / C2 / C3 / D / P）

- 開始: 2026-11-18
- マイルストーン / ブランチ: M3–M5 / m4/gfa3d
- 設定: `configs/experiments/_dev_base.yaml` と、実験ごとの `EXP-000N_*.yaml`
- wandb: project `POINT-CLOUD`、group `M4-dev-ablation`（run 名 = 実験 ID）
- 出力: `outputs/runs/EXP-000N/`（チェックポイント、検証 CSV、config.yaml）
- 状態: 実行中（2026-11-18 12:37 開始。3 本のキューで GPU を共有）

## 目的・仮説（[03_plan](../research/03_plan.md) の go/no-go）
- **G2**: B（素の kNN グラフ）が A（ELiC）より推定 bpp で ≥ 2% 下がるか。下がらなければ受容野はボトルネックではない。
- **G3**: C1（走査候補とコサイン選別）、C2（GLIC の適応次数）、C3（親の符号量による適応次数）が、同じ平均次数で B よりさらに ≥ 1% 下がるか。
- **D**: 適応次数（C2 / C3）は、素朴な距離比例の割当に勝つか。
- **P**: グラフなしの絶対球面位置エンコーディングで、どこまで取れるか。GFA-3D は P に勝つ必要がある（ANA-0003）。

注（2026-11-18 19:10 / 19:20 更新）: 網羅的に探索するため、未実行だった EXP-0005〜0007 と EXP-0012〜0014 は、A から 10k ステップ追加学習するスクリーニングに切り替えた（[05_exploration](../research/05_exploration.md)）。ゼロからの学習は A / B / C1 / P の 4 本で、スクリーニングの較正にも使う。19:20 に、適応次数の 3 方式（C2 / C3 / D）をゼロからも回すことにし（EXP-0024〜0026）、A の seed 違い（EXP-0027）も加えた。結論はゼロからの比較で出す。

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
| EXP-0002 | A: ELiC | なし | [53xviw9e](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/53xviw9e) | 完了（40k） | 12.043 / 7.145 / 2.927 |
| EXP-0003 | B: kNN（直交座標のみ。先行研究相当） | gfa3d select=dist degree=uniform rpb_spherical=false | [otctabr5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/otctabr5) | 実行中 | 20k: 11.885 / 7.209 / 2.975 |
| EXP-0004 | C1: 走査候補 + cos + 球面の相対幾何 | select=cos degree=uniform | [lqf2iu64](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/lqf2iu64) | 実行中 | 20k: 11.518 / 7.092 / 2.961 |
| EXP-0005 | C2: + feature 次数 | select=cos degree=feature | — | **スクリーニングに切り替え**（[EXP-S](EXP-S_screening.md)） | — |
| EXP-0006 | C3: + 親の符号量の次数 | select=cos degree=parent_bits | — | **スクリーニングに切り替え** | — |
| EXP-0007 | D: 距離比例の次数 | select=cos degree=range | — | **スクリーニングに切り替え** | — |
| EXP-0008 | P: 球面 PE（グラフなし） | spe | [o7i8ltwo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/o7i8ltwo) | 実行中 | — |
| EXP-0012 | B2（分解）: B + 球面の相対幾何 | select=dist degree=uniform rpb_spherical=true | — | **スクリーニングに切り替え** | — |
| EXP-0013 | C1g（分解）: C1 の候補 + 距離による選別 | select=dist_all degree=uniform | — | **スクリーニングに切り替え** | — |
| EXP-0014 | C1 を bit depth ≥ 9 から適用 | select=cos degree=uniform min_bitdepth=9 | — | **スクリーニングに切り替え** | — |
| EXP-0024 | C2（ゼロから）: GLIC の適応次数 | select=cos degree=feature | — | 予約（q6） | — |
| EXP-0025 | C3（ゼロから）: 親の符号量による次数 | select=cos degree=parent_bits | — | 予約（q4） | — |
| EXP-0026 | D（ゼロから）: 距離比例の次数 | select=cos degree=range | — | 予約（q5） | — |
| EXP-0027 | A（seed 1）: seed によるばらつきの測定 | なし | — | 予約（q6） | — |

## 実行コマンド
```bash
source env/activate.sh
python scripts/compute_boe_centers.py --seqs dev_train --stride 10 --K 5 --out outputs/runs/BOE-dev/Centers_5.npy
scripts/tmux/launch.sh pcc-exp0002 outputs/logs/exp/EXP-0002.log python scripts/train.py configs/experiments/EXP-0002_dev_A_elic.yaml
# 以下同様（EXP-0003 … EXP-0008）。実際の起動は scripts/exp/start_dev_ladder.sh（q1〜q3）
# 後続（現在のキューが終わると自動で開始）:
scripts/tmux/launch.sh pcc-q4 outputs/logs/exp/queue4.log scripts/exp/after_session.sh pcc-q2 configs/experiments/EXP-0012_dev_B2_knn_spherical.yaml
scripts/tmux/launch.sh pcc-q5 outputs/logs/exp/queue5.log scripts/exp/after_session.sh pcc-q3 configs/experiments/EXP-0013_dev_C1g_scan_geometric.yaml
scripts/tmux/launch.sh pcc-q6 outputs/logs/exp/queue6.log scripts/exp/after_session.sh pcc-q1 configs/experiments/EXP-0014_dev_C1_minb9.yaml
```

## 結果

### 途中経過（2026-11-18 18:35。同じステップ数での検証 bpp。08 の 200 フレーム）
| ステップ | 変種 | posQ4（16 bit） | posQ16（14 bit） | posQ64（12 bit） |
|---|---|---|---|---|
| 10k | A | 12.622 | 7.480 | 3.025 |
| 10k | B | 12.186（−3.5%） | 7.363（−1.6%） | 3.012（−0.4%） |
| 10k | C1 | 11.902（−5.7%） | 7.333（−2.0%） | 3.012（−0.4%） |
| 20k | A | 12.323 | 7.308 | 2.981 |
| 20k | B | 11.885（**−3.5%**） | 7.209（−1.4%） | 2.975（−0.2%） |
| 20k | C1 | 11.518（**−6.5%**） | 7.092（**−3.0%**） | 2.961（−0.6%） |
| 40k | A（最終、LR 減衰後） | 12.043 | 7.145 | 2.927 |

- 括弧内は同じステップの A との比。
- 速度（3 本を並行実行したとき）: A は 2.06 it/s（単独なら 7.7）、B と C1 は 1.06 it/s（単独なら約 2.5）。並行による総スループットの向上は約 13%。

## 考察（途中経過の時点）
- **G2（B が A より ≥ 2% 減）**: 16 bit では満たす（−3.5%）。14 bit では −1.4%、12 bit ではほぼ差がない。
- **G3（C1 が B より ≥ 1% 減）**: 16 bit で −3.1%、14 bit で −1.6% と満たす。走査候補、コサイン選別、球面の相対幾何の組み合わせは、素の kNN より明確に良い。
- 利得は高レートに集中している。ANA-0003 の予測（16 bit では孤立ノードが総ビットの 40%、14 bit では 15%）と整合する。
- 12 bit で効かない理由の候補: GFA の挿入が bit depth ≥ 11（≤ 128 mm）だけなので、12 bit では 1 レベルにしか入らない。しかもそのレベルは孤立が少なく、子の多いノードが多い。
- C1 と B の差は 3 要素（走査候補、cos 選別、球面の相対幾何）が混ざっている。分解には B + 球面幾何、C1 の距離選別版などの追加実験が要る。
- 最終判断は、40k ステップ（LR 減衰後）の比較で行う。
