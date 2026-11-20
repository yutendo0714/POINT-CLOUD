# EXP-0002〜0038: 開発プロトコルでの比較（すべてゼロからの学習）

- 開始: 2026-11-18 / 最終更新: 2026-11-20 18:30
- マイルストーン / ブランチ: M3–M5 / m4/gfa3d
- 設定: `configs/experiments/_dev_base.yaml`（40k）、`_dev100k_base.yaml`（100k）と、実験ごとの `EXP-XXXX_*.yaml`
- wandb: project `POINT-CLOUD`、group `M4-dev-ablation`（100k は `M4-dev-long`）。run 名 = 実験 ID
- 出力: `outputs/runs/EXP-XXXX/`（チェックポイント、検証 CSV `val_final.csv`、config.yaml）
- 方針: 判断に使う実験は、すべてゼロからの適切な学習で行う（[ADR-0005](../decisions/ADR-0005_proper_training_for_decisions.md)）。2026-11-20 の結果を受けた計画の変更は [ADR-0006](../decisions/ADR-0006_geometric_selection_over_feature_similarity.md)。

## 共通設定
| 項目 | 値 |
|---|---|
| 学習データ | SemanticKITTI 00–07, 09, 10（全スキャン）、posQ=4（16 bit）、z 軸のランダム回転 |
| 検証データ | 08 を 10 スキャンおきに使い、先頭 200 枚。posQ = 4 / 16 / 64（16 / 14 / 12 bit） |
| BoE 中心 | 開発用の学習分割から 10 スキャンおきに k-means（K=5）。`outputs/runs/BOE-dev/Centers_5.npy` を全 run で共有 |
| 学習 | 40k ステップ、Adam 5e-4、30k / 37k で ×0.1、AMP、バッチ 1。初期値とデータ順は seed で固定し、全変種でそろえる |
| GFA-3D | bit depth ≥ 11 に挿入、k̄=12（EXP-0036 は 24）、ヘッド 4、メッセージに相対位置を加算。グラフは同じレベルのサイトで共有 |

## 結果（40k、ゼロから、08 の 200 フレーム。2026-11-21 時点で完了した 16 本）
推定 bpp。Δ は A（EXP-0002、seed 0）との比。BD-rate は同一歪み（posQ 4 / 16 / 64 の bpp 比の幾何平均）。

| 変種 | ID（seed） | posQ4 | posQ16 | posQ64 | BD-rate | wandb |
|---|---|---|---|---|---|---|
| A: ELiC | 0002（0） | 12.043 | 7.145 | 2.927 | ±0 | [53xviw9e](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/53xviw9e) |
| A | 0027（1） | 12.040（−0.03%） | 7.148（+0.04%） | 2.927（−0.02%） | −0.00% | [dmu2lro5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/dmu2lro5) |
| A | 0028（2） | 12.090（+0.39%） | 7.168（+0.32%） | 2.933（+0.18%） | +0.30% | [z4qtl8c1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/z4qtl8c1) |
| B: 直交座標の kNN（距離選別） | 0003（0） | 11.488（−4.61%） | 7.003（−1.99%） | 2.924（−0.12%） | −2.26% | [otctabr5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/otctabr5) |
| B | 0029（1） | 11.486（−4.63%） | 7.008（−1.92%） | 2.924（−0.13%） | −2.24% | [aijogcxd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/aijogcxd) |
| C1: 走査候補 + **cos 選別** + 球面幾何 | 0004（0） | 11.229（−6.76%） | 6.926（−3.07%） | 2.911（−0.55%） | −3.49% | [lqf2iu64](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/lqf2iu64) |
| C1 | 0030（1） | 11.246（−6.62%） | 6.943（−2.83%） | 2.919（−0.29%） | −3.28% | [4g1wotnk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/4g1wotnk) |
| B2: B + 球面幾何 | 0012（0） | 11.110（−7.75%） | 6.906（−3.35%） | 2.909（−0.61%） | −3.95% | [iojyqqco](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/iojyqqco) |
| **C1g: 走査候補 + 距離選別 + 球面幾何** | 0013（0） | **11.006（−8.62%）** | **6.898（−3.46%）** | 2.911（−0.54%） | **−4.27%** | [dm1lqjfw](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/dm1lqjfw) |
| C2: C1 + GLIC の適応次数 | 0005（0） | 11.260（−6.50%） | 6.941（−2.86%） | 2.913（−0.49%） | −3.32% | [vmcczk00](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/vmcczk00) |
| C3: C1 + 親の符号量による次数 | 0006（0） | 11.267（−6.45%） | 6.943（−2.83%） | 2.914（−0.46%） | −3.28% | [ojehy089](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ojehy089) |
| D: C1 + 距離比例の次数 | 0007（0） | 11.259（−6.51%） | 6.928（−3.03%） | 2.911（−0.57%） | −3.40% | [7v69grv3](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/7v69grv3) |
| C1-b9: C1 を bit depth 9 から（HB-17） | 0014（0） | 11.222（−6.82%） | 6.900（−3.42%） | **2.885（−1.44%）** | −3.92% | [b6s9mnfo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/b6s9mnfo) |
| P: 球面 PE のみ（グラフなし） | 0008（0） | 11.923（−1.00%） | 7.103（−0.59%） | 2.931（+0.12%） | −0.49% | [o7i8ltwo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/o7i8ltwo) |

再現コマンド:
```bash
python scripts/analysis/compare_runs.py --ref EXP-0002 --runs EXP-0027 EXP-0028 EXP-0003 EXP-0029 EXP-0004 EXP-0030 EXP-0012 EXP-0013 EXP-0005 EXP-0006 EXP-0007 EXP-0008 --csv val_final.csv
```

### seed によるばらつき
- A の 3 seed の幅: posQ4 で 0.39%、BD-rate で 0.30%。
- B（2 seed）と C1（2 seed）の BD-rate の差は 0.02 と 0.21 ポイント。
- **0.4 ポイントを超える BD-rate の差は、seed のばらつきより大きい**と見てよい。

### レベル別のビット（posQ4、1 点あたり bit、A 比）
| bit depth | A | B | C1 | B2 | C1g | P |
|---|---|---|---|---|---|---|
| 12（64 mm） | 1.973 | −2.2% | −3.2% | −3.3% | −3.2% | −0.9% |
| 13（32 mm） | 2.252 | −4.0% | −6.0% | −6.7% | −7.2% | −1.2% |
| 14（16 mm） | 2.358 | −6.9% | −10.3% | −11.7% | **−13.1%** | −1.6% |
| 15（8 mm） | 2.543 | −9.8% | −13.9% | −16.5% | **−18.9%** | −1.4% |

## 考察
- **EXP-0014（C1 を bit depth 9 から、HB-17）**: BD-rate −3.92%。bit depth 11 からの C1（−3.49% / −3.28%、2 seed）より約 0.5 ポイント良い。seed の幅（約 0.2〜0.3）を超えている。
  - 効いたのは低レート側。posQ64（12 bit）で −1.44%。これまでのどの変種よりも良い（C1 は −0.55% / −0.29%、C1g は −0.54%）。
  - レベル別に見ると、これまで改善がほぼ 0 だった b09 / b10 で −1.0% / −1.4%。粗いレベルでもグラフ文脈が効く。
  - 「粗いレベルは 3³ の畳み込みで足りる」という予想は、この条件では外れた。C1g を全レベルに入れる EXP-0047 と、低い bit depth から始める組み合わせを確かめたい。
1. **H1（グラフで受容野を広げる）は効く。** 素の kNN（B）で BD-rate −2.25%（16 bit で −4.6%）。2 つの seed でほぼ同じ値（差 0.02 ポイント）。
2. **H2 の分解で、効いている要素が分かった。**
   - **球面の相対幾何**（Δr、Δaz·r、Δel·r を辺の特徴に入れる）が大きい。B → B2 で −2.25% → −3.95%。
   - **走査候補**（隣接リング）も上乗せになる。B2 → C1g で −3.95% → −4.27%。16 bit では −7.75% → −8.62%。
   - **この条件では、GLIC 由来のコサイン選別は距離選別を下回った。** 同じ候補で C1g −4.27%、C1 −3.4%（差 0.8 ポイント、seed のばらつきの 2 倍以上）。
     - ただし 40k、k̄=12、s0 / s1 という 1 つの条件での結果で、見切りではない。100k、近傍の数、混ぜ方、挿入位置を変えて検証を続ける（[仮説バンク](../research/07_hypothesis_bank.md)）。
3. **H3（適応次数）は、コサイン選別の上では効果なし。** GLIC の特徴 RMS（C2）、親の符号量（C3）、距離比例（D）のいずれも C1 と差がない（±0.1 ポイント）。距離選別の上での検証は EXP-0034 / 0035。
4. **H7: 絶対角だけ（P）では効果が小さい**（−0.49%）。利得の大半は近傍（グラフ）から来ている。
5. **利得は最も細かいレベルに集中している**（C1g で bit depth 15 は −18.9%）。ANA-0003 の予測（孤立した細かいノードが総ビットの約 40%）と整合する。12 bit（posQ64）ではまだ小さい（−0.5% 前後）。
6. **GLIC のアイデアへの含意。**
   - 「グラフで、どこを見るかを広げる」は効く。ただし LiDAR では、効いているのは**幾何で決めた近傍と、走査構造を意識した相対幾何**である。
   - GLIC の「特徴が似ている近傍を選ぶ」「複雑さで次数を変える」は、そのまま移しても効かなかった。
   - 機構の仮説: 占有の予測で効くのは、幾何的に近い点がどこにあるかという情報。特徴が似た点は冗長で、新しい情報が少ない。
   - 内容適応を生かすなら、幾何と特徴を合わせて学習で選ぶ方向が次の候補になる（未着手）。

## 実行中・予約中（2026-11-20 20:10）
| ID | 変種 | 仮説 | 状態 |
|---|---|---|---|
| EXP-0019 | GLIC に忠実な版（s0: 局所 GN、s1: 大域 GS） | H4 / GLIC の移植 | 実行中（q4、26k） |
| EXP-0020 | C1 + 大域格子 64 | H4 | 実行中（q5、16k） |
| EXP-0014 | C1 を bit depth 9 から | H6 / HB-17 | **完了**（上の表。低レートで最良） |
| EXP-0021 | **C1g** を s2 のみ（A 寄り） | H5 | 予約（q4）。2026-11-20 に C1 から C1g に変更 |
| EXP-0022 | **C1g** + s2（A と B） | H5 | 予約（q5）。同上 |
| EXP-0023 | **C1g** + P | H7 | 予約（q6）。同上 |
| EXP-0034 | C1g + 疎さによる適応次数 | H3（距離選別の上で） | 予約（q7） |
| EXP-0035 | C1g + 親の符号量による次数 | H3（同上） | 予約（q8） |
| EXP-0036 | C1g で k̄=24 | 予算 | 予約（q9） |
| EXP-0037 | C1g（seed 1） | 再現性 | 予約（q7） |
| EXP-0038 | B2（seed 1） | 再現性 | 予約（q8） |
| EXP-0039 | 学習したスコアによる近傍の選別（attn_topk） | GLIC の内容適応の別の形 | 予約（q7 の先頭） |
| EXP-0040 | 選ばずに全候補へソフトに重み付け（k̄=64） | GLIC の内容適応の別の形 | 予約（q8 の先頭） |
| EXP-0041 | R-A: RENO（別のベース） | ベースの手法 | 予約（q7） |
| EXP-0042 | R-B2: RENO + B2 文脈 | 知見が別のベースでも成り立つか | 予約（q9） |
| EXP-0043 | R-C1g: RENO + C1g 文脈 | 同上 | 予約（q8） |
| EXP-0044 | R-C1: RENO + cos 選別 | 「cos 選別 < 距離選別」が別のベースでも成り立つか | 予約（q9） |
| EXP-0045 | 混合選別（半分は距離、半分はコサイン） | HB-03 | 予約（q8） |
| EXP-0046 | コサイン選別で k̄=24 | HB-02 | 予約（q9） |
| EXP-0047 | C1g を全レベルに適用（bit depth ≥ 3） | HB-16 | 予約（q7） |
| EXP-0048 | C1g を各サイト 2 層に重ねる | HB-19 | 予約（q8） |
| EXP-0049 / 0050 | ELiC-Large（D=64）、ELiC-Large + C1g | HB-21 | 予約（q7 / q8） |
| EXP-0051 | コサイン選別 + 球面 PE | HB-22 | 予約（q9） |
| EXP-0052 | C1g を 100k（C1 100k と対にする） | HB-01 / HB-31 | 予約（q9） |
| EXP-0053 | **似ていない近傍を選ぶ**（反コサイン） | HB-06（冗長性の仮説を直接確かめる） | 予約（q7） |
| EXP-0031 / 0032 / 0033 | A / B / C1 を 100k | 40k のプロトコルの妥当性 | 延期（q7 / q9 / q8 の最後） |
| EXP-0056 | レベルで選び方を変える: 粗いレベル（bit depth < 13）はコサイン、細かいレベルは距離 | HB-07 | 予約（q10、q9 の後） |
| EXP-0057 | その逆: 粗いレベルは距離、細かいレベルはコサイン | HB-07 | 予約（q11、q8 の後） |
| EXP-0058 | C1g + 相対位置の Fourier 特徴（sin / cos(πd / 2^j)、j < 4） | HB-23 | 予約（q10） |
| EXP-0059 | C1g で、文脈モジュールだけ学習率 3 倍 | HB-30 | 予約（q12、q7 の後） |

## 実行コマンド
```bash
source env/activate.sh
python scripts/compute_boe_centers.py --seqs dev_train --stride 10 --K 5 --out outputs/runs/BOE-dev/Centers_5.npy
python scripts/train.py configs/experiments/<EXP>.yaml        # 実際は tmux のキュー（scripts/exp/run_queue.sh, after_session.sh）
# 後回しにする run: outputs/queue/skip/<EXP-ID> を置くと、キューはその run を飛ばす（after_session.sh --clear-skip で解除）
```
