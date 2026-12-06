# EXP-0130〜0135: ノードの群で符号化の段を分ける（提案書の EXP-B0、G07 / G08）

- 日付: 2026-12-06 〜
- マイルストーン / ブランチ: フェーズ 2、m5/graph-principle
- wandb: group `M5-graph-principle`、run 名は実験 ID
- 出力: `outputs/runs/EXP-0130/` 〜
- 方針: [ADR-0011](../decisions/ADR-0011_graph_as_compression_principle.md)、[提案書（2026-12-06）](../research/proposal_graph_compression_principle_2026-12-06.txt) の G07 / G08 と EXP-B、[仮説バンク HB-78](../research/07_hypothesis_bank.md)
- 状態: 0130 は 2026-12-06 21:56 から（pcc-qf1）。0132 → 0133 は 0125 の後（pcc-qf2）、0131 → 0134 は 0126 の後（pcc-qf3）、0135 は 0130 の後（pcc-qf1）

## 目的・仮説
細かいレベル（b14、b15 で総ビットの約 43%）では、ノードの子はほぼ 1 つで、符号量の大半は「その子が 8 つのどこか」に使われる。近傍のノードの実際の子の位置は、粗い幾何よりずっと直接の手がかりになるはず。
今の ELiC は 1 レベルを 2 段（Q1 → Q2）で符号化する。Q1 は同じレベルの子の情報を何も見ない。Q2 は Q1 を見る（市松模様の子の分け方で −2.3%、HB-48）。

**仮説（HB-78）**: 各段をノードの 2 群で分け、Q1(A) → Q1(B) → Q2(A) → Q2(B) の順に符号化する。B 群が、先に復号した A 群の記号を文脈に使えば、総ビットが減る。

- 各段は、今の 2 段が見ていたものをすべて見たうえで、情報を足すだけになる（Q2(A) は Q1 を全部見る）。順をこう組むと、A 群の予測は今のモデルと同じ条件のまま。
- 代わりに、分割したレベルでは、復号の逐次の段が 2 → 4 に増える。
- 新しさの注意: ノードを群に分けて先の群を文脈に使うことは、ECM-OPCC や EHEM（格子の市松模様の 2 群）に前例がある。ここでは、群の分け方を、並べたノードの列（Morton 順）に沿って決めることと、窓 GFA で遠くの A のノードから運ぶことを試す。

| ID | 土台 | 分け方（B 群） | A 群の記号 | 運び手 | 問い | 比べる相手 |
|---|---|---|---|---|---|---|
| 0130 | 最良（0123: W1 ＋ 市松模様 ＋ 5³） | Morton 順で奇数番目 | 入れる | 5³ の残差畳み込み ＋ Morton 窓 GFA | 段を分けると、最良のモデルの上でも総ビットが減るか | 0123 / 0126 / 0135（分けない、3 seed） |
| 0131 | 同上 | 格子の市松模様（x + y + z が奇数） | 入れる | 同上 | 並べた列に沿って分ける（0130）と、格子で分ける（EHEM 型）のどちらが良いか。孤立したノードが多いと、格子の分け方では近くに A のノードがないことが多い | 0130 |
| 0132 | 同上 | Morton 順で奇数番目 | **入れない** | 同上 | 容量の対照。0130 − 0132 = 記号の価値、0132 − 0123 = 層を足したことの効き | 0130、0123 |
| 0133 | 強い土台だけ（0106: 市松模様 ＋ 5³、GFA なし） | Morton 順で奇数番目 | 入れる | 5³ の残差畳み込みのみ | 遠くまで運ぶ GFA なしでも、段を分けると効くか | 0106 / 0111、0130 |
| 0134 | 0130 の seed 1 | | | | 再現性 | 0126 |
| 0135 | 0123 の seed 2（分けない） | — | — | — | 基準の 3 つ目の seed（ばらつきの幅） | 0123、0126 |

どれも 40k、ゼロから、dev の学習・検証のフレーム、seed 0（0134 は 1、0135 は 2）。分割は b ≥ 11（窓 GFA と同じレベル）。

## 実装
- [model.py](../../src/pcc/models/elic/model.py): `node_split`（`rule`: morton / checker / random、`min_bitdepth`、`inject`、`ctx`）。
  - 群の分け方 `split_groups()` は、そのレベルの復号済みの座標だけから決まる（Morton 順の番号の偶奇、座標の和の偶奇、座標のハッシュ）。
  - B 群の段（`NodeSplitHead`）: A 群の記号を 17 通りの埋め込み（16 の記号 ＋「まだ復号していない」）で足し、5³ の残差畳み込みと Morton 窓 GFA で運び、その段の頭と同じ形の頭で予測する。
  - 初期化: 埋め込みと畳み込みの出力をゼロ、頭はその段の頭の写し。学習前は、分けないモデルと全く同じ符号量になる。分割の層は最後に作るので、ほかの重みの初期値は 0123 と同じ。
- [codec.py](../../src/pcc/coding/codec.py): 分割したレベルでは、1 つの段を A 群と B 群の 2 つのかたまりで符号化する。B 群の確率は、A 群を復号した後に計算する。
- テスト: [tests/test_node_split.py](../../tests/test_node_split.py) の 7 件。
  - 分け方の規則。
  - 学習前は分けないモデルと同じ符号量。
  - B 群の予測が自分の記号を読まないこと（記号を入れ替えて、どの予測が動くかを見る）。
  - 実際の符号化での往復（正確に復元、推定の 1% 以内）。
- 既存のテスト（test_codec、test_elic_port、test_gfa_window）も通る。test_gfa_window の 2 件は、test_codec と同じプロセスで流すとメモリの上限（25%）を引き継いで OOM になるが、単独では通る（前からの性質）。

## smoke（2026-12-06）
- 0130 の 40 step の検証（posQ4）は 23.80、メモリは 3.4 GB。速度は、ほかの 2 本と同時で 0.33 it/s（分けない 0123 は同じ条件で 0.42〜0.46 it/s。約 25% 遅い）。
- **最初の数 step で NaN が出た**（step 2〜7）。調べた結果は次のとおり（scratchpad の nan_probe）。
  - 原因は分割の経路ではなかった。2 回目の更新の後、BoE の 1 つ（core 3）の基準の畳み込み（prior_s1_resnet）の活性化が、29 → 170 万に跳ね、予測の頭（fp16）があふれていた。
  - 5³ の畳み込み（入力 4,000）、正規化なし、Adam の最初の数 step（どの重みもほぼ ±lr 動く）の組み合わせで起きる、学習の始めの不安定さ。分けない 0123 も、同じ時期に損失が 52 bpp まで跳ねている。
  - AMP の GradScaler が NaN の step を飛ばし、step 8 で正常に戻った。設計は変えずに走らせる。最初の数千 step を 0123 の学習曲線と比べて監視する。

## 実行コマンド
```bash
C=configs/experiments
scripts/tmux/launch.sh pcc-qf1 outputs/logs/exp/queuef1_20261206_215630.log scripts/exp/run_queue.sh \
  $C/EXP-0130_dev_W1_parity_k5_split_morton.yaml $C/EXP-0135_dev_W1_parity_k5_seed2.yaml
scripts/tmux/launch.sh pcc-qf2 outputs/logs/exp/queuef2_20261206_215630.log scripts/exp/after_session.sh pcc-q1d \
  $C/EXP-0132_dev_W1_parity_k5_split_noinject.yaml $C/EXP-0133_dev_A_parity_k5_split_morton.yaml
scripts/tmux/launch.sh pcc-qf3 outputs/logs/exp/queuef3_20261206_215630.log scripts/exp/after_session.sh pcc-q1e \
  $C/EXP-0131_dev_W1_parity_k5_split_checker.yaml $C/EXP-0134_dev_W1_parity_k5_split_morton_seed1.yaml
```

## 結果
（未）

測るもの:
- 総ビット（posQ 4 / 16 / 64、ELiC の A（EXP-0002）比）と、レベル別。
- **同じモデルの中の A 群と B 群のビット**（レベル別、孤立したノードかどうか別）。2 つの群は、統計的にはほぼ同じ集団なので、B − A が記号の価値の直接の推定になる（seed のばらつきなし）。
- 速度（推論と学習の step）。実際の符号化での復号時間（段が増えた分）。

## 考察
（結果が出たら書く）
