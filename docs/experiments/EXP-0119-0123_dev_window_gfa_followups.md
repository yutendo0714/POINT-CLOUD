# EXP-0119〜0123: 窓 GFA の次の一手（2 次のモーメント、Oracle 用の学習、対照、強い土台）

- 日付: 2026-12-03 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: group `M4-dev-ablation`、run 名は実験 ID
- 出力: `outputs/runs/EXP-0119/` 〜
- 前の実験: [EXP-0115〜0118](EXP-0115-0118_dev_window_gfa.md)（W1 −6.01% = C1g × 2、W2 −5.74%）
- 方針: [ADR-0010](../decisions/ADR-0010_lanes_how_where_what.md)（筋の組み替え）、[提案書（2026-12-03）](../research/proposal_GLIC_point_cloud_2026-12-03.txt)
- 状態: 0119 と 0120 は学習中（2026-12-03 17:22 から。3 本同時で約 0.7 it/s、12/4 9:00〜9:30 ごろ完了の見込み）。0123 は 0119 の後、0121 → 0122 は 0120 の後（19:47 に組み直した。前は W0 の後）

## 目的・仮説
W1 は C1g × 2 と同じビットを、より安く出した。ただし最も細かいレベルでは負けている（b15 で −18.3% 対 −25.2%）。また、硬く選ぶ「どこ」（W2）は効かなかった。そこで次の 4 つを確かめる。

| ID | 筋 | 形 | 問い | 比べる相手 |
|---|---|---|---|---|
| 0119 | 1 | W1 ＋ 2 次のモーメント（`pos_moments: 2`） | 近傍の位置の共分散（面の向きと広がり）を渡すと、最も細かいレベルの負けが埋まるか（HB-70） | W1（0116）、C1g × 2（0048） |
| 0120 | 3 | W1 を、点・層ごとに選ぶ数をランダムにして学習（`k_mode: random`、k ∈ {0, 4, 8, 16, 32, 64, 全部}） | どの k でも使える 1 つのモデル。これで、点ごとの符号量と k の関係（次数・形の Oracle）を測る（HB-71、ANA-0006） | — |
| 0121 | 1 | Morton の窓を 2 層 | 走査順の層は効いているか（W1 は並べ方と層の数が同時に変わっていた。提案書 8 節） | W1、W0 |
| 0122 | 1 | 走査の窓を 2 層 | 同上 | W1、W0 |
| 0123 | 1 | W1 ＋ 市松模様 ＋ 5³（EXP-0107 の土台） | 強い土台でも、窓 GFA は C1g × 2 と並ぶか | 0107 / 0113（−9.72% / −9.51%）、0106 / 0111（GFA なし） |

判断の目安（1 seed、seed の幅は約 0.5 ポイント）:
- 0119 が W1 より良く、特に b14〜b15 が縮まれば、位置の表し方が細かいレベルの鍵。次は組ごとの位置（融合カーネル）や子ごとの Query（HB-75）。
- 0121 が W1 と同じなら、走査順は（この形では）効いていない。0122 との差で、2 つの並べ方の役割を見る。
- 0123 が 0107 と並べば、窓 GFA を最良の形の土台にできる（同じビットで速い）。

## 実装（`src/pcc/models/context/gfa_window.py`、2026-12-03）
- `pos_moments: 2`: 値に、窓の中の相対座標の積（xx、yy、zz、xy、xz、yz）を足す。注意の後で E[p pᵀ] − μμᵀ（共分散、平行移動に依らない）を作り、slog して位置のメッセージに足す。組ごとの計算はない。
- `k_mode: random`: 学習のとき、点・層ごとに k を `k_choices` から一様に引く（0 は「メッセージなし」）。評価では全部を見る。評価用に、`k_eval`（全点で同じ k）と `k_override`（{bit depth: 点ごとの k}）で外から k を決められる。
- 上位 k を厳密に: 同点のときは鍵の位置の順で切り、ちょうど min(k, 候補の数) 個にする（前はしきい値で、同点のとき k を超えることがあった。提案書 8 節）。実際に選んだ数の平均を `last_stats["degree_mean"]` に記録する。
- 鍵がひとつもない点（k = 0）: 融合カーネルには全部の鍵を見せてから出力を 0 にする。完全に隠した行は、逆伝播で NaN の勾配を出し、AMP のステップが飛ばされていた（W1〜W3 には該当する点がなく、影響なし）。
- テスト 27 件（`tests/test_gfa_window.py`）はすべて通過。点ごとの参照実装との一致（2 次のモーメントも含む）、同点での k の厳密さ、k の決め方（ランダム、評価、上書き）、学習前は ELiC と同じ、AMP の学習。

## smoke（2026-12-03、40 step、wandb なし）
| ID | 40 step の損失 | メモリ | 速さ（W3 の学習と同時） |
|---|---|---|---|
| 0119 | 35.7 → 20.5 | 2.6 GB | 1.03 it/s |
| 0120 | 35.7 → 22.2 | 2.4 GB | 1.01 it/s |
| 0123 | 34.4 → 25.5 | 2.9 GB | 0.71 it/s |

## 実行コマンド
```bash
C=configs/experiments
for id in EXP-0073 EXP-0074 EXP-0077 EXP-0059 EXP-0066 EXP-0079 EXP-0047 EXP-0034; do touch outputs/queue/skip/$id; done
scripts/tmux/launch.sh pcc-q1a outputs/logs/exp/queue1a_20261203_172207.log scripts/exp/run_queue.sh \
  $C/EXP-0119_dev_W1_moments.yaml $C/EXP-0123_dev_W1_parity_k5.yaml
scripts/tmux/launch.sh pcc-q3a outputs/logs/exp/queue3a_20261203_172207.log scripts/exp/run_queue.sh \
  $C/EXP-0120_dev_W1_random_k_oracle.yaml
scripts/tmux/launch.sh pcc-q1b outputs/logs/exp/queue1b_20261203_172207.log scripts/exp/after_session.sh pcc-qA3 \
  --clear-skip EXP-0073,EXP-0074,EXP-0077,EXP-0059,EXP-0066,EXP-0079,EXP-0047,EXP-0034 \
  $C/EXP-0121_dev_W_morton_x2.yaml $C/EXP-0122_dev_W_scan_x2.yaml $C/EXP-0077_dev_C1g_rope.yaml \
  $C/EXP-0073_dev_C1g_dist_sph.yaml $C/EXP-0066_dev_glic_faithful_posmsg.yaml $C/EXP-0059_dev_C1g_ctx_lr3.yaml \
  $C/EXP-0047_dev_C1g_all_levels.yaml $C/EXP-0074_dev_C1g_entropy_degree.yaml \
  $C/EXP-0034_dev_C1g_sparsity_degree.yaml $C/EXP-0079_dev_C1g_multirate.yaml

# 19:47 組み直し: 上の pcc-q1b（待っていただけ）を止め、0121 / 0122 は q3a（0120）の後、延期分は q1c（qA3 の後）に回した。
# 延期の印は qA3 の一覧にも残っているので、消すのは qA3 が終わってから（q1c の --clear-skip）。
tmux kill-session -t =pcc-q1b
scripts/tmux/launch.sh pcc-q1b outputs/logs/exp/queue1b_20261203_194705.log scripts/exp/after_session.sh pcc-q3a \
  $C/EXP-0121_dev_W_morton_x2.yaml $C/EXP-0122_dev_W_scan_x2.yaml
scripts/tmux/launch.sh pcc-q1c outputs/logs/exp/queue1c_20261203_194705.log scripts/exp/after_session.sh pcc-qA3 \
  --clear-skip EXP-0073,EXP-0074,EXP-0077,EXP-0059,EXP-0066,EXP-0079,EXP-0047,EXP-0034 \
  $C/EXP-0077_dev_C1g_rope.yaml $C/EXP-0073_dev_C1g_dist_sph.yaml $C/EXP-0066_dev_glic_faithful_posmsg.yaml \
  $C/EXP-0059_dev_C1g_ctx_lr3.yaml $C/EXP-0047_dev_C1g_all_levels.yaml $C/EXP-0074_dev_C1g_entropy_degree.yaml \
  $C/EXP-0034_dev_C1g_sparsity_degree.yaml $C/EXP-0079_dev_C1g_multirate.yaml
```

## 結果
（未）

## 考察
（未）
