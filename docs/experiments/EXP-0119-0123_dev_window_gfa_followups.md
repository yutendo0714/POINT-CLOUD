# EXP-0119〜0123: 窓 GFA の次の一手（2 次のモーメント、Oracle 用の学習、対照、強い土台）

- 日付: 2026-12-03 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: group `M4-dev-ablation`、run 名は実験 ID
- 出力: `outputs/runs/EXP-0119/` 〜
- 前の実験: [EXP-0115〜0118](EXP-0115-0118_dev_window_gfa.md)（W1 −6.01% = C1g × 2、W2 −5.74%）
- 方針: [ADR-0010](../decisions/ADR-0010_lanes_how_where_what.md)（筋の組み替え）、[提案書（2026-12-03）](../research/proposal_GLIC_point_cloud_2026-12-03.txt)
- 状態: すべて完了（0119 12/4 8:50、0120 9:31、0121 12/5 0:33、0123 7:05、0122 13:05）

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

# 12/4 14:49: 0119 の結果を受けて、EXP-0124（W1 ＋ 特徴と相対位置の積、HB-77）を q1c の先頭に入れた（q1c は待っていただけ）
tmux kill-session -t =pcc-q1c
scripts/tmux/launch.sh pcc-q1c outputs/logs/exp/queue1c_20261204_144934.log scripts/exp/after_session.sh pcc-qA3 \
  --clear-skip EXP-0073,EXP-0074,EXP-0077,EXP-0059,EXP-0066,EXP-0079,EXP-0047,EXP-0034 \
  $C/EXP-0124_dev_W1_cross.yaml \
  $C/EXP-0077_dev_C1g_rope.yaml $C/EXP-0073_dev_C1g_dist_sph.yaml $C/EXP-0066_dev_glic_faithful_posmsg.yaml \
  $C/EXP-0059_dev_C1g_ctx_lr3.yaml $C/EXP-0047_dev_C1g_all_levels.yaml $C/EXP-0074_dev_C1g_entropy_degree.yaml \
  $C/EXP-0034_dev_C1g_sparsity_degree.yaml $C/EXP-0079_dev_C1g_multirate.yaml
```

## 結果（dev、40k、seed 0。ELiC の A（EXP-0002）比）
| ID | 形 | posQ4 | posQ16 | posQ64 | ELiC 比 | wandb |
|---|---|---|---|---|---|---|
| 0048 | C1g × 2（比べる相手） | 10.625（−11.78%） | 6.787（−5.01%） | 2.900（−0.92%） | −6.01% | [98svnx5o](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/98svnx5o) |
| 0116 | W1（比べる相手） | 10.822（−10.14%） | 6.731（−5.80%） | 2.872（−1.90%） | −6.01% | [it2cvdde](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/it2cvdde) |
| **0119** | **W1 ＋ 2 次のモーメント** | 10.795（−10.37%） | 6.712（−6.06%） | 2.869（−1.99%） | **−6.20%** | [rafkkgpp](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/rafkkgpp) |
| 0120 | W1 を、選ぶ数をランダムにして学習（評価は全部の鍵） | 11.026（−8.45%） | 6.807（−4.73%） | 2.885（−1.43%） | −4.92% | [dae977zo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/dae977zo) |
| **0121** | **Morton の窓 × 2** | 10.712（−11.06%） | 6.721（−5.94%） | 2.866（−2.11%） | **−6.44%** | [ya43r3xd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ya43r3xd) |
| 0122 | 走査の窓 × 2 | 11.510（−4.43%） | 6.908（−3.32%） | 2.888（−1.36%） | −3.04% | [vfuhmgch](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/vfuhmgch) |

レベル別（posQ4、ELiC 比）:

| | b11 | b12 | b13 | b14 | b15 |
|---|---|---|---|---|---|
| C1g × 2 | −2.2% | −5.0% | −10.1% | **−17.8%** | **−25.2%** |
| W1 | −3.7% | −6.9% | −9.8% | −14.3% | −18.3% |
| 0119（W1 ＋ 2 次のモーメント） | **−4.0%** | **−7.2%** | −10.1% | −14.5% | −18.6% |
| 0120（ランダムな k で学習） | −2.9% | −5.5% | −8.2% | −12.0% | −15.5% |
| 0121（Morton × 2） | **−4.3%** | −6.8% | **−10.2%** | −15.8% | −21.0% |
| 0122（走査 × 2） | −2.8% | −4.3% | −4.8% | −5.8% | −6.2% |

強い土台（市松模様 ＋ 5³）の上（ELiC 比）:

| ID | 形 | posQ4 | posQ16 | posQ64 | ELiC 比 | wandb |
|---|---|---|---|---|---|---|
| 0106 / 0111 | GFA なし（seed 0 / 1） | 11.290 / 11.267 | 6.773 / 6.749 | 2.814 / 2.803 | −5.12% / −5.41% | — |
| 0107 / 0113 | C1g × 2（seed 0 / 1） | 10.295 / 10.300 | 6.491 / 6.514 | 2.773 / 2.782 | −9.73% / −9.51% | — |
| **0123** | **W1** | **10.202（−15.29%）** | **6.404（−10.37%）** | **2.746（−6.19%）** | **−10.70%** | [ry7l3tsh](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ry7l3tsh) |

| 強い土台の上（posQ4） | b11 | b12 | b13 | b14 | b15 |
|---|---|---|---|---|---|
| GFA なし（0106 / 0111） | −4.3% / −4.8% | −5.9% / −6.4% | −6.3% / −6.5% | −7.6% / −7.7% | −7.9% / −7.8% |
| C1g × 2（0107 / 0113） | −6.9% / −6.4% | −9.9% / −9.4% | −13.4% / −13.3% | −19.6% / −19.8% | −24.9% / −25.4% |
| W1（0123） | **−8.2%** | **−11.9%** | **−14.5%** | **−20.1%** | −24.7% |

## 考察
- **0119（2 次のモーメント）: −6.20%。W1 より 0.19 ポイント良い（seed の幅の範囲）。** どのレベルも少しずつ良くなった。ただし、**最も細かいレベルで C1g × 2 に負けている分は、ほとんど埋まらなかった**（b14 で 3.3 ポイント、b15 で 6.6 ポイントの差が残る）。
  - 近傍の位置の広がりや向き（共分散）は、細かいレベルに足りないものではなかった（この形では）。
  - 次の疑い:
    - メッセージに「どの近傍がどの方向にあるか」が入っていない。値は特徴の重み付き平均と、位置の平均・共分散を別々に受け取るだけ。C1g は、辺ごとの幾何の MLP で値そのものを変えている。
    - 注意のロジットに距離（r）が入っていない。RoPE は方位角と仰角だけ。
    - RoPE の周波数が少ない。ヘッドの次元が 8 なので、角度ごとに 2 つ。
  - 差の大きさ: W1 の b14 と b15 が C1g × 2 と同じになれば、posQ4 で約 2.4% 減る（0.256 bpp）。窓 GFA の粗いレベルの強みを保ったまま、細かいレベルを埋めるのが、次の大きな伸びしろ。
- **0123（W1 を強い土台に載せる）: −10.70%。最良を更新した**（C1g × 2 版は −9.73% / −9.51%。1 seed 対 2 seed）。
  - b11〜b14 で C1g × 2 版より良く、最も細かい b15 は並ぶ。dev の土台で見えた最も細かいレベルの負け（b15 で 6.6 ポイント）は、5³ の畳み込みの上では消えた。
  - 畳み込み（5³）が近い幾何を受け持ち、窓 GFA が広い文脈（128 個の候補）を受け持つ、と読む。0119（2 次のモーメント）や 0124（特徴と相対位置の積）で、窓 GFA の中に近い幾何を足しても埋まらなかったことと合う。
  - 判断の目安「0123 が 0107 と並べば、窓 GFA を最良の形の土台にできる」を上回った。窓 GFA を今後の主な土台にする（seed の確認 EXP-0126 を待つ）。
- **0121（Morton × 2）: −6.44%、0122（走査 × 2）: −3.04%。** W1（Morton → 走査、−6.01%）より Morton × 2 が良い。
  - 走査順の窓は、2 層目としても単独でも Morton の窓に及ばない（この形で）。特に細かいレベルで弱い（0122 の b15 −6.2%）。走査順の 1 次元の列では、空間的に近い点が窓に入りにくいため、と読む。
  - W1 の細かいレベルの負けの一部は、走査の層が弱いことだった（b15: Morton × 2 −21.0%、W1 −18.3%）。
  - 次: Morton × 2 の強い土台版（EXP-0125）、Morton → ずらした Morton（EXP-0127、Swin のずらした窓にあたる）。
- **0120（選ぶ数をランダムにして学習）を全部の鍵で評価すると −4.92%。W1 より 1.1 ポイント悪い。** ランダムな k で学習した代わりに、全部の鍵での性能は落ちた。0120 は Oracle の先生（どの k でも分布の中）として使う。候補の形ではない。正式版の Oracle は [ANA-0007](../analysis/ANA-0007_oracle_degree_formal.md)。
