# EXP-0124〜0129: 窓 GFA の次の一手（値の方向、Morton × 2 の強い土台版、seed、ずらした窓、学習率、公平な比較）

- 日付: 2026-12-04 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: group `M4-dev-ablation`、run 名は実験 ID
- 出力: `outputs/runs/EXP-0124/` 〜
- 前の実験: [EXP-0115〜0118](EXP-0115-0118_dev_window_gfa.md)、[EXP-0119〜0123](EXP-0119-0123_dev_window_gfa_followups.md)
- 方針: [ADR-0009](../decisions/ADR-0009_window_gfa_design.md)、[ADR-0010](../decisions/ADR-0010_lanes_how_where_what.md)
- 状態: 0124 は完了（12/5 9:22）。0125（q1d）と 0126（q1e）は 12/6 13:17 から（約 0.4〜0.5 it/s、12/7 夕方ごろ完了）。**0127、0128、0129 は 2026-12-06 20:46 に延期**（研究の軸を移したため。[ADR-0011](../decisions/ADR-0011_graph_as_compression_principle.md)。目印は `outputs/queue/skip/`、設定は残してある）。0125 / 0126 も、ユーザーの提案で **2026-12-06 22:21 に一時停止**した（step 16,100 / 15,900。GPU をフェーズ 2 に回すため）。step 15,000 の checkpoint から再開できる（`python scripts/train.py <config>` が `ckpt_last.pt` から続ける。ただし再開後のデータの順は、止めずに走らせた場合と同じにはならない）

## 目的・仮説
| ID | 土台 | 形 | 問い | 比べる相手 |
|---|---|---|---|---|
| 0124 | dev | W1 ＋ 特徴と相対位置の積（`cross_pos: true`、HB-77） | 値に「どの近傍がどの方向にあるか」を入れると、最も細かいレベルの負けが埋まるか | W1（0116）、0119、C1g × 2（0048） |
| 0125 | 強い土台 | Morton の窓 × 2 | dev で Morton × 2（−6.44%）が W1（−6.01%）を上回った。強い土台でも上回り、最良を伸ばすか | 0123（W1 強い土台、−10.70%）、0107 / 0113 |
| 0126 | 強い土台 | W1（0123 の seed 1） | 最良（−10.70%）の再現。C1g × 2 版は seed 0 / 1 で −9.73% / −9.51% | 0123、0107 / 0113 |
| 0127 | dev | Morton の窓 → ずらした Morton の窓（Morton コード + 1） | Swin のずらした窓、PTv3 の並べ方の交互にあたる。窓の境目をまたぐ近傍を 2 層目で拾えるか（HB-55） | Morton × 2（0121）、W1 |
| 0128 | dev | Morton × 2 ＋ 文脈モジュールだけ学習率 3 倍 | C1g では学習率 3 倍が約 1.1 ポイント効いた（EXP-0059、HB-30）。窓 GFA でも学習が足りていないか | 0121 |
| 0129 | 強い土台 | C1g × 2 ＋ 球面の RoPE | C1g 側の最も強い形（RoPE で約 1.3 ポイント、EXP-0077）を、窓 GFA と同じ土台で比べる（公平な比較） | 0107 / 0113、0123 / 0126、0125 |

強い土台 = 市松模様 ＋ 5³（EXP-0107 の設定。`kernel_size: 5`、`octant_grouping: parity`、市松模様用の BoE の中心）。dev = ELiC（3³、nibble）。どれも 40k、seed 0（0126 は seed 1）、ゼロから。

## 実装
- `cross_pos`（0124）: [gfa_window.py](../../src/pcc/models/context/gfa_window.py)。値に v ⊗ p（各近傍の値 × 窓内の座標、ヘッドあたり 3d 次元）を足し、注意の後で Σ a_j v_j ⊗ (p_j − p_i) を作って slog → 線形で C 次元に戻して足す。平行移動に依らない。組ごとの計算はなく、融合カーネルのヘッドの次元が 16 → 40 になる。
- `morton_shift`（0127）: 座標に 1 を足した Morton コードの順（前からある並べ方。C1g の候補にも使っている）。
- テスト: `tests/test_gfa_window.py` 43 件（点ごとの参照実装との一致に `cross_pos` と `morton_shift` を追加、融合カーネルと明示的な softmax の一致、学習前は ELiC と同じ、AMP の学習）。

## smoke（40 step、wandb なし）
| ID | 40 step の検証（posQ4） | メモリ |
|---|---|---|
| 0124 | 21.47 | 2.8 GB |
| 0125 | 23.21 | 2.6 GB |
| 0127 | 21.73 | 2.3 GB |
| 0128 | 19.96（文脈のパラメータ 187k が学習率 3 倍） | 2.2 GB |
| 0129 | 22.52 | 3.5 GB |

## 実行コマンド
```bash
C=configs/experiments
# 0124: q1c の先頭（12/4 14:49、[EXP-0119〜0123](EXP-0119-0123_dev_window_gfa_followups.md) の実行コマンドを参照）
scripts/tmux/launch.sh pcc-q1d outputs/logs/exp/queue1d_20261206_131729.log scripts/exp/run_queue.sh \
  $C/EXP-0125_dev_W_morton_x2_parity_k5.yaml $C/EXP-0127_dev_W_morton_mshift.yaml
scripts/tmux/launch.sh pcc-q1e outputs/logs/exp/queue1e_20261206_131729.log scripts/exp/run_queue.sh \
  $C/EXP-0126_dev_W1_parity_k5_seed1.yaml $C/EXP-0128_dev_W_morton_x2_ctx_lr3.yaml
scripts/tmux/launch.sh pcc-q1f outputs/logs/exp/queue1f_20261206_132021.log scripts/exp/after_session.sh pcc-q1c \
  $C/EXP-0129_dev_C1g_rope_x2_parity_k5.yaml
```

## 結果（dev、40k。ELiC の A（EXP-0002）比）
| ID | 形 | posQ4 | posQ16 | posQ64 | ELiC 比 | wandb |
|---|---|---|---|---|---|---|
| 0116 | W1（比べる相手） | 10.822（−10.14%） | 6.731（−5.80%） | 2.872（−1.90%） | −6.01% | [it2cvdde](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/it2cvdde) |
| 0124 | W1 ＋ 特徴と相対位置の積 | 10.879（−9.67%） | 6.728（−5.83%） | 2.866（−2.08%） | −5.91% | [l8a2v4s8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/l8a2v4s8) |

レベル別（posQ4）: 0124 は b11 −3.9%、b12 −7.2%、b13 −9.5%、b14 −13.5%、b15 −16.8%（W1 は −3.7 / −6.9 / −9.8 / −14.3 / −18.3%）。

0125〜0129 は（未）。

## 考察
- **0124（特徴と相対位置の積）: −5.91%。W1 より良くならず、最も細かいレベルはかえって悪い**（b15 −16.8% 対 −18.3%）。粗いレベルはわずかに良い。
  - 「値が近傍ごとの方向を知らない」は、最も細かいレベルの負けの主な理由ではなかった（この形で）。
  - その後、強い土台（5³）の上では、最も細かいレベルの負けそのものが消えた（EXP-0123）。近い幾何は畳み込みが受け持てる、と読む。窓 GFA の中で近い幾何を作り込む方向（0119、0124）より、窓の作り方（並べ方、層の組み合わせ）と土台との組み合わせを先に詰める。
- 0125〜0129 は結果が出たら書く。
