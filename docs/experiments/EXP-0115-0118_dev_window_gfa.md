# EXP-0115〜0118: 窓 GFA（GLIC の計算の形を点群に移す）の段階 1（HB-69、ADR-0009）

- 日付: 2026-12-02 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: group `M4-dev-ablation`、run 名は実験 ID
- コミット: 実装 `8da6c52`、段階 0 の記録 `30aa8c9`
- 出力: `outputs/runs/EXP-0115/` 〜 `EXP-0118/`
- 設計と段階 0: [ADR-0009](../decisions/ADR-0009_window_gfa_design.md)、[ANA-0005](../analysis/ANA-0005_window_gfa_stage0.md)
- 状態: 予約（筋「集約の改良」の qA3 の先頭。0072 の後、2026-12-02 15:00 ごろから。順番は 0116 → 0117 → 0118 → 0115）

## 目的・仮説
GLIC の「どこを何点参照するか」を、計算効率を保ったまま点群圧縮に使えるかを確かめる。窓 GFA は、GLIC の計算の形をそのまま点群に移したもの。
- 点を Morton 順・走査順に並べた列を 64 点の窓に区切り、窓の点は 128 個の候補を共有する。注意は窓ごとの融合カーネル 1 回。
- 「どこ」は注意のロジットで上位 k 個を残すマスク、「何点」は窓の中の予算の配り方。どちらも、計算量をほとんど変えない（段階 0 で確認）。
- 位置は、q と k を方位角・仰角で回転させる RoPE と、値に足した座標の平均で入れる（組ごとのバイアスは遅かった。ANA-0005）。

段階 0 で、速さ（2 層で推論 ELiC の 1.34 倍、学習 2.53 倍。C1g × 2 は 1.99 倍、3.57 倍）と、候補の質（C1g と同等以上）は確かめた。**ここで確かめるのは性能（ビット）。**

判断の基準（dev、40k、1 seed。seed の幅は約 0.5 ポイント）:
- W1（2 層）が C1g × 2（EXP-0048、−6.01%）と同程度（差が seed の幅以内）なら、「GLIC の形で、同じ性能をより安く出せる」。次に、最良の組み合わせ（市松模様、5³）に入れる。
- W2 が W1 を上回れば、「どこ」が窓の形でも効く。W3 が W2 を上回れば、「何点」が効く（GLIC の売りの 2 つ目。今までの狭い条件では差が出ていない）。
- W0 と C1g（EXP-0013 / 0037、平均 −4.05%）の差で、位置の入れ方（RoPE と座標の平均 対 辺ごとの MLP）の損得を見る。
- W1 が C1g × 2 を大きく下回るなら、位置の入れ方を疑う（`cpb` の融合カーネル、RoPE の周波数、距離の項）。その条件での結果として記録し、閉じない。

## 設定
| 項目 | 値 |
|---|---|
| 土台 | ELiC（チャンネル 32、3³、BoE 5）、dev の手順（ADR-0003、ADR-0005）: 00〜07, 09, 10 で学習、08 の 200 フレームで検証、40k、seed 0、AMP |
| 窓 GFA | `name: gfa_window`、`geometry: rope`、窓 64、候補 128（前後 32）、ヘッド 4、bit depth ≥ 11、s0 と s1 |
| EXP-0115（W0） | Morton の窓、1 サイト 1 層、全候補 |
| EXP-0116（W1） | Morton の窓 → 走査の窓、1 サイト 2 層、全候補 |
| EXP-0117（W2） | W1 ＋ どこ（`k_mean: 32`: 128 個の候補から上位 32 個） |
| EXP-0118（W3） | W2 ＋ 何点（`degree: feature1d`: 窓の予算 64 × 32 を、列に沿った特徴の差の二乗平均で配る。`diff_scale` 1.5） |
| 比較対象 | A（EXP-0002）、C1g（EXP-0013 / 0037）、C1g × 2（EXP-0048） |

## 実行コマンド
```bash
# qA2 の残り（0073 以降）に延期の印を置き、qA2 の終わりを待つ qA3 で走らせる（延期した run はその後に元の順で）
for id in EXP-0073 EXP-0074 EXP-0077 EXP-0059 EXP-0066 EXP-0079 EXP-0047 EXP-0034; do touch outputs/queue/skip/$id; done
C=configs/experiments
scripts/tmux/launch.sh pcc-qA3 outputs/logs/exp/queueA3_20261202_122314.log scripts/exp/after_session.sh pcc-qA2 \
  --clear-skip EXP-0073,EXP-0074,EXP-0077,EXP-0059,EXP-0066,EXP-0079,EXP-0047,EXP-0034 \
  $C/EXP-0116_dev_W1_window_morton_scan.yaml $C/EXP-0117_dev_W2_window_where.yaml \
  $C/EXP-0118_dev_W3_window_how_many.yaml $C/EXP-0115_dev_W0_window_morton.yaml \
  $C/EXP-0073_dev_C1g_dist_sph.yaml $C/EXP-0074_dev_C1g_entropy_degree.yaml $C/EXP-0077_dev_C1g_rope.yaml \
  $C/EXP-0059_dev_C1g_ctx_lr3.yaml $C/EXP-0066_dev_glic_faithful_posmsg.yaml $C/EXP-0079_dev_C1g_multirate.yaml \
  $C/EXP-0047_dev_C1g_all_levels.yaml $C/EXP-0034_dev_C1g_sparsity_degree.yaml
```

## smoke（2026-12-02）
- EXP-0118（いちばん複雑な形）を 40 step（`--set train.max_steps=40 data.val_max_frames=2`、wandb なし）: 損失は 35.7 → 20.7 bpp と下がり、メモリ 2.4 GB、検証も動いた。
- 速さは 0.62〜0.64 it/s（学習 3 本と同時で、計 4 本）。今の C1g は 0.93 it/s、C1g × 2 系は 0.56 it/s（同じく 3 本と同時）。**1 本あたり 14〜16 時間ほど**の見込み（C1g × 2 は約 20 時間）。

## 結果
（未）

## 考察
（未）

## 次のアクション
- 結果が出たら、静かな GPU（キューの合間）で、推論と学習の時間を測り直す（ANA-0005 は学習と共用の GPU での比）。
