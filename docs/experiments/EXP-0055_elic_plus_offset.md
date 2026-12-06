# EXP-0055: ELiC の復号結果に、SparsePCGC のオフセット補正を後付けする（学習なし）

- 日付: 2026-11-20 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: `EXP-0055-KITTI_ref-spcgc` / `EXP-0055-Ford_ref-spcgc` / `EXP-0055-Ford_ref-input`（group: EXP-0055）
- 出力: `outputs/runs/EXP-0055/`
- ログ: `outputs/logs/eval/EXP-0055_<ts>.log`
- 状態: 完了（2026-11-21。採点は EXP-0054 の流れの中で実行）

## 目的・仮説（HB-34）
SparsePCGC のオフセット補正のネットワークは、復号後の占有パターン（量子化格子上、特徴はすべて 1）だけを見て、各点のボクセル内の位置を予測する。

- 疎な畳み込みだけでできているので、平行移動に対して同変。
- だから、別のコーデック（ELiC）の格子（原点 −131072 mm）にも、そのまま使えるはず。
- 符号量は ELiC のまま（ビット列は触らない）。歪みだけが改善するなら、非可逆の性能がそのまま上がる。

見たいこと:
1. ELiC + オフセット補正は、ELiC に対して D1 / D2 の BD-rate をどれだけ下げるか。
2. SparsePCGC + オフセット補正（EXP-0054）と比べて、どちらが良いか。可逆の部分（ELiC と SparsePCGC）の差と、補正の差を分けて見られる。
3. 補正の効きは、学習していないコーデックの格子でも保たれるか（格子の位相の違いに強いか）。

これは HB-33（オフセット補正のネットワークにグラフ文脈を入れる）の比較の基準にもなる。

## 設定
- 符号化: EXP-0054 の ELiC（公式の重み）の実行をそのまま使う。KITTI 110 フレーム、Ford_02 / 03 の 60 フレーム、posQ 4〜512。
- 補正: SparsePCGC の `OffsetModel(kernel_size=5)`、公式の重み（`sparse_offset`、KITTI で学習、8.28M パラメータ）。
  - 入力: 復号点を q = (x + 131072) / posQ の整数格子に戻し、特徴を 1 にした疎テンソル。SparsePCGC の復号器の出力と同じ形。
  - 出力: (q + オフセット) × posQ − 131072
- 採点: EXP-0054 と同じ。[scripts/eval/rd_same_frames.py](../../scripts/eval/rd_same_frames.py) で、同じフレーム・同じ参照・同じ pc_error を使う。コーデックは SparsePCGC、SparsePCGC+offset、ELiC、ELiC+offset。

## 実行コマンド
```bash
scripts/tmux/launch.sh pcc-exp0055 outputs/logs/eval/EXP-0055_<ts>.log scripts/exp/exp0055_elic_plus_offset.sh
```
- 補正の本体: [scripts/eval/offset_refine.py](../../scripts/eval/offset_refine.py)（`.venv-me`）
- GPU: `outputs/queue/holds/EXP-0055` を最初から置く。EXP-0054 が待たせた学習は、この GPU 部分が終わるまで待ち続ける（`scripts/train.py` は `hold` と `holds/*` のどちらでも待つ）。

## 結果
ELiC の復号結果（ビット列はそのまま）に、SparsePCGC の公式の補正を学習なしで後付けした。ELiC 比の BD-rate:

| | 16〜12 bit | 4〜512 |
|---|---|---|
| KITTI（110 フレーム） | D1 −5.56% / D2 −7.90% | D1 −11.13% / D2 −19.60% |
| Ford（60 フレーム） | D1 −1.61% / D2 −2.32% | D1 −7.41% / D2 −13.23% |

- 比較の全体（SparsePCGC との並び）は [EXP-0054](EXP-0054_sparsepcgc_vs_elic_same_frames.md) の「結果」。

## 考察
- **HB-34 は支持された。** 疎な畳み込みは平行移動に同変なので、格子の原点が違う ELiC の復号結果にも、そのまま効いた。
- KITTI の 16〜12 bit の D1 −5.6% は、確率モデル側の C1g（ビット −4〜−5%）より大きい。補正は符号量を変えないので、両方を足し合わせられる。
- Ford で小さいのは、公式の補正が KITTI で学習されたものだからと考えられる。
- 次: 自前で学習した補正（GFA なし / あり、EXP-0060 / 0061）を同じ 110 フレームで評価する（`gpu_jobs_offset_eval.sh`）。
