# EXP-0055: ELiC の復号結果に、SparsePCGC のオフセット補正を後付けする（学習なし）

- 日付: 2026-11-20 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: `EXP-0055-KITTI_ref-spcgc` / `EXP-0055-Ford_ref-spcgc` / `EXP-0055-Ford_ref-input`（group: EXP-0055）
- 出力: `outputs/runs/EXP-0055/`
- ログ: `outputs/logs/eval/EXP-0055_<ts>.log`
- 状態: 実行中（EXP-0054 の GPU 部分の後に始まる）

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
（実行中）

## 考察
（結果のあとで）
