# EXP-0054: SparsePCGC と ELiC を同じフレーム・同じ指標で比べる（公式の重み）

- 日付: 2026-11-20 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: `EXP-0054-KITTI_q1mm` / `EXP-0054-Ford`（ELiC の upstream 評価）、`EXP-0054-KITTI_ref-spcgc` / `EXP-0054-Ford_ref-spcgc` / `EXP-0054-Ford_ref-input`（同じフレームでの採点）。group: EXP-0054
- 出力: `outputs/runs/EXP-0054/`（入力のリンク、符号化ファイル、CSV）、`outputs/runs/EXP-0054-smoke/`
- ログ: `outputs/logs/eval/EXP-0054_<ts>.log`
- 状態: 実行中（GPU の空き待ち → 実行）

## 目的・仮説
軸 2（ベースの手法）の 2 つ目、SparsePCGC（TPAMI 2022）を土台として使えるようにする。

1. **再現**: 公式の重みとテストスクリプトが、この環境で動き、妥当な値を出すか。
2. **位置づけ**: ELiC（公式の重み）と、同じフレーム・同じ指標で比べる。
   - 同じ量子化幅での bpp（どちらも、その posQ では可逆）
   - D1 / D2 の BD-rate
3. **復号後のオフセット補正の効き**: 符号量は変えずに、D1 / D2 がどれだけ上がるか。
   - これは HB-33 の土台になる。オフセット補正のネットワークにグラフ文脈を入れる、非可逆の方向 A。
   - SparsePCGC のオフセット補正は復号後だけで働く。だから、ELiC や RENO の復号結果にも後から足せる。

判断の基準は置かない（位置づけの計測）。数値は、今後ベースを選ぶときと、HB-26 / HB-33 を設計するときに使う。

## 設定
| 項目 | 値 |
|---|---|
| SparsePCGC | 公式の重み: sparse_low / sparse_high（各 5.67M パラメータ）、sparse_offset（8.28M）。いずれも KITTI で学習したもの。`test/test_ours_sparse.py` を無改変で実行する（`.venv-me`） |
| ELiC | 公式の重み: SemanticKITTI 用、Ford 用（Ford_01 で学習）。D=32、K=5。compress / decompress / eval を無改変で実行する（主の `.venv`） |
| KITTI | SparsePCGC のテストフレーム。seq 11〜21 の 50 フレームおき、計 110 フレーム。1 mm に量子化済み（`/dpl/sparsepcgc/testdata/KITTI_q1mm`） |
| Ford | Ford_02 と Ford_03、計 60 フレーム（1 mm）。Ford_01 は ELiC の Ford モデルの学習データなので除く |
| 量子化 | 1 mm の座標を posQ ∈ {4, 8, 16, 32, 64, 128, 256, 512} で割って丸める（両者とも同じ形）。KITTI では 4〜64 が 16〜12 bit |
| bpp | 符号のビット数 ÷ 入力の点数（両 upstream と同じ分母） |
| 歪み | pc_error_d（両 repo 同梱のものは同一バイナリ）。`--hausdorff=1`、peak 30000（1 mm 単位） |
| D2 の法線 | 既定は、SparsePCGC が書き出す参照（1 mm の入力に Open3D で kNN=16 の法線）を全コーデック共通で使う。Ford はさらに、入力が持つ MPEG の法線でも採点する |

### 公平性のための注意
- **フレーム名の衝突**: 両 upstream とも、出力をフレーム番号（`000000` など）で名付ける。KITTI では別の系列のフレームが上書きし合う。そこで、入力を `<seq>_<frame>.ply` という一意な名前のリンクにして渡す。
- **格子の位相**: SparsePCGC は点群ごとの最小値を原点に、ELiC は −131072 mm を原点に、posQ の格子を切る。丸めの位置が少し違うので、同じ posQ でも歪みは完全には一致しない。そのため、bpp の比だけでなく、実際の D1 / D2 で BD-rate を出す。
- **SparsePCGC のオフセットなし**: オフセット補正は復号後だけで働くので、ビット列はオフセットありの実行と同じになる。復元点群は upstream の量子化・逆量子化そのもので、upstream 自身の関数（`data_utils.quantize`、`inout`）で組み立て直す。
  - 組み立て直しが upstream のオフセットなしの実行と一致することは、smoke の段で確かめる（全 posQ で点集合が同一か）。
  - こうすると、GPU を占有する時間が約 2 時間減る。
- **GPU**: 3 本の学習で 16 GB がほぼ埋まっている（空き約 0.6 GB では SparsePCGC の cuBLAS の初期化が失敗した）。
  - `outputs/queue/hold` を置き、次に始まる学習（EXP-0014 の後の EXP-0023）を待たせて、空いた枠で評価する。
  - 動いている学習は止めない。待たせた学習の中身も変わらない（`scripts/train.py` は開始前に待つだけ）。
  - 評価の GPU 部分が終わると、hold は外れる。

## 実行コマンド
```bash
scripts/tmux/launch.sh pcc-exp0054 outputs/logs/eval/EXP-0054_<ts>.log scripts/exp/exp0054_sparsepcgc_vs_elic.sh
```
中身（[scripts/exp/exp0054_sparsepcgc_vs_elic.sh](../../scripts/exp/exp0054_sparsepcgc_vs_elic.sh)）:
0. smoke: 1 フレームを 1/10 に間引いて、オフセットあり / なしの upstream を実行する。組み立て直したオフセットなしと、upstream のオフセットなしが同一か確かめる。
1. SparsePCGC: KITTI のオフセットあり、Ford のオフセットあり、KITTI の可逆（1 mm）。[scripts/eval/sparsepcgc_upstream.sh](../../scripts/eval/sparsepcgc_upstream.sh) を使う。
2. ELiC: KITTI_q1mm と Ford で、posQ 4〜512。[scripts/eval/elic_upstream_rd.py](../../scripts/eval/elic_upstream_rd.py) を使う（`KITTI_q1mm` の設定を追加した）。
3. hold を外したあと、同じフレームで採点する（CPU）。[scripts/eval/rd_same_frames.py](../../scripts/eval/rd_same_frames.py) を使う。

## 結果
（実行中）

## 考察
（結果のあとで）

## 次のアクション
- 再現の妥当性を、SparsePCGC の論文の値と照らし合わせる。
- HB-33: オフセット補正のネットワークにグラフ文脈を入れる。比べる相手は、公式の重みのオフセット補正。ELiC や RENO の復号結果への後付けも試す。
- HB-26: SparsePCGC の占有予測（SOPA）に GFA を入れる。
