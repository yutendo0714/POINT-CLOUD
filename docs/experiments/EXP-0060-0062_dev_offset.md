# EXP-0060〜0062: 復号後のオフセット補正にグラフ文脈を入れる（HB-33、開発プロトコル）

- 日付: 2026-11-21 〜
- マイルストーン / ブランチ: m4/gfa3d
- wandb: run 名は実験 ID（group: M4-dev-offset）
- 出力: `outputs/runs/EXP-0060/` 〜 `EXP-0062/`
- 状態: 3 本とも完了し、D1 / D2 まで評価した（EXP-0062 は 2026-11-28）

## 目的・仮説
非可逆の方向 A。GLIC の synthesis 変換にあたるのは、復号した格子点の位置を補正するネットワーク。そこに GFA-3D（C1g 型）を入れると、補正が良くなるか。

- 土台: SparsePCGC のオフセット補正のネットワーク。疎な畳み込み（5³、128 チャンネル、Inception-ResNet × 3）で、8.28M パラメータ。
  - TorchSparse に移植して、公式の重みで ME の出力と一致することを確かめる（`tests/test_offset_port.py`）。
- なぜ効くかもしれないか:
  - LiDAR の点は、レーザーごとに仰角が決まったリング上に並ぶ。
  - 走査の近傍（同じ列・同じリングの点）と球面の相対幾何を見れば、ボクセル内の位置（特に z）を、畳み込みの窓より広い範囲から推定できるかもしれない。
- 私たちのコーデックはどれも、その posQ では可逆。だから、復号した点群はその posQ の格子そのもので、補正は**符号量を変えずに歪みだけを変える**。
  - 比較は、同じ posQ（同じビット）での D1 / D2 の PSNR。
  - 補正はコーデックと独立なので、学習も評価もコーデックを動かさずにできる。

## 設定（`configs/experiments/_dev_offset_base.yaml`）
| 項目 | 値 |
|---|---|
| データ | SemanticKITTI。学習は 00〜07、09、10。検証は 08 の 10 フレームおき、200 フレーム。1 mm、重複点を除く。z 軸まわりのランダム回転。データ順はコーデックの学習と同じ専用の generator |
| 目標 | posQ ∈ {4, 8, 16, 32, 64} ごとに、格子 q = round(x / posQ) と、ボクセル内の点の平均位置（x / posQ − q）。upstream の merge_points と同じ |
| 損失 | posQ ごとの MSE の和（upstream の OffsetTrainer と同じ） |
| 学習 | 40k ステップ、Adam 4e-4、30k と 37k で ×0.1、AMP、バッチ 1 |
| 検証 | posQ 4 / 16 / 64 でのオフセットの MSE。格子のまま（オフセット 0）と比べた改善量 10 log10(MSE_grid / MSE) |
| 最終評価 | [scripts/eval/eval_offset.py](../../scripts/eval/eval_offset.py): 検証フレームでの D1 / D2（pc_error、peak 30000、参照は Open3D kNN=16 の法線）。格子のまま、公式の重み、各変種で比べる |

| ID | 変種 |
|---|---|
| EXP-0060 | O-A: オフセット補正のネットワークだけ（ゼロから） |
| EXP-0061 | O-C1g: 最初の畳み込みの後に GFA-3D（走査候補、距離選別、球面幾何、k̄=12） |
| EXP-0062 | O-C1g×2: 最初の畳み込みの後と、ResNet ブロックの後の 2 か所 |

- upstream の公式の重みは、約 80k ステップ × バッチ 4 で、posQ 16〜256 で学習されている。ここでは全変種で同じ、短めの予算にする。
  - 公式の重みは参考の基準点。判断は、同じ予算の O-A と O-C1g の比較で行う。
- 40k での順位が長い学習で保たれるかは、別に確かめる（ADR-0005）。

## 実行コマンド
```bash
source env/activate.sh
python scripts/train.py configs/experiments/EXP-0060_dev_offset_A.yaml   # task: offset
python scripts/eval/eval_offset.py --exp-id EXP-0060 --frames dev_val --model grid --model official \
    --model O-A=outputs/runs/EXP-0060/model_final.pt
```

## 動作の確認（2026-11-21 02:20、本番の学習の前）
- 公式の重みで移植を確かめた（`tests/test_offset_port.py`）。TF32 を切ると、ME の出力と最大誤差 1.2e-6 で一致した。
- フルのフレームでは、GFA-3D 込みの学習が 6 GB を超えた（1 枠は約 4.7 GB）。方位 90° の扇形をランダムに切り出して学習する（`train.crop_sector_deg: 90`）。
  - 扇形は専用の generator から引くので、全変種で同じ。検証はフルのフレーム。
- EXP-0061 の設定で 30 ステップの smoke と、検証フレーム 2 枚での D1 / D2 評価を GPU で回した。
  - メモリは 1.4〜3.0 GB。損失は下がった。
  - 15 ステップ目あたりで一度だけ損失が跳ねて戻った。本番でも注意して見る。

| 検証フレーム 2 枚（SemanticKITTI 08） | posQ 16 の D1 | posQ 64 の D1 | posQ 16 の D2 | posQ 64 の D2 |
|---|---|---|---|---|
| 格子のまま（補正なし） | 76.22 | 64.20 | 81.00 | 68.88 |
| 公式の重み（SparsePCGC） | +0.84 | +1.83 | +1.39 | +2.53 |
| O-C1g（30 ステップだけ） | +0.26 | +0.60 | +0.69 | +0.94 |

- 公式の補正は、ビットを増やさずに D1 を 0.8〜1.8 dB、D2 を 1.4〜2.5 dB 上げる。ELiC の格子でも効く（EXP-0055 で 110 フレームで確かめる）。

## 結果
### 学習中の検証（200 フレーム、補正の誤差の改善 10 log10(MSE_grid / MSE)）
| | posQ 4 | posQ 16 | posQ 64 | wandb |
|---|---|---|---|---|
| O-A（EXP-0060、GFA なし） | +0.02 dB | +1.13 dB | +1.84 dB | [27cl8o8c](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/27cl8o8c) |
| O-C1g（EXP-0061、GFA を 1 か所） | +1.71 dB | +2.38 dB | +2.31 dB | [svmdghnw](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/svmdghnw) |
| **O-C1g × 2（EXP-0062、GFA を 2 か所）** | **+2.50 dB** | **+2.97 dB** | **+2.66 dB** | [5tj7405j](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/5tj7405j) |

- これは点群の D1 / D2 ではなく、ボクセル内の位置の誤差の改善。

### D1 / D2（2026-11-25、[scripts/exp/gpu_jobs_offset_eval.sh](../../scripts/exp/gpu_jobs_offset_eval.sh)）
SparsePCGC の 110 の KITTI テストフレーム（seq 11〜21）で、ELiC（公式の重み）のビット数のまま、復号した格子に補正をかけた。D1 の改善（dB、補正なしの格子との差）:

| posQ | 4 | 8 | 16 | 32 | 64 | BD-rate（16〜12 bit、D1 / D2） |
|---|---|---|---|---|---|---|
| 補正なし（格子のまま、D1 の値） | 87.78 | 82.14 | 76.22 | 70.23 | 64.21 | 0 |
| 公式の重み（SparsePCGC） | +0.02 | +0.20 | +0.84 | +1.31 | +1.50 | −5.55% / −7.90% |
| O-A（EXP-0060、GFA なし） | +0.03 | +0.36 | +1.13 | +1.63 | +1.75 | −7.03% / −9.73% |
| O-C1g（EXP-0061、GFA を 1 か所） | +1.68 | +2.09 | +2.32 | +2.27 | +2.00 | −12.64% / −18.96% |
| **O-C1g × 2（EXP-0062、GFA を 2 か所）** | — | — | — | — | — | **−15.13% / −21.53%** |

- 検証フレーム（SemanticKITTI 08 の 200 枚）でも、どのレートでも 0.05 dB 以内で同じ値。開発用の学習データの外にも汎化している。
- 集計: `outputs/runs/EXP-0061/eval_offset/{dev_val,kitti110}/`、wandb の `EXP-0061`（eval）。

## 考察
- **D1 / D2 でも、GFA の効きははっきりしている。** 同じ予算の GFA なしに比べて、BD-rate は D1 で 5.6 ポイント、D2 で 9.2 ポイント良い。posQ 4 では、畳み込みだけの補正はほぼ何もできないが（+0.03 dB）、GFA ありは +1.68 dB。
- ELiC のビットを変えずに D1 −12.6%。確率モデル側の改善（ビットの削減、C1g + 市松模様で −7%）と足し合わせられる。
- ただし、ELiC の論文などの比較は、格子の上で可逆な手法どうしの比べ方。補正つきは非可逆なので、比べるときは補正つきと明記し、補正のない手法にも同じ補正をかけた場合と並べる。
- 補正のネットワークは、この GPU で 1 フレーム約 0.5 秒（GFA なしの場合）。実時間級を主張するには、軽くする必要がある。
- **GFA を入れると、補正がはっきり良くなった**（同じ予算で、posQ 4 / 16 / 64 に +1.69 / +1.26 / +0.47 dB）。GLIC の復号側の変換にあたる場所でも、グラフ文脈が効く。
- 効きは細かいレートほど大きい。posQ 4 では、畳み込みだけの補正はほとんど何もできない（+0.02 dB）。周りの 5³ の窓がほぼ空で、ボクセル内の位置の手がかりがないため。走査に沿った近傍は、そこに情報を持っている。
- 公式の重み（約 80k ステップ × バッチ 4、posQ 16〜256）は、KITTI の 110 フレームで posQ 4 に +0.01 dB しか上げていない（EXP-0054）。細かいレートの補正は、まだ伸びしろが大きい。
