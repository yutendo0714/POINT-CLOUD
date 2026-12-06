# EXP-0136〜0141: 取得のグラフの上の符号化（格子の距離の符号化）と、八分木へのレーザーの円錐（重なりの確認）

- 日付: 2026-12-07 〜
- マイルストーン / ブランチ: フェーズ 2、m5/graph-principle
- wandb: group `M5-lattice`（0138、0139）、`M5-graph-principle`（0140、0141）。run 名は実験 ID
- コミット: `1c34b41`
- 出力: `outputs/runs/EXP-0138/` 〜
- 方針: [ADR-0012](../decisions/ADR-0012_all_resources_to_new_graph_ideas.md)、仮説バンクの HB-87（取得のグラフの上の符号化）と HB-81（円錐で細かいレベルの子を絞る）、[ANA-0009](../analysis/ANA-0009_acquisition_graph_estimate.md)、[ANA-0010](../analysis/ANA-0010_kitti_sensor_model_and_ray_cost.md)
- 状態: 0136 / 0137 は中止（入力に漏れ）。0138〜0141 は実行中

## 目的・仮説
1. **格子の距離の符号化（0138 / 0139、HB-87）**: 各点を、そのレーザーの円錐の上の、予測した方位角の光線に沿った位置（ボクセルの横切りの平均の間隔で丸めた番号）として符号化する。
   - 学習で予測すると、学習なしの LOCO-I（ANA-0009、posQ 4 / 16 / 64 で 7.10 / 5.14 / 3.44 bit）より何 bit 下がるかを測る。
   - 光線の分（段の種類、補正、補助情報: ANA-0010 で 2.25 / 1.43 / 1.13 bit）と足して、0123 と比べる。
   - 0139 は、グラフの「隣のレーザー」の辺を外した対照（同じレーザーの前の発射だけ: 予測木の鎖）。
2. **円錐の事前分布（0140 / 0141、HB-81）**: 最良の八分木 0123 の細かいレベル（b ≥ 11）に、レーザーの円錐の特徴を足すとビットが減るか。ADR-0012 の進め方の 3 段目（学習済みの強いモデルとの重なりの確認）。
   - 判断の目安: 0141（同じ微調整、円錐なし）より posQ 4 で 2% 以上少なければ、ゼロからの学習（グラフなしの対照つき）に進む。

## 設定
| ID | 内容 | 入力 / 文脈 | 学習 |
|---|---|---|---|
| 0136 | 格子の距離（ラスター順）、取得のグラフ | **中止**: 対象の点の正確な仰角と方位角（原点から）を特徴に使っていた。光線は原点を通らない（円錐の頂点が 20〜30 cm ずれ、動きの補正で最大 0.4 m 動く）ので、これは距離を漏らす。点もファイルの方位角で並べ直していた（発射の順ではない） | step 2,200 で停止、結果なし |
| 0137 | 0136 の鎖だけの対照 | 同上 | 同上 |
| 0138 | 格子の距離（ラスター順: レーザーごと、発射の順）、取得のグラフ | 復号できる入力だけ: 同じレーザーの前の 4 発射 ＋ 上のレーザーの方位角の近い 6 発射 ＋ その上の 4 発射。各近傍の復号済みの位置を、対象の予測した光線に射影した距離、方位角と仰角のずれ。基準の予測は射影した距離の LOCO-I の中央値。出力は log 距離の 5 成分のロジスティック混合 | ゼロから 20k step、4 フレーム / step、AdamW 1e-3（cosine）、posQ を {4, 16, 64} から毎 step 選ぶ。seed 0。dev の学習フレーム（00〜07、09、10。01 のレーザーが分かれない 351 フレームを除く 18,779） |
| 0139 | 0138 の対照: 同じレーザーの前の 4 発射だけ（隣のレーザーの辺なし） | 同上 | 同上 |
| 0140 | 0123 ＋ `cone_prior`（s0 と s1 の窓 GFA の後、b ≥ 11） | 各ノードの 8 つの子の中心に対する、近い 2 本の円錐の高さ（子の単位）と傾き → MLP → ノードの特徴に足す（最後の層をゼロで初期化: 学習前は 0123 と全く同じビット、確認済み）。補助情報は各フレームの動きと円錐（`outputs/cache/kitti_sensor/`）。学習の回転の拡張は、角度をモデルに渡して戻す | 0123 の重みから 6k step、lr 1e-4（4.5k で ×0.1）、拡張あり、posQ 4 |
| 0141 | 0140 の対照: 同じ微調整、円錐なし | — | 同上（同じ seed、データの順） |

- 検証: dev の検証（08 の 10 フレームおき、最初の 200）を posQ 4 / 16 / 64 で。格子（0138 / 0139）は ANA-0009 / 0010 の 10 フレームでも。
- 格子のビットは「距離の部分」だけ（入力の点 1 つあたり）。光線の分は ANA-0010 の表を足す。

## 実行コマンド
```bash
source env/activate.sh
python scripts/lattice/fit_sensor_cache.py --workers 8          # センサのモデル（全フレーム、約 10 分）
TS=$(date +%Y%m%d_%H%M%S)
scripts/tmux/launch.sh pcc-exp-0138 outputs/logs/exp/EXP-0138_$TS.log bash -c \
  "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/EXP-0138_lattice_raster_graph.yaml"
scripts/tmux/launch.sh pcc-exp-0139 outputs/logs/exp/EXP-0139_$TS.log bash -c \
  "source env/activate.sh && python scripts/lattice/train_lattice.py configs/lattice/EXP-0139_lattice_raster_chain.yaml"
scripts/tmux/launch.sh pcc-exp-0140 outputs/logs/exp/EXP-0140_$TS.log bash -c \
  "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0140_ft0123_cone_prior.yaml"
scripts/tmux/launch.sh pcc-exp-0141 outputs/logs/exp/EXP-0141_$TS.log bash -c \
  "source env/activate.sh && python scripts/train.py configs/experiments/EXP-0141_ft0123_control.yaml"
```

## 結果
（実行中）

## 考察
（結果が出たら書く）
