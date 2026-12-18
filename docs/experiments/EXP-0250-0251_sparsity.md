# EXP-0250 / 0251: 疎さの切り分け（HB-163、dev、解析のため）

- 日付: 2026-12-19 〜
- マイルストーン / ブランチ: m5/graph-principle
- wandb: run 名は実験 ID（EXP-0250、EXP-0251）
- 出力: `outputs/runs/EXP-0250/`、`EXP-0251/`、`outputs/runs/ANA-HB163/`（G-PCC、段の費用、表）
- 状態: キュー（`scripts/exp/jobs_2026-12-17.txt`: 0244 の後、復号の時間の計測の前）。G-PCC と段の費用は CPU で実行中（2026-12-19 8:43〜）
- 関連: [ANA-0022](../analysis/ANA-0022_review_strategy_2026-12-14.md) の 2.3 節（レビュー: 「疎だから強いとは断定できない。同じセンサでリングを間引く対照を」）、HB-163、[EXP-0231-0238](EXP-0231-0238_dev_controls_rowkey.md)（0238）

## 目的・仮説
- nuScenes（HDL-32E、32 本、1.33° おき）では、格子の差が KITTI より大きい（システムは学び直した AnyPcc 比 −38.5%、KITTI の公式 AnyPcc 比は −22〜−25%）。ただしセンサ・場面・学習のデータが違うので、疎さが理由とは言えない。
- 同じスキャン（08）のレーザーを間引いて、同じ方式・同じ比較の相手で差がどう変わるかを見る: 全 64 本（0.40° おき）、2 本に 1 本（32 本、0.73°）、4 本に 1 本（16 本、1.42°、nuScenes に近い縦の間隔）。
- 相手は G-PCC（八分木 IDCM 1、最終の表の基準。学習がないので間引いても公平）。同じ点の集合で、[gpcc_predgeom.py](../../scripts/eval/gpcc_predgeom.py) `--laser-keep`。
- 読み方: 格子 / G-PCC の比が 64 → 32 → 16 本で小さく（格子が有利に）なれば「疎なほどグラフの得が大きい」。変わらなければ、nuScenes の大きな差はセンサ・場面の違いから。選択ではなく、論文の分析のための測定。

## 設定
| 項目 | 値 |
|---|---|
| 構成 | 0238（タイルなし、復号した方位角の窓、幾何の外れ）＋ `laser_keep: 2`（0250）/ `4`（0251）。上の行の窓は残したレーザーの隣（物理的には 2 / 4 本おき） |
| データ | dev: 00〜07・09・10 で学習、08 の 10 スキャンおき（408 フレーム）で一度評価。どちらも同じ間引き（`LatticeFrames(laser_keep)`、レーザーは仰角の順で番号を詰める。テスト `tests/test_lattice_laser_keep.py`） |
| 学習 | 40,000 歩、0238 と同じ初期値・データの順・予算 |
| 格子の率 | モデルの見積もり（距離 ＋ 横の補正）＋ 段の種類とヘッダ（実際の符号化器の計算、`spindle_protocol.step_bits`、間引いた点で） |

## 実行コマンド
```bash
bash scripts/exp/queue_file.sh scripts/exp/jobs_2026-12-17.txt      # セッション pcc-queue9（0250 / 0251）
python scripts/eval/gpcc_predgeom.py --exp-id ANA-HB163 --seqs 08 --stride 10 --posq 4 8 16 32 64 --modes oct1 --laser-keep 2 --workers 3 --tag oct1_08_keep2
python scripts/analysis/sparsity_table.py --steps-only
python scripts/analysis/sparsity_table.py --out outputs/runs/ANA-HB163/table.json
```

## 結果
（学習の後に追記する）

## 考察
