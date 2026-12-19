# EXP-0250 / 0251: 疎さの切り分け（HB-163、dev、解析のため）

- 日付: 2026-12-19 〜
- マイルストーン / ブランチ: m5/graph-principle
- wandb: run 名は実験 ID（EXP-0250、EXP-0251）
- 出力: `outputs/runs/EXP-0250/`、`EXP-0251/`、`outputs/runs/ANA-HB163/`（G-PCC、段の費用、表）
- 状態: 学習はキュー（`scripts/exp/jobs_2026-12-17.txt`: 0244 の後、復号の時間の計測の前）。G-PCC と段の費用は済み（2026-12-19）。0238 を学習し直さない評価は、埋め込みをそろえた版を実行中（11:33〜）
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
# 早めの見方: 0238 を学習し直さずに（tr: 埋め込みは学習したまま、tre: 元のレーザーの埋め込みにそろえる）
python scripts/lattice/train_lattice.py configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml --eval-only --no-wandb \
  --device cpu --eval-tag keep2tr --set model.laser_keep=2
python scripts/lattice/train_lattice.py configs/lattice/EXP-0238_lattice_dev_rowkey_decoded.yaml --eval-only --no-wandb \
  --device cpu --eval-tag keep2tre --emb-stride 2 --set model.laser_keep=2
python scripts/analysis/sparsity_table.py --transfer --transfer-tag tre --out outputs/runs/ANA-HB163/table_transfer_emb.json
```

## 結果
**CPU の側（2026-12-19 9 時台）**: 08 の 408 フレーム、すべて可逆（G-PCC は復号して照合 408 / 408）。

| レーザー | 点 / フレーム | G-PCC 八分木 IDCM 1（posQ 4 / 8 / 16 / 32 / 64、bpp） | 段の種類 ＋ ヘッダ（bpp） |
|---|---|---|---|
| 64（0.40°） | 122,565 | 13.809 / 10.887 / 8.084 / 5.346 / 3.027 | 0.428 |
| 32（0.73°） | 61,552 | 14.261 / 11.340 / 8.532 / 5.796 / 3.532 | 0.450 |
| 16（1.42°） | 30,923 | 14.590 / 11.680 / 8.859 / 6.081 / 3.831 | 0.477 |

- 疎にすると G-PCC の点あたりのビットは増える（posQ 4 で +3.3% / +5.7%、posQ 64 で +16.7% / +26.6%）。八分木の文脈（近いボクセル）が薄くなるため。段の種類の点あたりの費用は少し増える（+5% / +12%）。
- **64 本の格子（0238、見積もり ＋ 段 ＋ ヘッダ）対 G-PCC**: 6.928 / 5.627 / 4.523 / 3.589 / 2.837 bpp、**−49.8 / −48.3 / −44.0 / −32.9 / −6.3%**（幾何平均 −38.0%）。posQ 4〜32 はすべてのフレームで格子が少ない、posQ 64 は 59%。
- 32 / 16 本の格子（0250 / 0251）はキューの終わり。そろったら `sparsity_table.py` で同じ表にする。

**早めの保守的な見方: 64 本のモデル 0238 を学習し直さずに、間引いた点で評価（2026-12-19 9:48〜11:31、CPU）**。`sparsity_table.py --transfer`。

| レーザー | 格子（見積もり ＋ 段 ＋ ヘッダ、posQ 4 / 8 / 16 / 32 / 64、bpp） | 対 G-PCC | 幾何平均 |
|---|---|---|---|
| 64（0238） | 6.928 / 5.627 / 4.523 / 3.589 / 2.837 | −49.8 / −48.3 / −44.0 / −32.9 / −6.3% | −38.0% |
| 32（0238、学習し直さない） | 9.245 / 6.864 / 5.144 / 4.043 / 3.212 | −35.2 / −39.5 / −39.7 / −30.2 / −9.1% | −31.6% |
| 16（0238、学習し直さない） | 9.536 / 7.672 / 6.011 / 4.654 / 3.633 | −34.6 / −34.3 / −32.1 / −23.5 / −5.2% | −26.7% |

- 学習し直さないと、G-PCC との差は縮む（−38.0 → −31.6 → −26.7%）。例外は posQ 64 で、32 本の差が 64 本より大きい（−9.1%、格子の方が少ないフレームは 72%）。
- posQ 4 の増え方が偏っている。64 → 32 本で格子は +2.32 bpp（+33%）、G-PCC は +0.45（+3%）。32 → 16 本では格子 +0.29、G-PCC +0.33 で同じくらい。最初の間引きで格子だけが大きく悪くなっている。
- **この評価には交絡がある。** モデルはレーザーごとの埋め込み（16 次元、`model.emb`）を持つ。間引いた点はレーザーの番号を詰めるので、32 本の j 番（元の 2j 番）に元の j 番、つまり別の仰角のレーザーの埋め込みが入る。posQ 4 の偏った増え方は、これと上の行の間隔の変化（0.40° → 0.73°）のどちらでも説明できる。
- 埋め込みを元のレーザーにそろえて評価し直している（11:33〜、`train_lattice.py --emb-stride k`、`eval_keep{k}tre.json`、`sparsity_table.py --transfer --transfer-tag tre`）。2 つの差が埋め込みのずれの分になる。
- 本番の答えは、学習し直した 0250 / 0251。学習し直さない評価は、格子のビットのふつうの上限として読む（学習し直せば、同じかそれ以下になるはず）。

（学習の後に追記する）

## 考察
