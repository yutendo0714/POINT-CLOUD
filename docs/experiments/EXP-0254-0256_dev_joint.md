# EXP-0254〜0256: 伝言と発光点を合わせた dev（タイルなし・タイル・フレーム間）

- 日付: 2026-12-19 〜
- マイルストーン / ブランチ: m5/graph-principle
- wandb: run 名は実験 ID
- 出力: `outputs/runs/EXP-0254/`〜`EXP-0256/`
- 状態: キュー（`scripts/exp/jobs_2026-12-17.txt`、0253 の直後、2026-12-19 17:35）
- 関連:
  - [EXP-0249](EXP-0249_dev_messages.md)（HB-181、伝言。dev で採った: BD −0.63%）
  - [EXP-0253](EXP-0253_dev_h_off.md)（HB-192、発光点。判断は学習中）
  - [EXP-0231-0238](EXP-0231-0238_dev_controls_rowkey.md)（0236 / 0237 / 0238）
  - [07_hypothesis_bank](../research/07_hypothesis_bank.md) の HB-181 / HB-192

## 目的
- 2 つの採った変更（伝言、発光点）を、最後の構成に 1 回で入れる前に、dev で一緒に学習して得が重なることを確かめる。
- 0249 の基準に書いた「タイルの dev（0236 / 0237）での伝言の確かめ」を、発光点と合わせた形で行う。
- 3 つは、次の最後の構成の dev の対になる:

  | dev | 最後の構成 | 違い |
  |---|---|---|
  | 0254 | F1‴（0257） | データの分け方だけ |
  | 0255 | F2‴（0258） | データの分け方だけ |
  | 0256 | F4‴（0260） | データの分け方だけ |
  | 0256 からタイルを除いたもの | F3⁗（0259） | — |

## 設定
| ID | 構成 | 対 |
|---|---|---|
| EXP-0254 | 0249（0238 ＋ 伝言）＋ `h_off: 0.026`（タイルなし、フレーム内） | 0238 / 0249 / 0253（2 × 2） |
| EXP-0255 | 0236（扇形 8 ＋ 帯 8 ＋ 幾何の外れ ＋ 復号した方位角の窓）＋ 伝言 ＋ 発光点 | 0236 |
| EXP-0256 | 0237（0236 の形 ＋ 前のスキャン 12 枠 ＋ prev_dedup）＋ 伝言 ＋ 発光点 | 0237 |

- 学習: 40,000 歩、対と同じ初期値・データの順・予算。dev: 00〜07・09・10 で学習、08 の 10 おき（408 フレーム）で一度評価。
- テスト（すべて passed）:
  - CPU の 3 歩（0254 / 0255 / 0256）: 学習・評価の道筋。
  - codec の往復（可逆）: 伝言 ＋ 発光点（タイル、`test_codec_roundtrip_messages_with_offsets`）、タイル ＋ フレーム間 ＋ 伝言 ＋ 発光点（`test_codec_roundtrip_inter_tiles_messages_with_offsets`）。

### 判断の基準（結果を見る前に決めた、2026-12-19 17 時 45 分）
率は、モデルの見積もり（距離 ＋ 横の補正）に、実際の符号化器の段とヘッダ（発光点ありは発射の方位角の単位）を足した合計（`compare_with_steps.py`）。08 の 408 フレーム、5 率で、フレームごとに比べる。0253 が基準に届いた場合:
- **合わせて採る（伝言 ＋ 発光点で最後の構成）**: 次の (a) と (b) の両方。
  - (a) 0254 対 0253（発光点の上の伝言）: BD −0.3% 以下で、どの率でもフレームの 9 割以上で下がる。
  - (b) 0254 対 0249（伝言の上の発光点）: 0253 の基準（BD −0.5% 以下、どの率でもフレームの 9 割以上）。
- (a) だけ届かない場合: 最後の構成は発光点だけ。伝言は、発光点の上では得が残らないと記録する。
- (b) だけ届かない場合: 最後の構成は伝言だけ（考えにくい。届かなければ原因を調べる）。
- **タイル（0255 / 0256）**:
  - 対 0236 / 0237 の BD が、タイルなしの合わせた得（0254 対 0238 の BD）の 7 割以上の大きさで、どの率でもフレームの 9 割以上で下がれば、F2‴ / F4‴（と F3⁗）をその形で学習する。
  - 届かなければ、タイルの最後の構成の前に原因を調べる。
- 0253 が届かない場合: 0254 は止め、0255 / 0256 は発光点を外した形（伝言だけ）にして、対 0236 / 0237 の BD −0.3% 以下・9 割で、タイルの最後の構成に伝言を入れる。

## 実行コマンド
```bash
bash scripts/exp/queue_file.sh scripts/exp/jobs_2026-12-17.txt      # セッション pcc-queue9
python scripts/analysis/compare_with_steps.py --ref EXP-0253 --ref-h-off 0.026 --run EXP-0254 --run-h-off 0.026 \
  --out outputs/runs/EXP-0254/compare_0253_steps.json                                     # (a)
python scripts/analysis/compare_with_steps.py --ref EXP-0249 --run EXP-0254 --run-h-off 0.026 \
  --out outputs/runs/EXP-0254/compare_0249_steps.json                                     # (b)
python scripts/analysis/compare_with_steps.py --ref EXP-0238 --run EXP-0254 --run-h-off 0.026 \
  --out outputs/runs/EXP-0254/compare_0238_steps.json                                     # 2 x 2
python scripts/analysis/compare_with_steps.py --ref EXP-0236 --run EXP-0255 --run-h-off 0.026 \
  --out outputs/runs/EXP-0255/compare_0236_steps.json
python scripts/analysis/compare_with_steps.py --ref EXP-0237 --run EXP-0256 --run-h-off 0.026 \
  --out outputs/runs/EXP-0256/compare_0237_steps.json
```

## 結果
（学習の後に追記する）

## 考察
