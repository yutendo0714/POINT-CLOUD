# EXP-0009 / EXP-0010: 公式 ELiC と G-PCC アンカー（SemanticKITTI テストセット、M1）

- 日付: 2026-11-18
- マイルストーン / ブランチ: M1 / m4/gfa3d
- wandb: group `eval-rate`（EXP-0009）、group `gpcc-anchor`（EXP-0010）
- 出力: `outputs/runs/EXP-0009/{per_frame,summary}.csv`、`outputs/runs/EXP-0010/{per_frame,summary}.csv`
- 状態: 完了。論文の G-PCC 比との差の原因は、2026-11-21 に [ANA-0004](../analysis/ANA-0004_gpcc_anchor.md) で特定した（ELiC の bpp は論文と一致。差は G-PCC アンカーの違い）

## 目的
- 公式 ELiC の重み（00–10 で学習）の、テストセット（11–21）での rate を自前の移植で測る（upstream と一致を確認済み）。
- 同じ量子化格子での G-PCC（tmc3、ELiC 同梱の設定）と比べ、論文の BD-rate と照合する。

## 設定
| 項目 | EXP-0009（ELiC） | EXP-0010（G-PCC） |
|---|---|---|
| データ | 11–21 を 10 スキャンおき（2,045 フレーム） | 11–21 を 50 スキャンおき（413 フレーム。EXP-0009 の部分集合） |
| 方式 | 推定 bpp（交差エントロピー） | tmc3 の octree 符号化。`gpcc.cfg`（angular 無効）、positionQuantizationScale = 1/posQ |
| 量子化 | m → mm、+131072、/posQ | 同じ（mm + 131072 の座標に 1/posQ をかけて丸める） |

- どちらも、その posQ の格子上で可逆（重複点はマージ）。したがって D1 は同一で、BD-rate は bpp の比になる。

## 実行コマンド
```bash
python scripts/eval/eval_rate.py --exp-id EXP-0009 --official SemanticKITTI --seqs test --stride 10
python scripts/eval/gpcc_anchor.py --exp-id EXP-0010 --seqs test --stride 50 --workers 2
```

## 結果（共通の 413 フレーム）
| posQ（bit） | ELiC 公式 [bpp] | G-PCC [bpp] | 差 |
|---|---|---|---|
| 4（16） | 10.865 | 14.451 | −24.8% |
| 8（15） | 8.507 | 11.483 | −25.9% |
| 16（14） | 6.332 | 8.477 | −25.3% |
| 32（13） | 4.230 | 5.546 | −23.7% |
| 64（12） | 2.450 | 3.134 | −21.8% |
| **BD-rate（同一歪み）** | | | **−24.3%** |

- ELiC 単体の値（2,045 フレーム）: 10.849 / 8.492 / 6.318 / 4.216 / 2.441 bpp。

## 考察
- **2026-11-21 追記: 論文との差の原因を特定した（[ANA-0004](../analysis/ANA-0004_gpcc_anchor.md)）。** 以下の「原因は未特定」の段落は当時の記録として残す。
  - 比べる行を取り違えていた。−33.3% は ELiC-Large の値で、同じ D=32 の ELiC は論文でも −29.23%。
  - 残りの約 5 ポイントは G-PCC のアンカーの違い。論文の付録の RD 曲線から読むと、論文の ELiC の bpp は私たちの値と 0.05〜0.35% で一致する。論文の G-PCC（MPEG 内部の Enhanced G-PCC TM v30）は、16〜14 bit では私たちの v23 とほぼ同じで、13 / 12 bit だけ +11.5% / +49% 多い。重複点の扱いの違いが関わっている（Ford では重複点を残した v23 とよく合う）。
  - 同梱の tmc3 は v23.0 のビルド（RENO の repo と同一）で、その設定は SparsePCGC の設定より 7〜11% 多くビットを使う。
- 公式 ELiC は、この条件で G-PCC（octree、angular なし）より −24.3%。
- 論文の値（ELiC-Large は KITTI で −33.3%）より数ポイント弱く見える。**原因は未特定。** 候補は次のとおり。
  1. G-PCC のバージョンや設定の違い。同梱の tmc3 はバージョン文字列が空で、v30 か不明。
  2. 論文側の BD-rate の計算方法（D1 曲線と補間範囲）や、比較に使ったフレームの違い。
  3. ELiC（D=32）と ELiC-Large の差。base の数値は手元に未記録。
- **自前の比較（A / B / C …）はすべて同じ条件なので、この不一致の影響を受けない。** 論文化の前に、G-PCC v30 と、CTC に準拠した angular モードのアンカーを用意して決着させる（TODO）。

## 次のアクション
- G-PCC の angular モード（レーザ角を与える）のアンカーを追加する。
- 論文の付録の数値（base ELiC の BD-rate、bpp の表があれば）と照合する。
