# EXP-0287: 学習の目標も「光線が通るボクセルは補正 0」の名前にする（HB-221、split: ray、dev）

- 日付: 2026-12-23 〜
- マイルストーン / ブランチ: m5/graph-principle
- wandb: EXP-0287（学習したら）
- 設定: [configs/lattice/EXP-0287_lattice_dev_fast_intra_splitray.yaml](../../configs/lattice/EXP-0287_lattice_dev_fast_intra_splitray.yaml)（EXP-0255 ＋ `model.split: ray`。展開した設定の違いはこれだけ）
- コード: `src/pcc/lattice/context.py`（split == "ray"）、テスト `tests/test_lattice_split_ray.py`
- 出力: `outputs/runs/EXP-0287/`
- 状態: **キューに入れた（2026-12-23 21:06、0247 の直後）**。EXP-0286 で形 C を採った（−0.85%）ため。評価は学習の後に `scripts/exp/jobs/EXP_0287_real.sh`（セッション pcc-ana-0287wait が待つ）で自動に。準備: CPU の 3 歩 ＋ 評価 ＋ 保存は通った（19:54）

## 目的・仮説
- [EXP-0286](EXP-0286_canon_renorm_dev_real.md) の形 C（符号化器と復号器が「光線が通るボクセルはその区間と補正 0」を正規の名前にし、それ以外の名前の確率を捨てる）は、0255 の重み（中心の投影の名前で学習）のままで効く。
- モデルは中心の投影の名前を学んでいる。光線が通るボクセルで中心の投影が隣の区間に入る場合（返りの数 %）、学んだ名前と送る名前が食い違う。学習の目標も同じ名前にすれば、距離の分布はその区間に、横の補正は 0 に確率を集めるはずで、さらに下がる見込み。
- グラフの要素: 取得のグラフの「光線の上のボクセル ＋ 横の補正」という表し方の名前の付け方を、光線（取得のグラフのノードの予測した向き）に合わせる。

## 設定
| 項目 | 値 |
|---|---|
| 比べる対 | 0255（split: center）と 0287（split: ray）。同じ初期値・データの順・40,000 歩・seed |
| 評価 | 実際のバイト数。どちらも形 C の符号化（`--free`、`lat_canon: 2`）、EXP-0286 と同じ 08 の 6 フレーム × 5 率、CPU。各率の最初のフレームを復号 |
| 補足 | eval_final.json の見積もりは、名前の付け方が違うので 2 本の間で比べない（報告だけ） |

## 判断の基準（結果の前に決めた、2026-12-23 20 時）
- **採る**: 0287 / 0255 の率ごとの比（6 フレームの平均の bpp の比）の幾何平均が −0.3% 以下、30 組の 8 割以上で 0287 が少ない、復号がすべて可逆 → 第 3 回の学習し直し（フレーム内の形）に split: ray を入れる。フレーム間の形は、同じ変更の dev の 1 本（0256 ＋ split: ray）で確かめてから。
- **採らない**: 幾何平均が −0.1% より大きい。
- その間: ユーザーと決める。

## 実行コマンド
```bash
# キュー: EXP-0287 lattice configs/lattice/EXP-0287_lattice_dev_fast_intra_splitray.yaml（0247 の直後）
bash scripts/exp/jobs/EXP_0287_real.sh      # 学習の後、形 C の実際のバイト数（3 セッション）
python scripts/analysis/exp0286_compare.py --dir outputs/runs/EXP-0287 --variant real_C --ref C --ref-dir outputs/runs/EXP-0286
```

## 結果
（学習と評価の後に。）
