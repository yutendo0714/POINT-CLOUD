# ベースの手法を広げる計画（探索の軸 2）

作成: 2026-11-20。ベースは未固定（[提案書](proposal_GLIC_sparse_lidar_2026-11-18.txt)、[04](04_design_space_coverage.md)）。
これまでの実験はすべて ELiC の上で行った。**これが最大の空白**なので、並行して埋める。

## 目的
1. ELiC で得た知見が、ELiC 固有か、一般に成り立つかを確かめる。知見とは次の 2 つ。
   - グラフで周りを見ることと、球面の相対幾何は効く。
   - 生の特徴によるコサイン選別と適応次数は効かない。
2. GLIC 本来の使い方を試す。変換（analysis / synthesis）にグラフ集約を入れる方向 A と、非可逆のコーデック。
3. どのベースで最も伸びるかを見て、主張の舞台を決める。

## 候補と進め方
| ベース | 種類 | 依存 | GFA を入れる位置 | 手間 | 状態 |
|---|---|---|---|---|---|
| ELiC | 可逆の占有符号化、実時間 | TorchSparse（構築済み） | 予測の直前（B: s0 / s1）、子へ伝える特徴（A 寄り: s2） | — | 実験中 |
| **RENO**（ELiC の元） | 可逆の占有符号化、実時間、BoE やレベル間の特徴伝播なし | TorchSparse（構築済み） | 予測の直前（s0 / s1） | 小 | **移植済み**（2026-11-20、`src/pcc/models/reno`）。R-A / R-B2 / R-C1g / R-C1 をキューに入れた（EXP-0041〜0044） |
| **SparsePCGC**（TPAMI 2022） | 可逆と**非可逆**。マルチスケールの sparse tensor。LiDAR（KITTI / Ford）の結果あり | MinkowskiEngine 0.5 + PyTorch 1.x。専用の venv を作る | 非可逆の変換（**本格的な A**）と、占有確率の近似（SOPA、B） | 中〜大。環境構築と KITTI での再現から | 環境構築に着手する |
| Unicorn v1 / v2（TPAMI 2024） | SparsePCGC の後継。静的・動的、可逆・非可逆 | MinkowskiEngine | 同上 | 大 | SparsePCGC の後 |
| 自作の軽量オートエンコーダ（PCGCv2 型を TorchSparse で） | 非可逆 | 構築済み | 変換 | 中 | SparsePCGC の環境が難航したときの代案 |
| 八分木 Transformer 系（OctAttention、EHEM など） | 可逆、非実時間 | — | 文脈の注意機構 | 中 | 必要になったら |

## 手順
1. **RENO の移植**（`src/pcc/models/reno/`）
   - upstream と推定 bpp が一致することをテストで確かめる。
   - 開発プロトコル（ゼロから 40k）で、R-A（RENO）、R-B2、R-C1g を学習し、ELiC での傾向と比べる。
2. **SparsePCGC**
   - submodule で固定する。
   - 専用の venv `.venv-me` を作る（PyTorch 1.13 系 + MinkowskiEngine 0.5.4、gcc-11、CUDA 11.8）。
   - KITTI での可逆と非可逆の再現（公開の学習済みモデル）。
   - 変換に GFA を入れる（方向 A）。
3. GPU は 3 枠すべてが ELiC 系で埋まっている。他のベースの準備ができたら、1 枠をそちらに回す。

## 評価に使うデータ（独立した軸にはしない）
- nuScenes のフル版（32 ビーム）: 入手中（`scripts/data/download_nuscenes_lidar.py`）。有望な構成は KITTI に加えて nuScenes でも評価する。
- リングを間引いた KITTI（32 / 16 ビーム）: 必要になったときの補助。`src/pcc/data/rings.py` は準備済み。

## RENO の移植メモ（2026-11-20）
- upstream（third_party/RENO @ 973ba2d）とは、パラメータ名を合わせた。公式の重み（model/SemanticKITTI/ckpt.pt）がそのまま読める。
- **upstream の network.py は、この環境では正しく動かない。** FOG（ストライド 2 の TorchSparse 畳み込み）による階層の構築で、2 段目以降に親が欠ける。小さな例で確認した。TorchSparse の版の違いによると思われる。
  - 移植版は ELiC と同じ Morton 階層で作る。座標と符号の集合は同じで、符号化の規約（オクタントの番号、埋め込み）は upstream と 1 行ずつ照合した。
- 妥当性の確認（`tests/test_reno_port.py`）: 公式の重みを移植版に入れると、同じフレームで公式 ELiC の 1.04〜1.10 倍。学習前のモデルは約 2.7 倍。
  - 論文の傾向（ELiC は RENO より良い）と整合する。規約の誤りがあれば、学習前に近い値になるはず。
- 注意: upstream RENO は重複点を取り除かない。移植版は階層を作るときに取り除く（ELiC と同じ）。
