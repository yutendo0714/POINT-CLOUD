# ベースの手法を広げる計画（探索の軸 2）

**2026-12-08: これはフェーズ 1（GLIC の流れ）の計画で、終了した（[ADR-0015](../decisions/ADR-0015_glic_track_closed.md)）。** ベースの手法の今の考えは、[ADR-0014 の追記](../decisions/ADR-0014_baselines_official_not_glic.md)（役割で分ける）と、アイデアごとに合うアーキテクチャを選ぶ方針（2026-12-08 の worklog）。

作成: 2026-11-20。ベースは未固定（[提案書](proposal_GLIC_sparse_lidar_2026-11-18.txt)、[04](04_design_space_coverage.md)）。
これまでの実験はすべて ELiC の上で行った。**これが最大の空白**なので、並行して埋める。

## 目的
1. ELiC で得た知見が、ELiC 固有か、一般に成り立つかを確かめる。知見とは次の 2 つ。
   - グラフで周りを見ることと、球面の相対幾何は効く。
   - この条件では、生の特徴によるコサイン選別は距離選別を下回り、適応次数（cos 選別の上）は差が出なかった。
2. GLIC 本来の使い方を試す。変換（analysis / synthesis）にグラフ集約を入れる変換側と、非可逆のコーデック。
3. どのベースで最も伸びるかを見て、主張の舞台を決める。

## 候補と進め方
| ベース | 種類 | 依存 | GFA を入れる位置 | 手間 | 状態 |
|---|---|---|---|---|---|
| ELiC | 可逆の占有符号化、実時間 | TorchSparse（構築済み） | 予測の直前（予測側: s0 / s1）、子へ伝える特徴（変換寄り: s2） | — | 実験中 |
| **RENO**（ELiC の元） | 可逆の占有符号化、実時間、BoE やレベル間の特徴伝播なし | TorchSparse（構築済み） | 予測の直前（s0 / s1） | 小 | **移植済み**（2026-11-20、`src/pcc/models/reno`）。R-A / R-B2 / R-C1g / R-C1 をキューに入れた（EXP-0041〜0044） |
| **SparsePCGC**（TPAMI 2022） | 可逆と**非可逆**。マルチスケールの sparse tensor。LiDAR（KITTI / Ford）の結果あり | MinkowskiEngine 0.5 + PyTorch 1.x。専用の venv を作る | 非可逆の変換（**本格的な A**）と、占有確率の近似（SOPA、B） | 中〜大。環境構築と KITTI での再現から | 環境構築済み。再現と ELiC との比較中（EXP-0054） |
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
   - 変換に GFA を入れる（変換側）。
3. GPU は 3 枠すべてが ELiC 系で埋まっている。他のベースの準備ができたら、1 枠をそちらに回す。

## 評価に使うデータ（独立した軸にはしない）
- nuScenes のフル版（32 ビーム）: 入手中（`scripts/data/download_nuscenes_lidar.py`）。有望な構成は KITTI に加えて nuScenes でも評価する。
- リングを間引いた KITTI（32 / 16 ビーム）: 必要になったときの補助。`src/pcc/data/rings.py` は準備済み。

## RENO の移植メモ（2026-11-20）
- upstream（third_party/RENO @ 973ba2d）とは、パラメータ名を合わせた。公式の重み（model/SemanticKITTI/ckpt.pt）がそのまま読める。
- 階層は ELiC と同じ Morton 階層で作る（ストライド付きの畳み込みを使わない）。座標と符号の集合は upstream の FOG と同じ。
- **upstream との完全一致を確認した**（`tests/test_reno_port.py`）: 公式の重みで、posQ 4 / 16 / 64 の推定 bpp の相対差は 0〜1e-7。
- **訂正（同日）**: 最初は「upstream の FOG がこの環境では壊れる」と書いたが、誤りだった。
  - upstream のスクリプトは TorchSparse を `kmap_mode = "hashmap"` に設定してから動かす。私の確認では、それをせずに既定の `hashmap_on_the_fly` のまま動かしていた。
  - 同じ設定にすれば、upstream は正しく動く。RENO にも環境にも問題はない。
  - ELiC の移植と RENO の移植はストライド付きの畳み込みを使わないので、どちらの設定でも結果は完全に同じ（確認済み）。これまでの実験への影響はない。
- 参考: 公式の重みで、同じフレームでの RENO / ELiC の比は 1.04〜1.10。論文の傾向と整合する。
- 注意: upstream RENO は重複点を取り除かない（入力側で取り除く前提）。移植版は階層を作るときに取り除く（ELiC と同じ）。

## SparsePCGC の準備（2026-11-20）
- third_party/SparsePCGC（696de11）と MinkowskiEngine v0.5.4（9f81ae6）を submodule で固定した。
- 専用の環境は `env/setup_env_me.sh`（`.venv-me`: torch 1.13.1+cu117、ME 0.5.4）。
  - CUDA 11.8 と gcc-11 でビルドする。ME の作業用コピーに thrust の include を足す（upstream は無改変）。
  - torch 1.13 は sm_89 を知らないので、sm_86 でビルドする（Ada でもそのまま動く）。
- 公開アセットは `/dpl/sparsepcgc`。学習済みモデル（sparse_low / high / offset）と、テストデータ（KITTI 110 フレーム、Ford 90 フレーム）。
- LiDAR の非可逆は、粗く量子化して可逆で符号化し、復元時にオフセットを補正する方式。
  - **GLIC の synthesis 変換にあたる部分は、オフセット補正のネットワーク**（補正）になる（仮説バンク HB-33）。
- ビルドで直したこと。いずれも作業用コピーへのパッチで、upstream は無改変。
  - torch 1.13 の `ATen/cuda/CUDAUtils.h` は、`at::Tensor` が定義済みでないと通らない → `spmm.cu` で先に `torch/extension.h` を読む。
  - gcc 11 では pybind11 の `py::self == py::self` のテンプレート推論が失敗する → `__eq__` を明示的に定義する（意味は同じ）。
  - Python 3.10 では `collections.Sequence` が無い → `collections.abc` から読む（5 ファイル）。
  - SparsePCGC は `DataFrame.append` を使う → pandas を 1.5.3 に固定する。
  - 確認: `.venv-me` で ME の sparse conv が GPU で動く。
- 再現と ELiC との比較は EXP-0054（同じフレーム、同じ指標）。
  - 入力は一意な名前のリンクにする（両 upstream ともフレーム番号で出力を名付けるので、KITTI では系列をまたいで上書きされる）。

## PCGCv2（2026-11-24、変換型の土台。ADR-0007）
- NJUVISION/PCGCv2（DCC 2021、MIT）。third_party/PCGCv2 に submodule として固定。
- 符号化側の変換で 1/8 の解像度の潜在表現（8 チャンネル）を作り、分解型の事前分布で符号化する。粗い座標は可逆に送る（upstream は G-PCC、ここでは ELiC）。復号側の変換が、子を 8 つ作って占有を判定し、各段の点の数だけ上位を残す。
- TorchSparse に移植した（`src/pcc/models/transform/pcgcv2.py`）。公式の ME の出力との一致は `tests/test_pcgcv2_port.py` で確かめる。
- 候補として見たが土台にしなかったもの: Unicorn（repo は紹介ページで本体のコードがない）、UniPCGC（MIT、可変レート。重みは Baidu。2 つ目の候補）。
