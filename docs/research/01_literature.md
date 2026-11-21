# 関連研究マップと新規性

調査日: 2026-11-17 〜 18（arXiv・GitHub・CVF の公開情報）。数値は各論文の報告値。
BD-rate はマイナスほど良い。

## 1. ベースライン候補: 実時間 sparse conv 系

### ELiC（CVPR 2026, ETRI; arXiv 2511.14070; github moolgom/ELiCv1）
- 構成: voxel と octree のハイブリッドで、Morton 順を保ったまま階層化する。
  - 各レベルで子の 8 bit 占有コードを 2 段で符号化する（Q1 = O mod 16、Q2 = O // 16。どちらも 16 値の softmax）。
  - 算術符号化は自前の C++ 実装。
- 畳み込み: すべて 3×3×3 の submanifold sparse conv（TorchSparse++）で、1 レベルあたり 12 層（ResNet ブロック 6 個）。
- Cross-bit-depth 特徴伝播: 親の特徴を子に複製し、オクタント埋め込みと softmax 重みでブレンドする。
- Bag-of-Encoders: K=5 個のネットワークとベース 1 個を持つ。
  - Q1/Q2 のヒストグラムを k-means で分類し、7 bit 以上のレベルではどれを使うかのインデックスを伝送する。
  - 6 bit 以下のレベルはベースのネットワークを使う。
- 規模: D=32 で約 2.0M パラメータ（チェックポイント 8.1MB）。ELiC-Large（D=64）は 8.04M。
- 性能（BD-rate vs G-PCC v30、16〜12 bit）: ELiC（D=32）が Ford で −22.97%、KITTI で −29.23%。ELiC-Large が Ford で −26.54%、KITTI で −33.26%。
  - アンカーの「G-PCC v30」は MPEG の Enhanced G-PCC test model v30（WG7 N01167、2025）。MPEG の内部のソフトで、公開されていない。repo に同梱の tmc3 は別物（mpeg-pcc-tmc13 release-v23.0 のビルドで、RENO の repo と同一）。
  - 付録の RD 曲線（SVG）から各手法の bpp を読める。ELiC の bpp は私たちの測定と一致し、v30 の bpp は 13 / 12 bit だけ私たちの v23 より大きい（[ANA-0004](../analysis/ANA-0004_gpcc_anchor.md)）。
  - G-PCC を介さない ELiC 比（論文の図の値、KITTI）: TopNet −6.8%、ELiC-Large −5.7%、RENO-Large −3.3%、Unicorn −0.1%、RENO +11.8%。
- 速度（RTX 3090、1 フレームあたり）: ELiC が 0.121 / 0.111 s、ELiC-Large が 0.138 / 0.121 s。
- データ:
  - Ford は 01 で学習し、02 / 03 で評価する（MPEG CTC、1 mm、18 bit）。
  - SemanticKITTI は 00–10 で学習し、11–21 で評価する。
  - 1 つのモデルを posQ=4（16 bit）で学習し、posQ 4/8/16/32/64 の全レートで使う。
- 論文自身が「13–15 bit のレベルでは 3×3×3 内の近傍は平均 1 個以下」と指摘している。
- コード上の注意: 学習スクリプトは全フレームを RAM に読み込む（KITTI 00–10 で約 33GB）。この機械（31GB）では遅延ロードが必要。

### ELiCv2（ETRI; arXiv 2611.04174, 2026-11-03）
- グラフや kNN は使わず、kernel map の探索をなくして高速化している。
- 符号化: codebook 付きの indexed rANS。オクタントを偶奇で {1,2,4,7} と {0,3,5,6} に分けて 2 段で符号化する。
- ego-motion を使ったフレーム間（temporal）文脈を持つ。
- Jetson Thor で 20 Hz。平均 BD-rate vs G-PCC は C=64 の inter で −35.22%（比較対象の AnyPcc は −32.87%）。
- アンカーは G-PCC TM13v34（intra）。bpp の分母は posQ=1 のボクセル数で固定。ELiC の論文とはアンカーが違い、ELiCv1 の KITTI の値は −26.06%（ELiC の論文では −29.23%）。
- SemanticKITTI（vs TM13v34）: ELiCv2 C=32 intra −24.62%、C=32 inter −28.27%、C=64 intra −29.09%、C=64 inter −32.61%、AnyPcc −32.57%、TopNet −31.66%、RENO −17.11%。ELiCv1 比に直すとおよそ、C=64 inter −8.9%、AnyPcc −8.8%、TopNet −7.6%、C=64 intra −4.1%（[ANA-0004](../analysis/ANA-0004_gpcc_anchor.md)）。

### RENO（CVPR 2025; github NJUVISION/RENO）
- 最初の実時間ニューラル LiDAR コーデック（14 bit で 10 fps、モデル 1MB）。3×3×3 の sparse conv を使う。
- 性能: G-PCCv23 比 −12.25%、Draco 比 −48.34%。ELiC のコードの元になっている。

### AnyPcc（CVPR 2026）
- 市松模様の空間文脈とチャネル文脈を使い、インスタンス適応のファインチューニングを行う。

### TopNet（CVPR 2025）
- 適応長のスライディングウィンドウ attention を使う。

## 2. 非実時間・高性能系（グラフや球面構造を使うもの）

### PACE（Zhu, You, Ding, Ma; arXiv 2605.01320）
- 1024 ノードの窓に対する非因果バックボーン（Mamba）と、ビームインデックスによる前処理。
- **GPE（kNN EdgeConv によるグラフ位置符号化）の効果が大きい。** Ford で GPE なしが −38.22 / −46.14%、ありが −50.19 / −55.07%（FP / AR）。
  - 相対ビット量で見ると約 19% の削減で、局所 kNN の幾何が強く効くことを示している。
- 段数を変えられる予測器: 1 段から 8 段で −50.19 → −53.81%。

### SPEM（USTC; arXiv 2611.16212, 2026-11-12）
- 直交座標の octree トークンに、球面座標の多周波 RoPE を加える。
- PACE-AR（直交座標）比: KITTI −14.53%、Ford −24.01%、nuScenes −14.28%、QNX −36.76%。
- 方位角の寄与が最も大きい。S1 → S8 で 9.214 → 8.576 bpp。
- **走査構造（球面座標）を意識した文脈が大きく効く** ことの直接の証拠。

### Towards Practical Lossless Neural Compression for LiDAR（Yu et al.; arXiv 2603.25260、前版 2508.20466）
- 高解像度で文脈が疎になる問題（HRCS）を、GRED（再密化）と XFP で扱う。
- 整数のみで推論する。浮動小数の推論では GPU が変わると復号に失敗する例を示している。
- 102.5M パラメータ。
- 研究への含意: 決定性は実用上の論点で、グラフ構築も整数座標から決定的に行うべき。

## 3. グラフや kNN を使う点群圧縮（新規性の確認先）
| 手法 | 内容 |
|---|---|
| NPAFormer (arXiv 2208.12573; Xue, Wang, Ma) | LiDAR 向けの kNN と self-attention。G-PCC 比で非可逆 >17%、可逆 >14% |
| PCGFormer (VCIP 2022) | 物体点群向けの kNN self-attention と sparse conv |
| Graph-PCC (Pattern Recognition 2026) | グラフを使う点群圧縮 |
| CRCIR (ECCV 2024) | 点ベースの残差符号化。kNN グラフのエントロピーモデル |
| S2C context (TIP 2026) | 文脈モデル |
| PACE / SPEM の GPE | kNN EdgeConv による位置符号化 |

### 方向 A（非可逆の変換）系（2026-11-18 追記）
| 手法 | 内容 |
|---|---|
| SparsePCGC（TPAMI 2022; github NJUVISION/SparsePCGC） | マルチスケールの sparse tensor、SOPA（占有確率の近似）、SLNE（局所近傍の埋め込み）。可逆・非可逆、密な点群と LiDAR |
| Unicorn（TPAMI 2024; github NJUVISION/Unicorn） | SparsePCGC の後継。マルチスケールの条件付き符号化。静的・動的、可逆・非可逆 |
| DAFM-JP-PCC（2026-09; github nnunobm/DAFM-JP-PCC） | JPEG Pleno PCC の解析・合成変換を、正規化したブロック占有記述子で変調する。**密度適応を変換側に入れる先行研究**（案2 × 方向 A） |

## 4. 画像側の元ネタ

### GLIC（CVPR 2026, SJTU ほか; arXiv 2603.25316; github UnoC-727/GLIC、MIT）
- ノードは特徴マップ上の位置。8×8 の窓ごとに候補を共有する。
- 候補は 2 種類で、GN 層と GS 層が交互に並ぶ。
  - local: 窓を囲む 16×16 の領域
  - global: 特徴マップ全体から 16×16 個を等間隔に抜き出したもの
- 選別: 射影前の特徴どうしのコサイン類似度を、ノードごとのしきい値で切る。
  - しきい値は二分探索 5 回で、ノードの割当数 k_i を満たすように決める。
  - k_i は Sobel 勾配の RMS に比例させる。平均 top_k=64、範囲は diff_scale=1.5 で圧縮する。
- 集約: マスク付きのコサイン attention（学習可能なスケールと、Swin-v2 型 CPB による相対位置バイアス）と GDFN。
- GFA ブロックは analysis / synthesis 変換にだけ入れる。エントロピーモデルは ELIC の SCCTX。
- グラフは GFA の入力特徴から 1 回だけ作り、6 層で共有する。
- 性能（BD-rate vs VTM-9.1）: Kodak −19.29%、Tecnick −21.69%、CLIC −18.71%。
- アブレーション（Kodak）: global なしで −16.98%、一様次数の kNN-GNN で −16.97%。
  - 適応次数と global は、それぞれ約 2.3 ポイント効いている。

### GABIC（ICIP 2024; arXiv 2410.02981）
- 学習型画像圧縮での kNN グラフ attention。GLIC より前の研究。

## 5. 3D バックボーン（設計の参考）
- **PTv3**: シリアライズ（空間充填曲線）とパッチ attention。近傍探索を安く済ませる手本。
- **SphereFormer**: 放射方向の窓を使い、遠距離の mIoU を 13.3 → 30.4 に改善。LiDAR で放射・角度構造が重要な証拠。
- **OA-CNNs**: 「適応性こそが鍵」という主張。
- **DGCNN**: 特徴空間の動的 kNN。
- **Deformable Conv**（Dai et al., ICCV 2017）。

## 6. 学会ポスター P2-16（出発点）
- ELiC に deformable conv を入れたもの。サンプリングは 8³ ブロックの中に限られる。
- 実測では、8³ の中に入る 8-NN は 13–45% にとどまる（[ANA-0001](../analysis/ANA-0001_lidar_sparsity.md)）。

## 7. 新規性マップ
| 要素 | 状況 |
|---|---|
| kNN やグラフによる受容野の拡大 | **既存**（NPAFormer、PCGFormer、CRCIR、PACE / SPEM の GPE） |
| 特徴空間の近傍 | **既存**（DGCNN） |
| 点群圧縮でのノードごとの適応次数（特に、圧縮に固有の難しさ指標による割当） | 見当たらない |
| 3D 向けに作り直した dual-scale（走査を意識した global 候補） | 見当たらない |
| 実時間 sparse conv コーデックへの、計算予算付きの適応グラフ | 見当たらない |
