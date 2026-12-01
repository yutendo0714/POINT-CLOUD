# docs/ 索引

| ディレクトリ | 内容 | 命名 |
|---|---|---|
| [research/](research/) | テーマ、関連研究、アイデアの評価、計画（随時更新） | `NN_<topic>.md` |
| [experiments/](experiments/) | 実験の記録（1 実験 1 ファイル、wandb run と紐づける） | `EXP-XXXX_<slug>.md` |
| [analysis/](analysis/) | データやモデルの分析レポート | `ANA-XXXX_<slug>.md` |
| [decisions/](decisions/) | 設計判断の記録（ADR） | `ADR-XXXX_<slug>.md` |
| [worklog/](worklog/) | 日々の作業ログ | `YYYY-MM-DD.md` |
| [templates/](templates/) | 上記のテンプレート | — |

## 研究
- [00_overview](research/00_overview.md): テーマ、中心仮説、マイルストーン
- [01_literature](research/01_literature.md): 関連研究マップと新規性
- [02_idea_evaluation](research/02_idea_evaluation.md): 研究案の評価
- [03_plan](research/03_plan.md): GFA-3D の設計の叩き台、実験の段階、go/no-go
- [04_design_space_coverage](research/04_design_space_coverage.md): 提案書の設計空間のカバー状況（試したこと、まだ空白のこと）
- [05_exploration](research/05_exploration.md): 探索の進め方（仮説ごとにゼロからの適切な学習で確かめる）、仮説と実験の対応、ロードマップ
- [06_base_methods](research/06_base_methods.md): ベースの手法を広げる計画（RENO、SparsePCGC / Unicorn、自作 AE など）
- [07_hypothesis_bank](research/07_hypothesis_bank.md): **仮説バンク**（見切らずに広げる仮説の一覧と状態）
- [proposal（原典）](research/proposal_GLIC_sparse_lidar_2026-11-18.txt): ユーザー作成の研究提案書

## 実験
| ID | 内容 | 状態 | wandb |
|---|---|---|---|
| [EXP-0001](experiments/EXP-0001_elic_repro_samples.md) | ELiC 公式重みの動作確認（同梱サンプル） | 完了 | [KITTI](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/o8qnk1zt) / [Ford](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/eo0anshv) |
| [EXP-0002〜0038](experiments/EXP-0002-0008_dev_ladder.md) | 開発プロトコルでの比較（すべてゼロから 40k） | 40k の 29 本と 100k の 2 本が完了。**C1g + 市松模様の符号化順が −7.01% で最良**（1 seed）。GLIC の「どこを見るか」は、学習したスコアで選ぶ形（−5.02%）で距離選別（C1g、2 seed の平均 −4.05%）を上回った。生のコサイン選別と適応次数は、その条件では下回った・差が出なかった（[仮説バンク](research/07_hypothesis_bank.md)） | group M4-dev-ablation |
| [EXP-0009 / 0010](experiments/EXP-0009-0010_m1_testset.md) | 公式 ELiC と G-PCC アンカー（テストセット） | 完了（ELiC は G-PCC 比 −24.3%。論文との差の原因は [ANA-0004](analysis/ANA-0004_gpcc_anchor.md) で特定: ELiC は一致、差は G-PCC アンカー） | [0009](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/goqocqv5) / [0010](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/gz35eoxr) |
| [EXP-0011](experiments/EXP-0011_codec_roundtrip.md) | 実符号化の往復検証（GFA-3D や球面 PE 込みで復号できるか） | 完了（すべて完全一致） | — |
| [EXP-0054](experiments/EXP-0054_sparsepcgc_vs_elic_same_frames.md) | SparsePCGC（公式の重み）の再現と、ELiC との同じフレーム・同じ指標での比較。オフセット補正の効き（HB-33 の土台） | 完了: KITTI の 16〜12 bit で SparsePCGC は ELiC とほぼ同じ（D1 −0.85%）、補正込みで −6.40%。Ford の 2 フレームで SparsePCGC の復号が一致しない問題あり | group EXP-0054 |
| [EXP-0055](experiments/EXP-0055_elic_plus_offset.md) | ELiC の復号結果に SparsePCGC のオフセット補正を後付け（学習なし、HB-34） | 完了: KITTI の 16〜12 bit で D1 −5.56%、D2 −7.90%（ビットはそのまま） | group EXP-0055 |
| [EXP-0060〜0062](experiments/EXP-0060-0062_dev_offset.md) | 復号後のオフセット補正にグラフ文脈（HB-33、非可逆の方向 A） | 0060 / 0061 完了: KITTI の 110 フレームで、ELiC と同じビットのまま 16〜12 bit の BD-rate が D1 −12.64% / D2 −18.96%（GFA あり）。GFA なしは −7.03% / −9.73%、公式の重みは −5.55% / −7.90% | group M4-dev-offset |
| [EXP-0084〜0086](experiments/EXP-0084-0086_dev_transform.md) | 変換型（PCGCv2 型）: GFA なし / C1g 型 / 学習で選ぶ形を、符号化側と復号側の変換に（HB-26、ADR-0007） | 完了: PCGCv2 の既定の重み（α = 1）では潜在表現のビットが 0 に潰れ、符号化器として働かなかった（この条件での結果）。α の見当つけ（EXP-0088〜0090）も完了（α 32 から働く） | group M4-dev-transform |
| [EXP-0091〜0105](experiments/EXP-0091-0105_dev_transform_alpha.md) | 変換型を α 32 / 128 でやり直す（HB-26）、原因の切り分け（GFA の場所、学習済みの重みから始める。HB-65 / 66） | α 32 のゼロからでは、GFA ありが下回った（両側に入れたとき。片側ずつなら下回らない）。**学習済みの T-A から始めると上回った**（検証の損失 −2.13% / −2.00%、2 seed。学習で選ぶ形は −2.92%） | group M4-dev-transform |
| [EXP-0109〜0112](experiments/EXP-0109-0112_dev_transform_skeleton_prior.md) | 変換型の潜在表現の確率モデルを、骨格で条件づける（HB-67。市松模様の 2 段も） | 実装とテストが完了。smoke で潜在表現が潰れかけたので、レートの立ち上げを足した。本番（対照を含む 3 本）は予約 | group M4-dev-transform |
| [EXP-S](experiments/EXP-S_screening.md) | スクリーニング（中止。実行前に取り消し、ADR-0005） | 中止 | — |

## 分析
| ID | 内容 |
|---|---|
| [ANA-0001](analysis/ANA-0001_lidar_sparsity.md) | 疎な LiDAR で、固定近傍はどれだけ空振りするか |
| [ANA-0002](analysis/ANA-0002_candidate_neighbourhoods.md) | 復号側で再現できる候補近傍の質とコスト |
| [ANA-0003](analysis/ANA-0003_elic_bit_allocation.md) | ELiC はどこでビットを使っているか（M2 診断。テストのサブセットでも再現） |
| [ANA-0004](analysis/ANA-0004_gpcc_anchor.md) | ELiC の G-PCC 比が論文と合わない原因（ELiC は一致、差は G-PCC アンカーの版・設定・重複点の扱い）。G-PCC を介さない SOTA の目安 |

## 設計判断
| ID | 内容 |
|---|---|
| [ADR-0001](decisions/ADR-0001_base_codec.md) | ベースのコーデックに ELiC を使う |
| [ADR-0002](decisions/ADR-0002_environment.md) | 実行環境（Python 3.10.20 + torch 2.2.1+cu118 + TorchSparse） |
| [ADR-0003](decisions/ADR-0003_datasets_protocol.md) | データセットと評価プロトコル |
| [ADR-0004](decisions/ADR-0004_gfa3d_design.md) | GFA-3D（グラフ文脈モジュール）の設計 |
| [ADR-0005](decisions/ADR-0005_proper_training_for_decisions.md) | 判断に使う実験は、簡易版にせずゼロからの適切な学習で行う |
| [ADR-0006](decisions/ADR-0006_geometric_selection_over_feature_similarity.md) | 近傍の選別は幾何（距離）を基本にし、以後は C1g を土台にする |
| [ADR-0007](decisions/ADR-0007_glic_faithful_transform_track.md) | GLIC 本来の使い方（変換符号化の中のグラフ集約）を最優先にする。土台は PCGCv2 の TorchSparse 移植 |
| [ADR-0008](decisions/ADR-0008_three_lanes.md) | GPU の 3 枠を 3 本の筋（A: GLIC を強くする / B: GLIC が効くモデルにする / C: GLIC と独立に全体を良くする）として並行させる |
