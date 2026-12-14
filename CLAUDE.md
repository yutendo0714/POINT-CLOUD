# POINT-CLOUD — 作業ルール

疎な LiDAR 点群のジオメトリ圧縮を研究・実験するプロジェクト。
現在のテーマ（2026-12-06 から、[ADR-0011](docs/decisions/ADR-0011_graph_as_compression_principle.md)）: 点群圧縮の本質的な課題と特性を踏まえ、グラフならではの強みを圧縮の原理（何を送り、何を予測し、どの順で復号するか）に使う新しいアイデアを研究する。対象は当面、疎な LiDAR の可逆圧縮。ベースの手法は固定しない。比較の基準は、公式の値・公式の重み（テストのプロトコル）と、開発のプロトコルでは素の ELiC（A）。GLIC の系統の 0123 は基準にしない（2026-12-08、[ADR-0014](docs/decisions/ADR-0014_baselines_official_not_glic.md)）。別のセンサへの一般化は nuScenes で確かめる。対象は自車の範囲を除いた場面の点、比較の基準は nuScenes で学習し直したもの（公式の重みのままも併記）（2026-12-10、[ADR-0016](docs/decisions/ADR-0016_nuscenes_generalization_protocol.md)）。2 つ目の評価の条件として、点ごとの誤差 2 cm 以内・全点・順を保つ条件（Spindle の条件）でも比べる（2026-12-11、[ADR-0017](docs/decisions/ADR-0017_second_condition_bounded_error.md)）。案の選択はすべて dev のプロトコル（00〜07・09・10 で学習、08 で評価）で行い、test（11〜21）は決めた構成の最終の確認に一度だけ使う（2026-12-14、[ADR-0018](docs/decisions/ADR-0018_select_on_dev_test_once.md)）。いろいろな可能性を検討したうえで、最終的には SOTA を目指す。
全体像は [docs/research/00_overview.md](docs/research/00_overview.md)。
方針の原典は [提案書（2026-12-06）](docs/research/proposal_graph_compression_principle_2026-12-06.txt)。それより前の GLIC の移植（[2026-11-18 の提案書](docs/research/proposal_GLIC_sparse_lidar_2026-11-18.txt)）の流れは終了した（2026-12-08、[ADR-0015](docs/decisions/ADR-0015_glic_track_closed.md)）。成果は記録と道具（学習・評価の仕組み）として残すが、比較の基準にも、続ける方向にもしない。試したことと空白は [04_design_space_coverage](docs/research/04_design_space_coverage.md) で管理する。

## 研究の進め方（原則）
- **早い段階で見切りをつけない。** 「いろいろ検討して、仮説と実験を繰り返す」が基本。対象は、3 次元点群圧縮でのグラフの有効な使い方。GLIC の適応受容野の流れは終わっていて、この原則の対象に含まない（[ADR-0015](docs/decisions/ADR-0015_glic_track_closed.md)）。
- 1 つの構成や 1 回の学習量で効かなかったことは、「その条件では下回った」と記録する。その方向を閉じない。
- 理論的に見込みが薄そうでも、深層学習では実験すると効くことが普通にある。安く試せるものは試す。
- 仮説は [仮説バンク](docs/research/07_hypothesis_bank.md) に積み、可能性を広げ続ける。
- ある方法が良い結果を出しても、それ以外の可能性を捨てない。比較の基準点として使う。
- **下から（今のモデルの診断、課題解決型）と上から（他分野の優れた機構や設計思想、アイデア創出型）の両方を、同じ重みで扱う。**研究の軸（グラフを圧縮の原理に使う）は保ち、他分野の機構は、グラフのアイデアを発展させる・効く条件をつくる・効きを引き出すために取り入れる。どちらから来た発想も仮説として扱い、グラフの要素は外して比べられるようにしておく（グラフなしの対照を残す）。
- **グラフの情報は無料ではない。**復号側で作れるか（作れないなら送る費用を含めて）、全体の総ビットと速度で比べる。真値を見る Oracle は診断に限り、性能として報告しない。
- **GPU と CPU は、グラフならではの強みを圧縮の原理に使う新しいアイデアの研究にだけ使う**（2026-12-06 から、[ADR-0012](docs/decisions/ADR-0012_all_resources_to_new_graph_ideas.md)）。既知の仕組みを土台に載せるだけの改良、土台の調整、基準の seed を足すだけの run には使わない。比較の基準とグラフなしの対照は、新しいアイデアの比較に要る分だけ走らせる。

## 参照範囲
- /workspace 以下で参照してよい研究プロジェクトは POINT-CLOUD だけ。他のディレクトリは読まず、/workspace 全体の検索もしない。
- /workspace の外（/dpl、Web、GitHub、Hugging Face、arXiv など）は参照してよい。ただし /dpl にある既存のデータセットには触らない。
- 他の Claude チャットの履歴やメモリは参照しない（バイアスを避けるため）。知見はこのリポジトリの docs/ に残す。

## 環境
- Python 3.10.20（pyenv、`.python-version`）と venv `.venv`。実行前に必ず `source env/activate.sh` する。
- 構築は `bash env/setup_env.sh`。torch 2.2.1+cu118 を入れ、TorchSparse は third_party/torchsparse から gcc-11 と CUDA 11.8 でビルドする。
- GPU は RTX 4070 Ti SUPER 16GB。この研究専用のマシンなので、CPU と GPU は自由に使ってよい。

## データ
- データセットは /dpl/<name>/ に置き、リポジトリからは data/<name> のシンボリックリンクで参照する（`scripts/data/link_datasets.sh`）。
- 取得スクリプトは scripts/data/ に置く。新しいデータを追加したら data/README.md に追記する。

## ジョブ管理（tmux）
- 長時間のジョブは `scripts/tmux/launch.sh pcc-<name> outputs/logs/<area>/<name>_<ts>.log <cmd...>` で起動する。
- セッション名は必ず `pcc-` で始める。それ以外の tmux セッションには触れない。
- 状態は `scripts/tmux/status.sh` で確認する。
- CPU だけの分析や評価は `nice -n 19` と `OMP_NUM_THREADS` などのスレッド数の制限をつけて起動する。GPU の学習のデータの読み込みを遅くしないため（2026-12-08: CPU の作業を並べて負荷平均が 30 になり、EXP-0165 の学習が半分の速さに落ちた）。

## 実験管理とドキュメント
- **判断に使う実験は簡易版にしない。** 時間がかかってよいので、ゼロからの適切な学習（全変種で同じ初期値・データ順・予算、主要な比較は複数 seed）で行う。短い学習で判断するなら、長い学習で順位が保たれることを先に確かめる（[ADR-0005](docs/decisions/ADR-0005_proper_training_for_decisions.md)）。
- 学習と評価は wandb の project `POINT-CLOUD` に記録し、run 名には実験 ID を使う。
- 実験は docs/experiments/EXP-XXXX_<slug>.md に記録する（テンプレートは docs/templates/）。目的、設定、コマンド、wandb run、結果、考察を書く。
- 分析は docs/analysis/ANA-XXXX_<slug>.md、設計判断は docs/decisions/ADR-XXXX_<slug>.md、日々の作業は docs/worklog/YYYY-MM-DD.md に書く。
- 生成物は outputs/runs/<EXP-ID>/ に出す（git 管理外）。
- **ユーザーから受け取った文書（研究構想の提案書、検討メモなど）は、参考資料として活用する。** 節を抜かさずに読み、中の事実（実装の有無、数値、文献）は確かめる。そのうえで取捨選択して活かす（取り入れることと意見が違う所を、理由と一緒に docs に書く。2026-12-08、[ANA-0017](docs/analysis/ANA-0017_review_user_documents.md)）。

## Git
- コミットの名義は `yutendo <mayuyuto0714@gmail.com>`（このリポジトリのローカル設定 `git config user.name/user.email`）。マシン全体のグローバル設定は変更しない。
- マイルストーンごとにブランチ `mN/<topic>` を切り、区切りがついたら main に `--no-ff` でマージする。
- こまめにコミットする。秘密情報（HF トークンや wandb キー）は絶対にコミットしない。これらは ~/.cache/huggingface/token と ~/.netrc にある。
- third_party/ の upstream は submodule でバージョンを固定し、直接は改変しない。改変が必要なものは src/pcc/ に移植してから変える。
