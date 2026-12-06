# EXP-0002〜0038: 開発プロトコルでの比較（すべてゼロからの学習）

- 開始: 2026-11-18 / 最終更新: 2026-12-01 16:15
- マイルストーン / ブランチ: M3–M5 / m4/gfa3d
- 設定: `configs/experiments/_dev_base.yaml`（40k）、`_dev100k_base.yaml`（100k）と、実験ごとの `EXP-XXXX_*.yaml`
- wandb: project `POINT-CLOUD`、group `M4-dev-ablation`（100k は `M4-dev-long`）。run 名 = 実験 ID
- 出力: `outputs/runs/EXP-XXXX/`（チェックポイント、検証 CSV `val_final.csv`、config.yaml）
- 方針: 判断に使う実験は、すべてゼロからの適切な学習で行う（[ADR-0005](../decisions/ADR-0005_proper_training_for_decisions.md)）。2026-11-20 の結果を受けた計画の変更は [ADR-0006](../decisions/ADR-0006_geometric_selection_over_feature_similarity.md)。

## 共通設定
| 項目 | 値 |
|---|---|
| 学習データ | SemanticKITTI 00–07, 09, 10（全スキャン）、posQ=4（16 bit）、z 軸のランダム回転 |
| 検証データ | 08 を 10 スキャンおきに使い、先頭 200 枚。posQ = 4 / 16 / 64（16 / 14 / 12 bit） |
| BoE 中心 | 開発用の学習分割から 10 スキャンおきに k-means（K=5）。`outputs/runs/BOE-dev/Centers_5.npy` を全 run で共有 |
| 学習 | 40k ステップ、Adam 5e-4、30k / 37k で ×0.1、AMP、バッチ 1。初期値とデータ順は seed で固定し、全変種でそろえる |
| GFA-3D | bit depth ≥ 11 に挿入、k̄=12（EXP-0036 は 24）、ヘッド 4、メッセージに相対位置を加算。グラフは同じレベルのサイトで共有 |

## 結果（40k、ゼロから、08 の 200 フレーム。2026-12-01 16:15 時点で完了した 53 本）
推定 bpp。Δ は A（EXP-0002、seed 0）との比。BD-rate は同一歪み（posQ 4 / 16 / 64 の bpp 比の幾何平均）。

| 変種 | ID（seed） | posQ4 | posQ16 | posQ64 | BD-rate | wandb |
|---|---|---|---|---|---|---|
| A: ELiC | 0002（0） | 12.043 | 7.145 | 2.927 | ±0 | [53xviw9e](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/53xviw9e) |
| A | 0027（1） | 12.040（−0.03%） | 7.148（+0.04%） | 2.927（−0.02%） | −0.00% | [dmu2lro5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/dmu2lro5) |
| A | 0028（2） | 12.090（+0.39%） | 7.168（+0.32%） | 2.933（+0.18%） | +0.30% | [z4qtl8c1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/z4qtl8c1) |
| B: 直交座標の kNN（距離選別） | 0003（0） | 11.488（−4.61%） | 7.003（−1.99%） | 2.924（−0.12%） | −2.26% | [otctabr5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/otctabr5) |
| B | 0029（1） | 11.486（−4.63%） | 7.008（−1.92%） | 2.924（−0.13%） | −2.24% | [aijogcxd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/aijogcxd) |
| C1: 走査候補 + **cos 選別** + 球面幾何 | 0004（0） | 11.229（−6.76%） | 6.926（−3.07%） | 2.911（−0.55%） | −3.49% | [lqf2iu64](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/lqf2iu64) |
| C1 | 0030（1） | 11.246（−6.62%） | 6.943（−2.83%） | 2.919（−0.29%） | −3.28% | [4g1wotnk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/4g1wotnk) |
| B2: B + 球面幾何 | 0012（0） | 11.110（−7.75%） | 6.906（−3.35%） | 2.909（−0.61%） | −3.95% | [iojyqqco](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/iojyqqco) |
| **C1g: 走査候補 + 距離選別 + 球面幾何** | 0013（0） | 11.006（−8.62%） | 6.898（−3.46%） | 2.911（−0.54%） | −4.27% | [dm1lqjfw](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/dm1lqjfw) |
| C1g + P: 球面 PE の後に C1g（HB-22） | 0023（0） | 10.948（−9.10%） | 6.878（−3.74%） | 2.914（−0.47%） | −4.50% | [wi611ke5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/wi611ke5) |
| C1g（seed 1） | 0037（1） | 11.105（−7.79%） | 6.919（−3.17%） | 2.916（−0.38%） | −3.83% | [4eghsvtl](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/4eghsvtl) |
| C1g + P（seed 1） | 0080（1） | 11.034（−8.38%） | 6.880（−3.71%） | 2.912（−0.54%） | −4.26% | [7e69u116](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/7e69u116) |
| C1g + s2: 子へ渡す特徴にも GFA（HB-18） | 0022（0） | 10.938（−9.18%） | 6.862（−3.96%） | 2.909（−0.61%） | −4.65% | [x14pl9ze](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/x14pl9ze) |
| s2 のみ（HB-18） | 0021（0） | 11.434（−5.06%） | 7.028（−1.64%） | 2.926（−0.06%） | −2.27% | [ywlilj6y](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ywlilj6y) |
| C1g を bit depth 9 から（HB-17） | 0063（0） | 10.980（−8.83%） | 6.864（−3.93%） | 2.883（−1.52%） | −4.81% | [b05tffom](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/b05tffom) |
| C1g、k̄=24 | 0036（0） | 10.951（−9.07%） | 6.843（−4.23%） | 2.902（−0.87%） | −4.78% | [6ikwsttv](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/6ikwsttv) |
| 選ばずに全候補へソフトに重み付け（k̄=64、HB-05） | 0040（0） | 10.904（−9.46%） | 6.842（−4.24%） | 2.901（−0.89%） | −4.93% | [lvnw5f1u](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/lvnw5f1u) |
| 混合選別: 距離と特徴の類似で半分ずつ（HB-03） | 0045（0） | 11.036（−8.36%） | 6.891（−3.55%） | 2.909（−0.63%） | −4.23% | [xydcze33](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/xydcze33) |
| 学習したスコアで選ぶ（attn_topk、HB-04） | 0039（0） | 10.858（−9.84%） | 6.838（−4.29%） | 2.907（−0.69%） | −5.02% | [kk6ko4xu](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/kk6ko4xu) |
| A + 市松模様の符号化順（HB-48） | 0075（0） | 11.890（−1.28%） | 6.974（−2.39%） | 2.833（−3.22%） | −2.30% | [no4hwnba](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/no4hwnba) |
| C1g + 市松模様の符号化順（HB-48） | 0076（0） | 10.815（−10.20%） | 6.682（−6.48%） | 2.803（−4.26%） | −7.01% | [cnqg7vbd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/cnqg7vbd) |
| RENO + C1g（R-C1g、HB-25。R-A 比は −6.06%） | 0043（0） | 11.866（−1.47%） | 7.366（+3.09%） | 3.058（+4.46%） | +2.00% | [99fei01q](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/99fei01q) |
| RENO（R-A、HB-25） | 0041（0） | 13.294（+10.38%） | 7.785（+8.95%） | 3.116（+6.43%） | +8.58% | [fnehl1sp](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/fnehl1sp) |
| C1g を 2 層重ねる（HB-19） | 0048（0） | 10.625（−11.78%） | 6.787（−5.01%） | 2.900（−0.92%） | −6.01% | [98svnx5o](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/98svnx5o) |
| C1（cos 選別）、k̄=24（HB-02） | 0046（0） | 11.029（−8.42%） | 6.869（−3.87%） | 2.906（−0.74%） | −4.40% | [t5jj8sy0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/t5jj8sy0) |
| 似ていない近傍を選ぶ（反コサイン、HB-06） | 0053（0） | 11.356（−5.71%） | 7.008（−1.92%） | 2.916（−0.39%） | −2.70% | [ycgca9ux](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ycgca9ux) |
| **C1g を 2 層 + 市松模様（組み合わせ）** | 0087（0） | **10.491（−12.89%）** | **6.591（−7.75%）** | 2.796（−4.50%） | **−8.44%** | [wbnpng3q](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/wbnpng3q) |
| 学習で選ぶ + 市松模様 + b9 から + s2（組み合わせ） | 0083（0） | 10.631（−11.73%） | 6.598（−7.66%） | **2.772（−5.32%）** | −8.27% | [0ctojhw4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/0ctojhw4) |
| 学習で選ぶ + 市松模様（組み合わせ） | 0081（0） | 10.755（−10.70%） | 6.676（−6.56%） | 2.807（−4.12%） | −7.17% | [toe6k3tu](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/toe6k3tu) |
| C1g + 市松模様（seed 1） | 0082（1） | 10.783（−10.46%） | 6.669（−6.67%） | 2.799（−4.40%） | −7.21% | [epnf5ytn](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/epnf5ytn) |
| ELiC-Large + C1g（ELiC-Large 比 −4.82%） | 0050（0） | 10.155（−15.68%） | 6.510（−8.89%） | 2.820（−3.68%） | — | [jy7anas7](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/jy7anas7) |
| B2（seed 1） | 0038（1） | 11.139（−7.51%） | 6.916（−3.20%） | 2.911（−0.55%） | −3.80% | [godrdw25](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/godrdw25) |
| C1 で粗いレベルは距離選別（HB-07） | 0057（0） | 11.207（−6.94%） | 6.920（−3.15%） | 2.912（−0.53%） | −3.58% | [e2jbv3no](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/e2jbv3no) |
| C1g で粗いレベルはコサイン選別（HB-07） | 0056（0） | 11.029（−8.42%） | 6.891（−3.56%） | 2.908（−0.66%） | −4.27% | [ra4uv6pw](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ra4uv6pw) |
| C1 + P: 球面 PE の後に C1（HB-22） | 0051（0） | 11.141（−7.50%） | 6.882（−3.69%） | 2.910（−0.60%） | −3.97% | [umvxl1qe](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/umvxl1qe) |
| C1g + 相対位置の Fourier 特徴（HB-23） | 0058（0） | 11.026（−8.45%） | 6.891（−3.55%） | 2.911（−0.56%） | −4.24% | [67e45e0t](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/67e45e0t) |
| C1 + 大域格子 64 に別枠（局所 k̄=12 + 似た 4 つ、HB-37） | 0068（0） | 11.323（−5.98%） | 6.982（−2.28%） | 2.922（−0.18%） | −2.85% | [1xhpl20b](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/1xhpl20b) |
| C1g + 場面全体の要約（レベルの特徴の平均、HB-38） | 0069（0） | 10.921（−9.32%） | 6.867（−3.89%） | 2.906（−0.74%） | −4.72% | [u44jtfzi](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/u44jtfzi) |
| C1g + 親の符号量による次数（HB-09） | 0035（0） | 11.009（−8.59%） | 6.906（−3.35%） | 2.913（−0.48%） | −4.20% | [wz9naemt](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/wz9naemt) |
| C1g + 大域格子 64 から似た 4 つ（HB-37b） | 0070（0） | 11.193（−7.06%） | 6.957（−2.64%） | 2.919（−0.28%） | −3.37% | [c6wi8mu5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/c6wi8mu5) |
| C1g の距離で z を 4 倍（異方的な距離、HB-39） | 0071（0） | 10.945（−9.12%） | 6.878（−3.74%） | 2.910（−0.58%） | −4.54% | [fdbmze7m](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/fdbmze7m) |
| **A + 市松模様 + 5³（GFA なし、筋「GLIC 以外の改良」 の重ね合わせ）** | 0106（0） | 11.290（−6.25%） | 6.773（−5.20%） | 2.814（−3.88%） | **−5.12%** | [i0lg3g2u](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/i0lg3g2u) |
| **窓 GFA W1 + 市松模様 + 5³（最良、2026-12-06）** | 0123（0） | **10.202（−15.29%）** | **6.404（−10.37%）** | **2.746（−6.19%）** | **−10.70%** | [ry7l3tsh](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ry7l3tsh) |
| **C1g を 2 層 + 市松模様 + 5³（HB-36 × HB-19 × HB-48）** | 0107（0） | 10.295（−14.52%） | 6.491（−9.16%） | 2.773（−5.25%） | **−9.72%** | [hr665jei](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/hr665jei) |
| **最良の形 + 5³ の seed 1** | 0113（1） | 10.300（−14.47%） | 6.514（−8.83%） | 2.782（−4.96%） | −9.51% | [4auywl9m](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/4auywl9m) |
| A + 市松模様 + 5³（GFA なし）の seed 1 | 0111（1） | 11.267（−6.44%） | 6.749（−5.55%） | 2.803（−4.23%） | −5.41% | [ybgapekm](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ybgapekm) |
| C1g の距離で z を 0.25 倍（HB-39） | 0072（0） | 11.081（−7.99%） | 6.915（−3.22%） | 2.914（−0.47%） | −3.94% | [k2eefb03](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/k2eefb03) |
| **窓 GFA W1: Morton → 走査の 2 層、全候補、RoPE（HB-69）** | 0116（0） | 10.822（−10.14%） | 6.731（−5.80%） | 2.872（−1.90%） | **−6.01%** | [it2cvdde](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/it2cvdde) |
| 窓 GFA W2: W1 + 上位 32 を選ぶ（どこ） | 0117（0） | 10.843（−9.97%） | 6.751（−5.51%） | 2.881（−1.57%） | −5.74% | [fgqgm6gr](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/fgqgm6gr) |
| 窓 GFA W3: W2 + 特徴の差で窓の予算を配る（何点） | 0118（0） | 10.853（−9.88%） | 6.755（−5.46%） | 2.881（−1.59%） | −5.71% | [5es1ez8x](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/5es1ez8x) |
| 窓 GFA W1 + 2 次のモーメント（HB-70） | 0119（0） | 10.795（−10.37%） | 6.712（−6.06%） | 2.869（−1.99%） | −6.20% | [rafkkgpp](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/rafkkgpp) |
| 窓 GFA W1 を、選ぶ数をランダムにして学習（Oracle 用、評価は全部の鍵） | 0120（0） | 11.026（−8.45%） | 6.807（−4.73%） | 2.885（−1.43%） | −4.92% | [dae977zo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/dae977zo) |
| **窓 GFA: Morton の窓 × 2（W1 の対照）** | 0121（0） | 10.712（−11.06%） | 6.721（−5.94%） | 2.866（−2.11%） | **−6.44%** | [ya43r3xd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ya43r3xd) |
| 窓 GFA: 走査の窓 × 2（W1 の対照） | 0122（0） | 11.510（−4.43%） | 6.908（−3.32%） | 2.888（−1.36%） | −3.04% | [vfuhmgch](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/vfuhmgch) |
| 窓 GFA W0: Morton の窓 1 層 | 0115（0） | 10.970（−8.91%） | 6.789（−4.99%） | 2.878（−1.67%） | −5.24% | [fwllysts](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/fwllysts) |
| 窓 GFA W1 + 特徴と相対位置の積（HB-77） | 0124（0） | 10.879（−9.67%） | 6.728（−5.83%） | 2.866（−2.08%） | −5.91% | [l8a2v4s8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/l8a2v4s8) |
| C1g + 球面の多周波 RoPE（HB-47） | 0077（0） | 10.782（−10.48%） | 6.822（−4.52%） | 2.900（−0.92%） | −5.39% | [eexcdcwz](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/eexcdcwz) |
| C1g の文脈モジュールだけ学習率 3 倍（HB-30） | 0059（0） | 10.798（−10.34%） | 6.842（−4.24%） | 2.908（−0.65%） | −5.16% | [wdt3295e](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/wdt3295e) |
| C1g を全レベル（b ≥ 3）に（HB-16） | 0047（0） | 10.947（−9.11%） | 6.845（−4.19%） | 2.873（−1.87%） | −5.10% | [jjwek0da](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/jjwek0da) |
| C1g を球面座標の距離で選ぶ（HB-40） | 0073（0） | 10.988（−8.76%） | 6.894（−3.51%） | 2.910（−0.59%） | −4.35% | [um4utss0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/um4utss0) |
| GLIC に忠実な形 + 位置メッセージ（HB-35） | 0066（0） | 11.423（−5.15%） | 6.968（−2.47%） | 2.911（−0.57%） | −2.75% | [r987rlgn](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/r987rlgn) |
| ELiC-Large（D=64、HB-21） | 0049（0） | 11.308（−6.11%） | 6.753（−5.48%） | 2.831（−3.28%） | −4.97% | [9c7pqvde](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/9c7pqvde) |
| ELiC を 5³ の畳み込みで（HB-36） | 0067（0） | 11.358（−5.69%） | 6.884（−3.66%） | 2.887（−1.39%） | −3.60% | [69xbhb8p](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/69xbhb8p) |
| A を複数レートで学習（HB-46） | 0078（0） | 12.261（+1.81%） | 7.204（+0.82%） | 2.916（−0.37%） | +0.75% | [ku7bw99k](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ku7bw99k) |
| RENO + B2（R-B2、R-A 比 −6.04%） | 0042（0） | 11.885（−1.31%） | 7.360（+3.01%） | 3.057（+4.44%） | — | [xfn3sezb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/xfn3sezb) |
| RENO + C1（R-C1、R-A 比 −5.07%） | 0044（0） | 12.212（+1.40%） | 7.399（+3.55%） | 3.053（+4.30%） | — | [o31tu9yc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/o31tu9yc) |
| C2: C1 + GLIC の適応次数 | 0005（0） | 11.260（−6.50%） | 6.941（−2.86%） | 2.913（−0.49%） | −3.32% | [vmcczk00](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/vmcczk00) |
| C3: C1 + 親の符号量による次数 | 0006（0） | 11.267（−6.45%） | 6.943（−2.83%） | 2.914（−0.46%） | −3.28% | [ojehy089](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/ojehy089) |
| D: C1 + 距離比例の次数 | 0007（0） | 11.259（−6.51%） | 6.928（−3.03%） | 2.911（−0.57%） | −3.40% | [7v69grv3](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/7v69grv3) |
| C1-b9: C1 を bit depth 9 から（HB-17） | 0014（0） | 11.222（−6.82%） | 6.900（−3.42%） | 2.885（−1.44%） | −3.92% | [b6s9mnfo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/b6s9mnfo) |
| GLIC に忠実な版（s0: 局所 GN、s1: 大域 GS 256、cos、特徴の次数、直交座標の CPB のみ、位置メッセージなし） | 0019（0） | 11.846（−1.64%） | 7.086（−0.82%） | 2.927（−0.01%） | −0.83% | [mh2g8cdi](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/mh2g8cdi) |
| C1 + 大域格子 64（cos 選別、k̄=12 の枠を局所と共有） | 0020（0） | 11.315（−6.05%） | 6.966（−2.50%） | 2.921（−0.20%） | −2.95% | [c5xajqaq](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/c5xajqaq) |
| P: 球面 PE のみ（グラフなし） | 0008（0） | 11.923（−1.00%） | 7.103（−0.59%） | 2.931（+0.12%） | −0.49% | [o7i8ltwo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/o7i8ltwo) |

再現コマンド:
```bash
python scripts/analysis/compare_runs.py --ref EXP-0002 --runs EXP-0027 EXP-0028 EXP-0003 EXP-0029 EXP-0004 EXP-0030 EXP-0012 EXP-0013 EXP-0005 EXP-0006 EXP-0007 EXP-0008 EXP-0014 EXP-0019 EXP-0020 EXP-0023 EXP-0037 EXP-0080 EXP-0022 EXP-0021 EXP-0063 EXP-0036 EXP-0040 EXP-0045 EXP-0039 EXP-0075 EXP-0076 EXP-0043 --csv val_final.csv
python scripts/analysis/compare_runs.py --ref EXP-0031 --runs EXP-0052 --csv val_final.csv   # 100k
```

### 100k（ゼロから、同じ検証。HB-31 / ADR-0005 の確認）
| 変種 | ID | posQ4 | posQ16 | posQ64 | BD-rate vs A 100k | wandb |
|---|---|---|---|---|---|---|
| A 100k | 0031 | 11.787 | 7.013 | 2.895 | ±0 | [mgw7j6zq](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/mgw7j6zq) |
| B 100k | 0032 | 11.122（−5.64%） | 6.857（−2.23%） | 2.890（−0.19%） | −2.71% | [xcj4fzd5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/xcj4fzd5) |
| C1g 100k | 0052 | 10.560（−10.41%） | 6.739（−3.91%） | 2.879（−0.55%） | **−5.05%** | [hnqtwn85](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/hnqtwn85) |
| C1 100k | 0033 | 10.925（−7.32%） | 6.774（−3.41%） | 2.878（−0.60%） | −3.82% | [i8ww2z7f](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/POINT-CLOUD/runs/i8ww2z7f) |

- A は 100k で 40k より 1.7% 良くなる（40k の A は、100k の A に対して +1.72%）。
- C1 の 100k（EXP-0033）は −3.82%（40k では 2 seed の平均 −3.39%）。C1g（−5.05%）との差は、40k の 0.66 ポイントから 100k で 1.23 ポイントに広がった。**長く学習しても、コサイン選別は距離選別に追いつかなかった**（HB-01、この条件で）。3 組とも、40k での順位（C1g > C1 > B）が 100k でも保たれた。
- C1g の改善は、40k の −4.05%（2 seed の平均）から、100k で −5.05% に広がった。**40k での順位は 100k でも保たれ、差は大きくなった**（この 1 組での確認）。

### seed によるばらつき
- A の 3 seed の幅: posQ4 で 0.39%、BD-rate で 0.30%。
- B（2 seed）と C1（2 seed）の BD-rate の差は 0.02 と 0.21 ポイント。
- **0.4 ポイントを超える BD-rate の差は、seed のばらつきより大きい**と見てよい。
- 2026-11-24 追記: C1g（2 seed）は −4.27% / −3.83% で差 0.44 ポイント。C1g + P（2 seed）は −4.50% / −4.26% で差 0.24 ポイント。
  - **目安を改める: 0.5 ポイントを超える差を、seed のばらつきより大きいと見る**（C1g の 2 seed の差を超えるもの）。
- 2026-11-28 追記: C1g + 市松模様（2 seed）は −7.01% / −7.21%（差 0.20）、B2（2 seed）は −3.95% / −3.80%（差 0.15）。

### レベル別のビット（posQ4、1 点あたり bit、A 比）
| bit depth | A | B | C1 | B2 | C1g | P | C1g + P |
|---|---|---|---|---|---|---|---|
| 12（64 mm） | 1.973 | −2.2% | −3.2% | −3.3% | −3.2% | −0.9% | −3.7% |
| 13（32 mm） | 2.252 | −4.0% | −6.0% | −6.7% | −7.2% | −1.2% | −7.7% |
| 14（16 mm） | 2.358 | −6.9% | −10.3% | −11.7% | −13.1% | −1.6% | **−14.0%** |
| 15（8 mm） | 2.543 | −9.8% | −13.9% | −16.5% | −18.9% | −1.4% | **−19.5%** |

### レベル別のビット（新しい仕組み、posQ4、A 比）
| bit depth | C1g | A + 市松模様 | C1g + 市松模様 | 学習で選ぶ | ソフト重み | C1g を b9 から |
|---|---|---|---|---|---|---|
| 04〜08 | −0.5〜−1.6% | −3.2〜−4.7% | −3.7〜−6.2% | −0.8〜−2.6% | −0.9〜−4.0% | −0.3〜−1.4% |
| 09 | −0.3% | −3.0% | −3.2% | −0.5% | −0.6% | −0.8% |
| 10 | −0.1% | −3.2% | −3.4% | −0.0% | −0.0% | −1.5% |
| 11 | −1.3% | −3.0% | −4.9% | −1.5% | −1.8% | −2.4% |
| 12 | −3.2% | −2.6% | −6.6% | −4.1% | −4.2% | −3.6% |
| 13 | −7.2% | −1.3% | −9.3% | −8.9% | −8.5% | −7.1% |
| 14 | −13.1% | +0.1% | −13.5% | −15.1% | −14.5% | −12.9% |
| 15 | −18.9% | +0.5% | −17.7% | −20.6% | −19.4% | −18.8% |

- b04〜b08 は 1 点あたりのビットがもともと小さい（合計で約 0.25 bit）ので、割合が大きくても全体への効きは小さい。

## 考察
- **2026-12-06 夜: 研究の軸を移した（[ADR-0011](../decisions/ADR-0011_graph_as_compression_principle.md)）。** この表は、フェーズ 1（GLIC の移植）の記録として残す。フェーズ 2 の基準は 0123 / 0126 / 0135（強い土台 ＋ W1）。
  - C1g を全レベル（b ≥ 3）に適用した EXP-0047（HB-16）: −5.10%。b ≥ 11 だけの C1g（−4.27% / −3.83%）より約 1 ポイント良い（1 seed）。粗いレベル（b08〜b10 で −1.5〜−1.9%）だけでなく、細かいレベルも良くなった（b15 −19.1% 対 −16.9%）。粗いレベルの特徴が子に伝わるため、と読む。
  - 0074（エントロピーで次数を配る）は実行中に止めた（3,500 step）。0034、0079、0127、0128、0129 は延期の目印を置いた（GLIC 寄り、または窓 GFA そのものの改良）。
- **2026-12-06 の結果（12/4 夕方〜12/6 朝に終わったもの）。**
  - **窓 GFA W1 を強い土台（市松模様 ＋ 5³）に載せた EXP-0123: −10.70%。最良を更新**（C1g × 2 版の 0107 / 0113 は −9.73% / −9.51%、1 seed 対 2 seed）。b11〜b14 で C1g × 2 版より良く（b12 −11.9% 対 −9.9%）、最も細かい b15 は並ぶ（−24.7% 対 −24.9%）。dev の土台で見えた「最も細かいレベルの負け」は、5³ の畳み込みの上では消えた。畳み込みが近い幾何を、窓 GFA が広い文脈を受け持つ、と読む。seed の確認（EXP-0126）を予約。
  - **Morton の窓 × 2（EXP-0121）: −6.44%。W1（Morton → 走査、−6.01%）と C1g × 2（−6.01%）を上回る。** 細かいレベルが良くなった（b15 −21.0% 対 W1 −18.3%）。**走査の窓 × 2（EXP-0122）は −3.04% と大きく悪い**（b15 −6.2%）。走査順の窓は、2 層目としても単独でも、Morton の窓に及ばない（この形で）。Morton × 2 の強い土台版（EXP-0125）と、ずらした Morton（EXP-0127）を予約。
  - 窓 GFA W0（Morton の窓 1 層、EXP-0115）: −5.24%。1 層どうしでは C1g（−4.27% / −3.83%）を約 1.2 ポイント上回る。
  - W1 ＋ 特徴と相対位置の積（EXP-0124、HB-77）: −5.91%。良くならず、b15 はかえって悪い（−16.8% 対 −18.3%）。
  - 延期していた C1g の変種: RoPE（EXP-0077）−5.39%、文脈モジュールだけ学習率 3 倍（EXP-0059）−5.16% は、C1g より約 1.1〜1.3 ポイント良い（1 seed）。球面座標の距離（EXP-0073）−4.35% は差なし、GLIC に忠実な形 ＋ 位置メッセージ（EXP-0066）−2.75% は下回った。学習率 3 倍は窓 GFA でも確かめる（EXP-0128）。公平な比較のため、C1g × 2 ＋ RoPE の強い土台版（EXP-0129）も予約。
  - GPU: 12/5 7:05 と 13:05 に 2 つのキューが空になり、12/6 13:17 まで 2 枠が空いていた（キューの補充が遅れた）。
- **2026-12-04 の結果。**
  - 窓 GFA W3（EXP-0118、W2 ＋ 特徴の差で窓の予算を配る）: −5.71%。W2（−5.74%）と同じ。レベル別も W2 とほぼ同じ。
    - 学習済みのモデルで配り方を測ると、ほぼ一様だった。どの層・レベルでも、9 割の点が 19〜50 個（平均 32、変動係数 0.24〜0.30）、64 個以上は 1% 未満、1 個以下は 0%（[EXP-0115〜0118](EXP-0115-0118_dev_window_gfa.md)）。この形の「何点」は、ほとんど上位 32 と同じ働きしかしていない。
    - 粗い Oracle（ANA-0006）で、点ごとの次数に大きな伸びしろが見えなかったのと同じ向き。正式版は EXP-0120 で測る。
  - 窓 GFA W1 ＋ 2 次のモーメント（EXP-0119、HB-70）: −6.20%。W1（−6.01%）より 0.19 ポイント良い（seed の幅の範囲）。どのレベルも少しずつ良くなったが、最も細かいレベルの C1g × 2 との差は埋まらない（b14 −14.5% 対 −17.8%、b15 −18.6% 対 −25.2%）。→ 値に「どの近傍がどの方向にあるか」を入れる EXP-0124（HB-77）を q1c の先頭に入れた。
  - 選ぶ数をランダムにして学習した W1（EXP-0120）: 全部の鍵で評価すると −4.92%（W1 より 1.1 ポイント悪い）。Oracle の先生として使う（[ANA-0007](../analysis/ANA-0007_oracle_degree_formal.md)）。
- **2026-12-03 の結果。**
  - **窓 GFA W1（EXP-0116、HB-69）: −6.01%。C1g × 2（EXP-0048、−6.01%）と同じ**（1 seed）。推論は ELiC の 1.34 倍（C1g × 2 は 1.99 倍、ANA-0005）。学習は、ほかの学習と同時に走らせて 0.83 対 0.56 it/s。
    - レベル別（posQ4）では分かれ方が違う。粗い〜中くらいのレベルは W1 が良い（b11 −3.7% 対 −2.2%、b12 −6.9% 対 −5.0%）。最も細かいレベルは C1g × 2 が良い（b14 −14.3% 対 −17.8%、b15 −18.3% 対 −25.2%）。
    - 128 個の候補で広く見る利点と、位置の入れ方（RoPE と座標の平均）が辺ごとの MLP より粗い損が、打ち消し合っていると読む。最も細かいレベルの孤立したノードは、近傍の正確な相対位置が要る。
  - 窓 GFA W2（EXP-0117、上位 32 を選ぶ）: −5.74%。W1 より 0.27 ポイント悪い（seed の幅の範囲）。硬く選んでも良くならない。全候補へのソフトな重み付け（−4.93%）が学習で選ぶ形（−5.02%）と並んだのと同じ向き。
  - 最良の形 + 5³ の seed 1（EXP-0113）: −9.51%（seed 0 は −9.72%、平均 −9.62%）。GFA なしの強い土台の seed 1（EXP-0111）: −5.41%（平均 −5.27%）。強い土台の上の GFA の効きは −4.86% / −4.33%（seed 0 / 1）で、再現した。
  - C1g の距離で z を 0.25 倍（HB-39、EXP-0072）: −3.94%。4 倍（−4.54%）と合わせ、z の重みはどちら向きにも差なし（この条件で）。
- **2026-12-02 の結果。**
  - C1g の距離で z を 4 倍（HB-39、EXP-0071）: −4.54%。同じ seed の C1g（EXP-0013、−4.27%）比で −0.29%、2 seed の平均（−4.05%）とは 0.49 ポイント。seed のばらつきの範囲で、差はない。z を 0.25 倍にする EXP-0072 は学習中（20k の途中の検証で C1g と差なし）。
  - 最良の形 + 5³ の seed の確認（EXP-0113）は、20k の途中の検証で EXP-0107 の同じ時点より +0.65%（posQ4 / 16 / 64 で +0.16 / +0.66 / +1.14%）。途中の検証は 50 フレームなので、最終の 200 フレームで判断する。
  - **最良の形 + 5³（EXP-0107）: −9.72%**（posQ4 / 16 / 64 で −14.52% / −9.16% / −5.25%）。今の最良。1 seed で、seed の確認（EXP-0113）は実行中。
    - 最良の形（EXP-0087、−8.44%）比で −1.40%（posQ4 / 16 / 64 で −1.88% / −1.53% / −0.79%）。5³ の効き（A 比 −3.60%）より小さいが、上乗せにはなる。
    - **GFA なしの強い土台（EXP-0106: A + 市松模様 + 5³、−5.12%）比で −4.86%**（posQ4 / 16 / 64 で −8.82% / −4.17% / −1.44%）。GLIC によらない改善を入れても、GFA の効きは消えない。GFA を足した分は、A に足した場合（C1g 2 層 + 市松模様、EXP-0087 は A + 市松模様 比で約 −6.3%）より小さいので、一部は重なっている。
- **2026-12-01 の結果。**
  - C1g + 大域格子 64 から似た 4 つ（HB-37b、EXP-0070）: −3.37%。C1g より 0.7〜0.9 ポイント悪い。**GLIC 型の大域の候補は、試した 3 つの形（EXP-0020、0068、0070）のどれでも下回った**（この条件で）。
  - 最良の形 + 5³（EXP-0107）は、2026-12-02 の結果を参照。
  - **GLIC によらない 2 つの改善は、ほぼ足し合わさる**: A + 市松模様 + 5³（EXP-0106、GFA なし）は −5.12%（市松模様だけ −2.30%、5³ だけ −3.60%）。posQ64 で −3.88% と、低レートに強い。GFA なしで C1g（−4.05%）を上回る土台になった。最良の形に 5³ を足す組み合わせ（EXP-0107）は学習中。
  - C1g + 場面全体の要約（HB-38、EXP-0069）: −4.72%。C1g（seed 0 は −4.27%、平均 −4.05%）より 0.45〜0.67 ポイント良い。seed のばらつきの目安（0.5 ポイント）の境目。
  - C1 + 大域格子 64 の別枠（HB-37、EXP-0068）: −2.85%。C1（−3.49%）より悪い。予算を局所と分け合った EXP-0020（−2.95%）と同じ向きで、この条件では、GLIC 型の大域の候補は下回った。
  - C1g + 親の符号量による次数（HB-09、EXP-0035）: −4.20%。C1g と差なし。
- **2026-11-30 の結果。**
  - C1g + 相対位置の Fourier 特徴（HB-23、EXP-0058）: −4.24%。C1g（−4.27%）と差なし。相対位置は、すでに球面幾何と直交座標の差で十分に表されているのかもしれない。
  - C1 の 100k（EXP-0033）: A 100k 比 −3.82%。C1g 100k（−5.05%）との差は広がった（上の 100k の節）。
- **2026-11-29 の結果。**
  - 粗いレベル（bit depth < 13）だけコサイン選別にした C1g（HB-07、EXP-0056）: −4.27%。C1g（seed 0 は −4.27%、2 seed の平均 −4.05%）と差なし。C1 で逆向き（粗いレベルを距離選別、EXP-0057）にしたときも差なしだった。この条件では、粗いレベルの選び方は効きに出ない（粗いレベルのビットはもともと小さい）。
  - C1 + 球面 PE（HB-22、EXP-0051）: −3.97%。C1 比 −0.49%（C1g + P は C1g 比 −0.23%）。コサイン選別の方が、絶対角を足したときの伸びがやや大きいが、seed のばらつき（0.5 ポイント）の範囲。
- **2026-11-28 の結果。**
  - C1g + 市松模様の seed 1（EXP-0082）は −7.21%。2 seed の平均は −7.11%、差は 0.20 ポイントで安定。
  - **大きいモデル（D=64）でも GFA が効く**（HB-21）: ELiC-Large + C1g（EXP-0050）は ELiC-Large 比 −4.82%（D=32 での C1g は −4.05%）。
  - 100k（HB-31）: B も 100k で A 比 −2.71%（40k では平均 −2.25%）。C1g の 100k（−5.05%）との順位は保たれた。
- **2026-11-27 の結果。**
  - **最良は C1g を 2 層 + 市松模様（EXP-0087）の −8.44%**（1 seed）。2 層（−6.01%）と市松模様（C1g に足して −7.01%）を足し合わせた形。学習で選ぶ + 市松模様 + b9 から + s2（EXP-0083）は −8.27% で、低レート（posQ64）では最良の −5.32%。
  - 学習で選ぶ + 市松模様（EXP-0081）は −7.17%。市松模様がない場合（学習で選ぶ −5.02% 対 C1g −4.05%）ほどは、選び方の差が出なかった。
  - 粗いレベルを距離選別にした C1（HB-07、EXP-0057）: −3.58%。C1（−3.49%）と差なし。
  - 筋「GLIC 以外の改良」: ELiC-Large（EXP-0049）は −4.97%（論文の ELiC 比 −5.7% と整合）。5³ の ELiC（HB-36、EXP-0067）は −3.60%（posQ64 で −1.39%。受容野を広げると低レートに効く）。A を複数レートで学習（HB-46、EXP-0078）は +0.75%（この条件では下回った）。
  - **RENO でも傾向は同じ**（R-A 比）: R-C1g −6.06%、R-B2 −6.04%、R-C1（コサイン選別）−5.07%。距離選別がコサイン選別を上回る。RENO では走査候補（C1g）と球面幾何だけ（B2）の差はなかった。
  - **nuScenes（32 ビーム）でも C1g が効く**: nuScenes の A（EXP-0064）比で −6.40%（EXP-0065、KITTI では −4.05%）。疎なセンサほど走査を意識した設計が効く、という仮説（HB-32）を支持する。
- **2026-11-25 の結果。**
  - **C1g を 2 層重ねる（HB-19、EXP-0048）: −6.01%。** C1g の平均（−4.05%）より約 2 ポイント良い。深くすると効く。市松模様との組み合わせ（EXP-0087）を筋「集約の改良」 の 2 番目に入れた。
  - **RENO でも GFA が効く（HB-25）。** R-C1g（EXP-0043）は R-A（EXP-0041）比で −6.06%。ELiC での C1g（−4.05%）より大きい。RENO そのものは ELiC より 8.6% 弱いベース。
  - C1（コサイン選別）の k̄=24（HB-02、EXP-0046）: −4.40%。C1 の平均（−3.39%）より約 1 ポイント良い。コサイン選別でも、近傍を増やすと良くなる。
  - 似ていない近傍を選ぶ（HB-06、EXP-0053）: −2.70%。この条件では、コサイン選別（C1）も距離選別（C1g）も下回った。「似た近傍は冗長」という仮説は、この形では支持されなかった（その条件での結果。閉じない）。
- **2026-11-24: 3 日分の結果（40k が 12 本、100k が 2 本）。**
- **市松模様の符号化順（HB-48、ELiCv2 の工夫）が、グラフ文脈と補い合う。** C1g + 市松模様で −7.01%（1 seed）。C1g（2 seed の平均 −4.05%）より約 3 ポイント良い。A に入れただけでは −2.30%。
  - 効くレベルが違う。市松模様は粗い〜中くらいのレベル（b04〜b12）、グラフ文脈は最も細かいレベル（b13〜b15）。足し算（−6.35%）より大きい。
  - seed の複製（EXP-0082）と、学習で選ぶ形との組み合わせ（EXP-0081、0083）を q12 の先頭に入れた。
- **GLIC の「どこを見るか」は、選び方を学習させると距離選別を上回った（HB-04）。** attn_topk（候補を、モジュール自身の attention のスコアで順位づけし、上位 12 を使う）で −5.02%。C1g の平均より約 1 ポイント良い（C1g の 2 seed の差 0.44 の 2 倍以上）。
  - 改善は最も細かいレベル（b13〜b15 で −8.9 / −15.1 / −20.6%。C1g は −7.2 / −13.1 / −18.9%）。
  - 生の特徴のコサインで選ぶ形（C1、−3.49% / −3.28%）は距離選別を下回ったが、学習したスコアで選ぶ形は上回った。GLIC の内容適応は、選び方の形を変えれば LiDAR でも効く。
  - 近い結果: 選ばずに全候補へソフトに重み付けする形（HB-05）が −4.93%。混合選別（HB-03）は −4.23% で、C1g と同程度。
  - 注: グラフはレベルごとに共有しているので、s0 の学習スコアで選んだ近傍を s1 も使っている。site ごとに選ぶ形は未検証。
- **粗いレベルから入れる（HB-17 × C1g、EXP-0063）**: −4.81%。posQ64 で −1.52%（C1-b9 の −1.44% と並ぶ）。b10〜b12 が改善した。C1 で見た傾向が C1g でも成り立った。
- **近傍を増やす（C1g、k̄=24、EXP-0036）**: −4.78%。距離選別でも、12 本より 24 本の方が良い。
- **変換寄りの位置（HB-18）**: s2 だけ（EXP-0021）は −2.27% で、s0 / s1 の C1g より弱い。s0 / s1 に足すと（EXP-0022）−4.65% で、C1g の平均より約 0.6 ポイント良い。
- **C1g + P の seed 1（EXP-0080）**: −4.26%。2 seed の平均は −4.38% で、C1g の平均（−4.05%）より 0.33 ポイント良いが、seed のばらつきの範囲。P の上乗せは小さい。
- **100k（HB-31）**: 上の表。順位は保たれ、C1g の改善は −5.05% に広がった。
- **RENO（HB-25）**: R-C1g は ELiC の A より +2.0%。RENO は ELiC より弱いベースなので、R-A（EXP-0041）と比べて判断する（q12 に移した）。
- **EXP-0023（C1g + 球面 PE、HB-22）**: BD-rate −4.50%。この条件では C1g（−4.27%）をわずかに上回った。ただし差は 0.23 ポイントで、seed の幅（約 0.2〜0.3）の範囲にある。まだ判断はできない。
  - 改善は細かいレベルと高レートに出ている。b14 / b15 で C1g より −0.9 / −0.6 ポイント、posQ4 で −9.10%（C1g は −8.62%）。posQ64 は −0.47% で、C1g（−0.54%）と変わらない。
  - P だけ（EXP-0008）では −0.49%。効果が足し算なら約 −4.7% になるはずなので、絶対角と近傍の情報は一部だけ補い合っている。
  - 判断のために、C1g と C1g + P の seed 1（EXP-0037、EXP-0080）を q8 の先頭に入れた。C1g は多くの変種の比較の相手なので、その seed の幅を早く知る意味もある。
- **EXP-0020（C1 + 大域格子 64、HB-13）**: BD-rate −2.95%。この条件では C1（−3.49% / −3.28%）をやや下回った（差は seed の幅より大きい）。
  - 大域の候補が k̄=12 の枠を局所の近傍と取り合い、細かいレベル（b13〜b15）の改善が少し減った。
  - 大域の情報そのものが無駄かどうかは、まだわからない。次の 2 つで確かめる。
    - 大域の候補に別枠を与える（HB-37）
    - 場面全体を要約した特徴を足す（HB-38）
- **EXP-0019（GLIC に忠実な版、HB-14）**: BD-rate −0.83%。この条件では C1g（−4.27%）や C1（−3.49%）を大きく下回った。改善は細かいレベル（b13〜b15 で −1.6〜−3.2%）にだけある。
  - 画像向けの GLIC の設計に欠けていて、点群で効いていたものが 2 つある。
    - 位置メッセージ（近傍が**どこに**あるかを伝える項）。画像では位置が格子に暗黙に含まれるが、点群では明示が要る。
    - s1 での局所の文脈（s1 が大域の格子だけを見る）。
  - これらを足した版（EXP-0066、HB-35）で、GLIC の構造そのものの効きと、幾何の情報の不足を切り分ける。見切らない。
- **EXP-0014（C1 を bit depth 9 から、HB-17）**: BD-rate −3.92%。bit depth 11 からの C1（−3.49% / −3.28%、2 seed）より約 0.5 ポイント良い。seed の幅（約 0.2〜0.3）を超えている。
  - 効いたのは低レート側。posQ64（12 bit）で −1.44%。これまでのどの変種よりも良い（C1 は −0.55% / −0.29%、C1g は −0.54%）。
  - レベル別に見ると、これまで改善がほぼ 0 だった b09 / b10 で −1.0% / −1.4%。粗いレベルでもグラフ文脈が効く。
  - 「粗いレベルは 3³ の畳み込みで足りる」という予想は、この条件では外れた。C1g を全レベルに入れる EXP-0047 と、低い bit depth から始める組み合わせを確かめたい。
1. **H1（グラフで受容野を広げる）は効く。** 素の kNN（B）で BD-rate −2.25%（16 bit で −4.6%）。2 つの seed でほぼ同じ値（差 0.02 ポイント）。
2. **H2 の分解で、効いている要素が分かった。**
   - **球面の相対幾何**（Δr、Δaz·r、Δel·r を辺の特徴に入れる）が大きい。B → B2 で −2.25% → −3.95%。
   - **走査候補**（隣接リング）も上乗せになる。B2 → C1g で −3.95% → −4.27%。16 bit では −7.75% → −8.62%。
     - 2026-12-02 追記: C1g が選ぶ 12 個のうち、走査候補から来るのは 1 割（8 mm のレベル）。C1g は実質、精度の良い近似 kNN になっている（厳密な 12-NN の再現率 75% → 81%）。この差は、隣接リングの情報と、kNN の近似が良くなった効果とを区別できない（[作業記録](../worklog/2026-12-02.md)）。走査候補を距離によらず使える選び方（学習で選ぶ形、ソフトな重み付け）の方が良かったことと合う。
   - **この条件では、GLIC 由来のコサイン選別は距離選別を下回った。** 同じ候補で C1g −4.27%、C1 −3.4%（差 0.8 ポイント、seed のばらつきの 2 倍以上）。
     - ただし 40k、k̄=12、s0 / s1 という 1 つの条件での結果で、見切りではない。100k、近傍の数、混ぜ方、挿入位置を変えて検証を続ける（[仮説バンク](../research/07_hypothesis_bank.md)）。
3. **H3（適応次数）は、コサイン選別の上では、この条件では差が出なかった。** GLIC の特徴 RMS（C2）、親の符号量（C3）、距離比例（D）のいずれも C1 と差がない（±0.1 ポイント）。距離選別の上での検証は EXP-0034 / 0035。
4. **H7: 絶対角だけ（P）では効果が小さい**（−0.49%）。利得の大半は近傍（グラフ）から来ている。
5. **利得は最も細かいレベルに集中している**（C1g で bit depth 15 は −18.9%）。ANA-0003 の予測（孤立した細かいノードが総ビットの約 40%）と整合する。12 bit（posQ64）ではまだ小さい（−0.5% 前後）。
6. **GLIC のアイデアへの含意。**
   - 「グラフで、どこを見るかを広げる」は効く。ただし LiDAR では、効いているのは**幾何で決めた近傍と、走査構造を意識した相対幾何**である。
   - GLIC の「特徴が似ている近傍を選ぶ」「複雑さで次数を変える」は、そのまま移しても効かなかった。
   - 機構の仮説: 占有の予測で効くのは、幾何的に近い点がどこにあるかという情報。特徴が似た点は冗長で、新しい情報が少ない。
   - 内容適応を生かすなら、幾何と特徴を合わせて学習で選ぶ方向が次の候補になる（未着手）。

## 実行中・予約中（2026-12-06 22:25 更新。GPU の 3 枠はすべてフェーズ 2。研究の軸を移した: [ADR-0011](../decisions/ADR-0011_graph_as_compression_principle.md)。その前は [ADR-0010](../decisions/ADR-0010_lanes_how_where_what.md)）
- 最良の形 + 5³（EXP-0107）が途中の検証で最良を上回っているので、結果の前に seed の確認（EXP-0113）を筋「GLIC 以外の改良」 の先頭に入れた（0111 は延期の印、qC4 が拾う）。
- 筋「モデルの改良」: α 128 の学習で選ぶ形（EXP-0114、学習済みの T-A から）を、HB-67 の 3 本の後に入れた（0095 / 0096 は延期の印、qB6 が拾う）。
- 3 本が同時に走ると、1 本あたりの速さは約 0.7 it/s（1 本だけなら 1.5 it/s。合計の処理量は 3 本のほうが多い）。40k step に約 15 時間かかる。終了時刻はこの速さで見積もった。
- 19:47: q1b が qA3（W0 まで）を待つと、0120 が終わる 12/4 の朝から夕方まで 1 枠が空く。そこで q1b は q3a を待って対照の 0121 → 0122 を回し、延期分は q1c が qA3 の後に回すようにした（qA3 の一覧にも延期分が残っているので、延期の印は qA3 が終わってから消す）。

| キュー（待つ相手） | 順番 |
|---|---|
| qA2（完了） | 0071（−4.54%）→ 0072（−3.94%）。0073 以降は延期の印を置き、qA3 に回した |
| qA3（完了） | 0116（W1、−6.01%）→ 0117（W2、−5.74%）→ 0118（W3、−5.71%）→ 0115（W0、−5.24%） |
| q1a（完了） | 0119（W1 ＋ 2 次のモーメント、−6.20%）→ 0123（W1 ＋ 市松模様 ＋ 5³、**−10.70%**）（[EXP-0119〜0123](EXP-0119-0123_dev_window_gfa_followups.md)） |
| q3a（完了） | 0120（Oracle 用の W1: 選ぶ数をランダムに学習、−4.92%）。Oracle は [ANA-0007](../analysis/ANA-0007_oracle_degree_formal.md) |
| q1b（完了） | 0121（Morton × 2、−6.44%）→ 0122（走査 × 2、−3.04%） |
| q1c（完了） | 0124（−5.91%）→ 延期分: 0077（−5.39%）→ 0073（−4.35%）→ 0066（−2.75%）→ 0059（−5.16%）→ 0047（−5.10%）→ 0074（12/6 20:46 に中断、ADR-0011）。0034、0079 は延期 |
| q1d（12/6 22:21 に一時停止） | 0125（Morton × 2 ＋ 市松模様 ＋ 5³）は step 16,100 で一時停止（step 15,000 から再開できる）。0127（Morton → ずらした Morton）は延期（ADR-0011）（[EXP-0124〜0129](EXP-0124-0129_dev_window_gfa_next.md)） |
| q1e（12/6 22:21 に一時停止） | 0126（0123 の seed 1）は step 15,900 で一時停止（step 15,000 から再開できる）。0128（Morton × 2 ＋ 文脈の学習率 3 倍）は延期（ADR-0011） |
| q1f（完了） | 0129（C1g × 2 ＋ RoPE ＋ 市松模様 ＋ 5³）は延期（ADR-0011） |
| **qf1（筋 F、12/6 21:56 から）** | **0130**（ノードの群で段を分ける、Morton 順の交互）→ 0135（0123 の seed 2）（[EXP-0130〜0135](EXP-0130-0135_node_group_split.md)） |
| **qf2（筋 F、12/6 22:21 から）** | **0132**（容量の対照: A の記号なし）→ 0133（GFA なしの強い土台 ＋ 分割） |
| **qf3（筋 F、12/6 22:21 から）** | **0131**（格子の市松模様で分割）→ 0134（0130 の seed 1） |
| qB5（完了） | 0108、0104、0105、0112、0109、0110 |
| qB6（完了） | 0114 → 0095 → 0096 |
| qC2（完了） | 0107（C1g 2 層 + 市松模様 + 5³）: −9.72%（2026-12-02） |
| qC4（完了） | 0113（−9.51%）→ 0111（−5.41%） |

各実験の仮説は [仮説バンク](../research/07_hypothesis_bank.md) を参照。

## 実行コマンド
```bash
source env/activate.sh
python scripts/compute_boe_centers.py --seqs dev_train --stride 10 --K 5 --out outputs/runs/BOE-dev/Centers_5.npy
python scripts/train.py configs/experiments/<EXP>.yaml        # 実際は tmux のキュー（scripts/exp/run_queue.sh, after_session.sh）
# 後回しにする run: outputs/queue/skip/<EXP-ID> を置くと、キューはその run を飛ばす（after_session.sh --clear-skip で解除）
```
