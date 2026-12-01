"""Progress-report deck for the lab seminar of 2026-12-02, in Japanese and English, on the lab's slide template.

    python scripts/slides/build_progress_20261202.py <template.pptx> <out_dir>

Written for the seminar audience: methods are named by what they do ("choose by distance", "by feature similarity"),
not by the project's variant IDs, and the state of the experiment machine (queues, GPU slots, run and document IDs,
intermediate results) is left out. Numbers come from the repository's docs as of 2026-12-01.
Both languages share one structure; deck.t(ja, en) picks the text.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from pptx_kit import (BLUE, GREY, GREY_D, GREY_L, GREY_M, INK, MAROON, PANEL, TINT, WHITE, Deck, bar_chart,  # noqa: E402
                      box, bullets, line, line_chart, oval, table, tag, tagged, text)
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402

MAROON_L = RGBColor(0xB8, 0x5C, 0x5C)
BD_FMT = '"−"0.00"%";"+"0.00"%"'          # positive = reduction, shown in BD-rate convention


def card(s, x, y, w, h, title, lines, deck, title_color=MAROON, size=14, fill=WHITE):
    box(s, x, y, w, h, fill=fill, line=GREY_L, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    text(s, x + 0.15, y + 0.1, w - 0.3, 0.4, [title], size=16, bold=True, color=title_color)
    bullets(s, x + 0.12, y + 0.55, w - 0.25, h - 0.65, lines, size=size, space=5)


def arrow_r(s, x, y, w=0.22, color=GREY):
    line(s, x, y, x + w, y, color=color, w=1.5, head=True)


def tag_w(d):
    return 0.8 if d.lang == "ja" else 1.12


# =========================================================================================== slides
def s_title(d: Deck):
    d.title_slide("Progress Report", [
        (d.t("疎な LiDAR 点群のジオメトリ圧縮への、GLIC 型の適応的グラフ集約の導入",
             "Adaptive Graph Aggregation (GLIC) for Sparse LiDAR Geometry Compression"), 20, GREY_D, True),
        (" ", 8, GREY, False),
        (d.t("（氏名）　Katto Lab", "(Name), Katto Lab"), 20, GREY, False),
        (d.date, 16, GREY, False)],
        d.t("本日は、疎な LiDAR 点群のジオメトリ圧縮に、画像圧縮の GLIC が使った「適応的なグラフ集約」を持ち込む研究の進捗を報告します。"
            "対象期間は 11 月 17 日から 12 月 1 日までの約 2 週間です。\n"
            "最初に結論を示し、そのあと背景、既存手法と課題、着想、提案手法、実験結果、現状の課題と今後の方針の順に話します。"
            "提案手法は、まず全体像を見せてから、グラフを入れた 3 か所（予測側・補正・変換側）ごとに、課題、着想、手法、結果、考察の順で説明します。\n"
            "スライドには「事実・考察・仮説・未検証」のラベルを付けています。実験で確かめた数値と解釈を区別して聞いてください。",
            "Today I report progress on bringing GLIC's adaptive graph aggregation, from learned image compression, to the geometry "
            "compression of sparse LiDAR point clouds. The period covered is about two weeks, from 17 November to 1 December.\n"
            "I start with the conclusion, then cover background, existing methods and their limits, the idea, the proposed method, "
            "results, open issues and next steps. For the method, I first show the whole architecture and then go through the three "
            "places where the graph is inserted (prediction side, offset refinement, transform side), each as problem, idea, method, "
            "result and discussion.\n"
            "Statements carry labels (Fact, Insight, Hypothesis, Untested), so measured numbers and interpretations stay separate."))


def s_summary(d: Deck):
    s = d.slide(d.t("要点：GLIC 型の集約は、LiDAR 向けに作り直すと効く", "Summary: GLIC-style aggregation works once redesigned for LiDAR"),
                d.t("まず結論です。GLIC の「どこを見るか・何点見るか」を内容で決めるグラフ集約を、疎な LiDAR 向けに作り直して GFA-3D と呼んでいます。これを 3 か所に入れて効果を確かめました。\n"
                    "左：予測側、つまり ELiC の確率モデルに入れると、ELiC よりビットが 8.44% 減りました。今の最良の組み合わせで、学習 1 回の結果です。\n"
                    "中：復号後に点の位置を補正するネットワークに入れると、ビットを増やさずに D1 の BD-rate で 15.13% 改善しました。\n"
                    "右：GLIC 本来の使い方である変換側（PCGCv2 型）では、学習済みのモデルに GFA を足すと損失が 2〜3% 下がりました。ゼロから学習すると逆に負けたので、その原因の切り分けが今回の大きな進展です。\n"
                    "一方で、GLIC の部品をそのまま持ち込んだもの（特徴の類似度で選ぶ、複雑さで近傍の数を変える、遠くの候補を足す）は、この条件では効きませんでした。効いたのは、走査の構造に合わせて作り直した部分です。\n"
                    "比較はすべて、ゼロから同じ条件で学習した結果です。ビットは推定値なので、実際の符号化での確認はこれからです。次のスライドから、背景から順に説明します。",
                    "The conclusion first. We redesigned GLIC's graph aggregation, which decides where and how many neighbours to look at "
                    "by content, for sparse LiDAR, and call it GFA-3D. We tested it at three places.\n"
                    "Left: on the prediction side, inside ELiC's probability model, bits drop by 8.44% against ELiC. This is the best "
                    "combination so far, from a single training run.\n"
                    "Middle: in a post-decoding network that corrects point positions, D1 BD-rate improves by 15.13% at the same bits.\n"
                    "Right: on the transform side, GLIC's own usage on a PCGCv2-type codec, adding GFA to a trained model lowers the loss by "
                    "2 to 3%. Trained from scratch it loses; finding out why was a main step this period.\n"
                    "GLIC's parts moved over unchanged (selection by feature similarity, number of neighbours by complexity, far "
                    "candidates) did not help under these conditions. What worked are the parts redesigned for the scan structure.\n"
                    "All comparisons train from scratch under identical conditions. Bits are estimated, so real coding is still to be "
                    "checked. Next, the background."))
    xs = [0.62, 4.75, 8.88]
    cards = [("−8.44%", d.t("予測側（可逆）のビット", "Bits, prediction side (lossless)"),
              d.t("ELiC 比。GFA-3D を 2 層重ね、市松模様の符号化順と組み合わせた形（1 seed）",
                  "vs ELiC. Two GFA-3D layers with a checkerboard coding order (1 seed)")),
             ("−15.13%", d.t("補正の D1 BD-rate", "D1 BD-rate, refinement"),
              d.t("ビットは ELiC と同じ。KITTI テスト 110 フレーム", "Same bits as ELiC. 110 KITTI test frames")),
             (d.t("−2.0〜−2.9%", "−2.0 to −2.9%"), d.t("変換側（GLIC 本来）の損失", "Loss, transform side (GLIC's use)"),
              d.t("学習済みのモデルに GFA-3D を足す。2 種類 × 2 seed、GFA なしと比べて",
                  "GFA-3D added to a trained model; 2 variants × 2 seeds, vs no GFA"))]
    for x, (v, lab, sub) in zip(xs, cards):
        box(s, x, 1.4, 3.85, 2.55, fill=WHITE, line=GREY_L, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
        tag(s, d, x + 0.18, 1.55, "fact")
        text(s, x + 0.15, 1.92, 3.55, 0.75, [v], size=38, bold=True, color=MAROON)
        text(s, x + 0.18, 2.72, 3.5, 0.4, [lab], size=14, bold=True)
        text(s, x + 0.18, 3.12, 3.5, 0.75, [sub], size=12, color=GREY_D)
    tagged(s, d, 0.62, 4.25, 12.1, [
        ("insight", d.t("効いたのは「走査に沿った近傍を、幾何で（または学習したスコアで）選び、相対位置つきで集める」こと。"
                        "GLIC の類似度による選別・適応的な近傍数・遠くの候補は、そのままでは効かなかった",
                        "What worked: choose scan-aware neighbours by geometry (or a learned score) and aggregate with relative geometry. "
                        "GLIC's similarity selection, adaptive neighbour count and far candidates did not transfer as-is")),
        ("fact", d.t("比較はすべて、調べる違い以外を揃えてゼロから学習した（学習をやり直したときの差は 0.5 ポイント以内）",
                     "Every comparison trains from scratch with everything but the tested change held fixed (re-training varies by < 0.5 points)")),
        ("untested", d.t("ビットは推定値。実際の符号化での一致と、最良の形の処理時間はこれから確かめる",
                         "Bits are estimated; real coding and the timing of the best model are still to be checked"))], size=15)


def s_background(d: Deck):
    s = d.slide(d.t("背景：LiDAR 点群のジオメトリ圧縮", "Background: LiDAR point-cloud geometry compression"),
                d.t("背景です。自動運転の LiDAR は、レーザーを回転させて周囲の距離を測り、1 回転ごとに点群を出します。KITTI のセンサでは 1 フレーム約 12 万点を 1 秒に 10 回出すので、生のデータは毎秒約 19 MB になります。\n"
                    "この研究は点の位置、つまりジオメトリの圧縮を扱います。座標を決まった間隔（たとえば 4 mm）の格子に丸め、その格子の上で完全に戻すのが可逆圧縮、少しのずれを許すのが非可逆圧縮です。\n"
                    "右の図が、今の主流である八分木の符号化です。空間を 8 つに分ける操作を繰り返し、各ノードについて「8 つの子のどれに点があるか」を 8 ビットのコードで送ります。算術符号は、確率 p と予測したコードを約 −log₂ p ビットで送れるので、圧縮の性能は「コードをどれだけ当てられるか」で決まります。\n"
                    "最先端の実時間コーデック ELiC は、4 mm の格子で 1 点あたり約 10.9 ビットで可逆に送ります。次のスライドで、この予測が LiDAR でなぜ難しいかを示します。",
                    "Background. An automotive LiDAR spins lasers and measures distances, producing one point cloud per turn. The KITTI "
                    "sensor gives about 120k points per frame at 10 Hz, about 19 MB/s of raw data.\n"
                    "We compress geometry, the point positions. Coordinates are quantised to a grid with a fixed spacing (for example 4 mm); "
                    "lossless coding restores that grid exactly, lossy coding allows some error.\n"
                    "The figure on the right shows octree coding, today's mainstream: space is split into eight children repeatedly, and "
                    "each node sends an 8-bit code saying which children are occupied. An arithmetic coder spends about −log₂ p bits on a "
                    "code predicted with probability p, so performance is how well the codes are predicted.\n"
                    "ELiC, a state-of-the-art real-time codec, needs about 10.9 bits per point losslessly on a 4 mm grid. Next: why this "
                    "prediction is hard for LiDAR."))
    bullets(s, 0.62, 1.4, 5.9, 5.2, [
        d.t("自動運転の LiDAR：1 フレーム約 12 万点 × 10 Hz", "Automotive LiDAR: ~120k points per frame, 10 Hz"),
        (d.t("KITTI 形式で約 1.9 MB/フレーム、約 19 MB/秒", "~1.9 MB per frame in KITTI format, ~19 MB/s"), 1),
        d.t("対象はジオメトリ（点の位置）", "Target: geometry (point positions)"),
        (d.t("座標を格子（4 mm など）に丸めて送る", "coordinates quantised to a grid (e.g. 4 mm)"), 1),
        d.t("可逆：その格子で完全に戻す（bpp で比較）", "Lossless: exact on that grid (compared in bpp)"),
        d.t("非可逆：ずれを許す（D1 / D2 PSNR、BD-rate）", "Lossy: allows error (D1 / D2 PSNR, BD-rate)"),
        d.t("ELiC（CVPR 2026、実時間）：4 mm 格子で約 10.9 bpp", "ELiC (CVPR 2026, real-time): ~10.9 bpp on a 4 mm grid"),
        (d.t("元の 96 bit（32 bit × 3）の約 1/9", "about 1/9 of the raw 96 bits (3 × 32 bit)"), 1)], size=17)
    x0, y0 = 6.95, 1.5
    occ = {1: {(0, 0)}, 2: {(0, 1), (1, 1)}, 4: {(0, 2), (1, 3), (2, 2), (3, 3)}}
    for k, (n, sz) in enumerate([(1, 1.1), (2, 1.1), (4, 1.1)]):
        gx = x0 + k * 1.95
        c = sz / n
        for i in range(n):
            for j in range(n):
                box(s, gx + i * c, y0 + j * c, c, c, fill=TINT if (i, j) in occ[n] else WHITE, line=GREY_M, lw=0.75)
        if k < 2:
            arrow_r(s, gx + sz + 0.2, y0 + sz / 2, 0.45)
    text(s, x0, y0 + 1.2, 5.8, 0.35, [d.t("粗い → 細かい：8 分割を繰り返す（図は 2 次元）", "Coarse → fine: split into 8 repeatedly (drawn in 2-D)")],
         size=12, color=GREY_D)
    y1 = 3.4
    text(s, x0, y1, 5.8, 0.35, [d.t("1 つのノード：8 つの子のどれに点があるか", "One node: which of its 8 children are occupied")], size=14, bold=True)
    for L, (lab, ox) in enumerate([(d.t("下の層", "lower"), x0), (d.t("上の層", "upper"), x0 + 1.05)]):
        for i in range(2):
            for j in range(2):
                o = i + 2 * (1 - j) + 4 * L
                box(s, ox + i * 0.45, y1 + 0.45 + j * 0.45, 0.45, 0.45, txt=str(o), fill=MAROON if o == 5 else WHITE,
                    line=GREY_M, lw=0.75, size=11, color=WHITE if o == 5 else GREY_D)
        text(s, ox, y1 + 1.38, 0.95, 0.3, [lab], size=11, color=GREY, align=PP_ALIGN.CENTER)
    arrow_r(s, x0 + 2.05, y1 + 0.9, 0.35)
    box(s, x0 + 2.5, y1 + 0.62, 1.45, 0.56, txt=[{"t": "0010 0000", "size": 15, "bold": True},
                                                  {"t": d.t("占有コード（8 bit）", "occupancy code"), "size": 10, "color": GREY_D}],
        fill=WHITE, line=MAROON, lw=1.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    arrow_r(s, x0 + 4.0, y1 + 0.9, 0.35)
    box(s, x0 + 4.42, y1 + 0.55, 1.35, 0.7, txt=[{"t": d.t("算術符号", "Arithmetic coder"), "size": 13, "bold": True},
                                                  {"t": "−log₂ p  bit", "size": 12}], fill=TINT, line=MAROON, lw=1.25,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s, x0, 5.45, 5.8, 1.05, txt=[{"t": d.t("総ビット ≈ Σ −log₂ p（コード｜文脈）", "Total bits ≈ Σ −log₂ p(code | context)"), "size": 15, "bold": True},
                                     {"t": d.t("bpp = 総ビット ÷ 点の数。予測が当たるほどビットが減る", "bpp = total bits ÷ points. Better prediction, fewer bits"), "size": 12, "color": GREY_D}],
        fill=PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)


def scan_to_scale(s, d, x, y):
    """Top view drawn to scale: a node on one ring, its 3x3x3 window of 8 mm voxels (2.4 cm), the next point on the
    same ring (~9 cm) and the next ring (~46 cm)."""
    k = 0.055                                               # inches per cm
    sp, gap = 9 * k, 46 * k
    text(s, x, y, 5.8, 0.35, [d.t("点の間隔と 3×3×3 の窓（縮尺どおり、真上から）", "Point spacing vs the 3×3×3 window (to scale, top view)")],
         size=14, bold=True)
    cx, y_up = x + 2.75, y + 0.95
    y_lo = y_up + gap
    for yy, phase, lab in ((y_up, 0.21, d.t("隣のリング（隣のレーザー）", "next ring (next laser)")),
                           (y_lo, 0.0, d.t("同じリング（同じレーザー）", "same ring (same laser)"))):
        line(s, x + 0.1, yy, x + 5.7, yy, color=GREY_L, w=1.0)
        n = int(2.8 / sp)
        for i in range(-n, n + 1):
            px = cx + phase + i * sp
            if x + 0.15 < px < x + 5.65 and not (yy == y_lo and i == 0):
                oval(s, px, yy, 0.035, fill=GREY_D)
        text(s, x + 0.1, yy - 0.36, 3.0, 0.3, [lab], size=11, color=GREY)
    hw = 2.4 * k / 2                                        # 3 voxels of 8 mm
    box(s, cx - hw, y_lo - hw, 2 * hw, 2 * hw, fill=TINT, line=MAROON, lw=1.25)
    oval(s, cx, y_lo, 0.025, fill=MAROON)
    line(s, cx + 0.04, y_lo + 0.17, cx + sp - 0.02, y_lo + 0.17, color=MAROON, w=1.25, both=True)
    text(s, cx + sp + 0.08, y_lo + 0.03, 2.4, 0.3, [d.t("同じリングの隣：約 9 cm", "same ring: ~9 cm")], size=12, bold=True, color=MAROON)
    line(s, cx, y_lo - hw - 0.04, cx, y_up + 0.04, color=MAROON, w=1.25, both=True)
    text(s, cx + 0.1, (y_up + y_lo) / 2 - 0.16, 2.6, 0.3, [d.t("隣のリング：約 46 cm", "next ring: ~46 cm")], size=12, bold=True, color=MAROON)
    text(s, x + 0.1, y_lo - 1.3, cx - x - 0.35, 0.6, [d.t("3×3×3 の窓：2.4 cm 四方", "3×3×3 window: 2.4 cm wide"),
                                                      {"t": d.t("8 mm の格子。中に他の点はない", "8 mm voxels; no other point inside"), "size": 11, "bold": False}],
         size=12, bold=True, color=GREY_D, align=PP_ALIGN.RIGHT)
    line(s, cx - 0.22, y_lo - 0.85, cx - hw - 0.01, y_lo - hw - 0.01, color=GREY_D, w=0.75)
    text(s, x + 0.1, y_lo + 0.1, 2.4, 0.3, [d.t("↓ センサ（10〜20 m 先）", "↓ sensor (10–20 m away)")], size=11, color=GREY)
    line(s, x + 4.95, y + 0.55, x + 4.95 + 10 * k, y + 0.55, color=GREY_D, w=2.0)
    text(s, x + 4.95 + 10 * k + 0.06, y + 0.42, 0.8, 0.3, ["10 cm"], size=11, color=GREY_D)


def s_problem(d: Deck):
    s = d.slide(d.t("課題：細かいレベルほど、3×3×3 の窓の中が空", "Problem: at fine levels the 3×3×3 window is empty"),
                d.t("ここが研究の出発点の課題です。ELiC のような実時間コーデックは、各レベルで周りの 3×3×3 マスを疎な畳み込みで見て予測します。\n"
                    "左のグラフは、周りの 3×3×3 に他の点がない「孤立」ノードの割合です。細かいレベルほど増え、最も細かい 8 mm の箱では 88% が孤立しています。16 bit では、孤立ノードだけで総ビットの約 41% を使っていました。ELiC の論文自身も、細かいレベルでは窓の中の近傍が平均 1 個以下だと書いています。\n"
                    "右は縮尺どおりの図です。点はレーザーごとのリングに沿って並び、同じリングの隣までは約 9 cm、隣のリングまでは約 46 cm あります（nuScenes の 10〜20 m）。8 mm の格子なら 3×3×3 の窓は 2.4 cm 四方しかないので、どちらも窓の外です。\n"
                    "つまり、予測の手がかりは窓の外の、走査に沿った場所にあります。窓を広げるだけでは足りず（8×8×8 でも近い 8 点の 13〜35% しか入らない）、「どこを見るか」自体を変える必要がある、というのが問題意識です。",
                    "This is the starting problem. Real-time codecs such as ELiC predict each level from the surrounding 3×3×3 cells with "
                    "sparse convolutions.\n"
                    "The chart shows the share of isolated nodes, with no other point in their 3×3×3 window. It grows towards fine levels: "
                    "88% of the 8 mm boxes are isolated. At 16-bit, isolated nodes alone take about 41% of all bits. The ELiC paper itself "
                    "notes fewer than one neighbour inside the window on average at fine levels.\n"
                    "On the right, drawn to scale: points lie along one ring per laser. The next point on the same ring is about 9 cm away "
                    "and the next ring about 46 cm (nuScenes, 10–20 m). On an 8 mm grid the 3×3×3 window is only 2.4 cm wide, so both lie "
                    "outside.\n"
                    "So the useful context is outside the window, along the scan. Enlarging the window is not enough (even 8×8×8 holds only "
                    "13–35% of the 8 nearest points); we must change where we look."))
    text(s, 0.62, 1.35, 5.8, 0.4, [d.t("周りの 3×3×3 に他の点がないノードの割合", "Nodes with no other point in their 3×3×3 window")], size=14, bold=True)
    bar_chart(s, 0.62, 1.75, 5.8, 3.2, ["128 mm", "64 mm", "32 mm", "16 mm", "8 mm"], [7.1, 15.8, 30.8, 54.8, 88.1],
              [GREY_M, GREY_M, MAROON_L, MAROON, MAROON], fmt='0.0"%"', horizontal=False, vmin=0, vmax=100, gap=60)
    text(s, 0.62, 4.95, 5.8, 0.3, [d.t("八分木のレベル（箱の大きさ、右ほど細かい）。公式 ELiC、KITTI テスト約 100 フレーム、16 bit",
                                      "Octree level (box size, finer to the right). Official ELiC, ~100 KITTI test frames, 16-bit")], size=11, color=GREY)
    tagged(s, d, 0.62, 5.4, 5.9, [
        ("fact", d.t("16 bit では、孤立ノードだけで総ビットの約 41%", "At 16-bit, isolated nodes alone take ~41% of all bits")),
        ("fact", d.t("細かい 3 レベル（32〜8 mm の箱）で総ビットの約 61%", "The finest three levels (32–8 mm boxes) carry ~61% of all bits"))], size=14)
    scan_to_scale(s, d, 6.9, 1.35)
    text(s, 6.9, 5.3, 5.8, 0.3, [d.t("縮尺どおり。間隔は nuScenes（32 本）、10〜20 m の中央値",
                                    "Drawn to scale. Spacings: nuScenes (32 lasers), median at 10–20 m")], size=11, color=GREY)
    tagged(s, d, 6.9, 5.75, 5.8, [("insight", d.t("手がかりは窓の外の、走査に沿った場所にある → 「どこを見るか」を変える必要",
                                                  "Context lies outside the window, along the scan → change where to look"))], size=14)


def s_existing(d: Deck):
    s = d.slide(d.t("既存手法：速いものは狭く見て、広く見るものは遅い", "Existing methods: fast ones look narrowly, wide-context ones are slow"),
                d.t("既存手法の整理です。上から順に、規則ベースの標準 G-PCC、実時間の学習型（RENO、ELiC、ELiCv2）、窓の注意を使う TopNet と AnyPcc、重い Transformer 系の PACE と SPEM、変換型、復号後の補正です。\n"
                    "実時間の学習型は 1 フレーム約 0.1 秒と速いのですが、3×3×3 の窓しか見ないので、前のスライドの課題がそのまま当てはまります。\n"
                    "広い文脈を使う手法は強い一方で遅く、たとえば TopNet は ELiC の論文の実測で、復号に 1 フレームあたり平均約 22 分かかります。AnyPcc は ELiC の約 2〜5 倍の時間です。PACE や SPEM は実時間ではありません。\n"
                    "圧縮の強さの目安は ELiC 比で、TopNet が −6.8〜−7.6%、AnyPcc が約 −8.8%、前のフレームも使う ELiCv2 が約 −8.9% です。ただし論文ごとに条件が違うので目安です。\n"
                    "空白は「実時間級のまま、走査に沿って窓の外を見る文脈」です。ここに GLIC の適応的なグラフ集約を持ち込みます。",
                    "An overview of existing methods: the rule-based standard G-PCC, real-time learned codecs (RENO, ELiC, ELiCv2), windowed "
                    "attention (TopNet, AnyPcc), heavy transformers (PACE, SPEM), transform codecs, and post-decoding refinement.\n"
                    "Real-time learned codecs take about 0.1 s per frame but only look at 3×3×3 windows, so the previous problem applies.\n"
                    "Methods with wider context are stronger but slow: in the ELiC paper's measurement TopNet needs about 22 minutes per "
                    "frame to decode on average; AnyPcc takes about 2–5× ELiC's time; PACE and SPEM are not real-time.\n"
                    "Rough strength against ELiC: TopNet −6.8 to −7.6%, AnyPcc about −8.8%, ELiCv2 using previous frames about −8.9%. "
                    "Conditions differ between papers, so these are only guides.\n"
                    "The gap: context that reaches beyond the window along the scan at real-time cost. That is where we bring GLIC's adaptive "
                    "graph aggregation."))
    rows = [[d.t("系統", "Family"), d.t("代表例", "Examples"), d.t("文脈の取り方", "Context"), d.t("速さ（論文の値）", "Speed (papers)"), d.t("課題", "Limit")],
            [d.t("規則ベースの標準", "Rule-based standard"), "G-PCC (MPEG)", d.t("人が設計した近傍の文脈", "hand-designed neighbour contexts"), d.t("約 0.5 秒", "~0.5 s"), d.t("学習型より弱い", "weaker than learned")],
            [d.t("実時間の学習型", "Real-time learned"), "RENO, ELiC, ELiCv2", d.t("各レベルの 3×3×3 疎畳み込み", "3×3×3 sparse conv per level"), d.t("約 0.1 秒", "~0.1 s"), d.t("細かいレベルで窓が空", "empty windows at fine levels")],
            [d.t("窓の注意", "Windowed attention"), "TopNet, AnyPcc", d.t("窓の中の注意、市松模様の文脈", "attention in windows, checkerboard context"), d.t("TopNet の復号 約 22 分 / AnyPcc は ELiC の 2〜5 倍", "TopNet decode ~22 min / AnyPcc 2–5× ELiC"), d.t("遅い", "slow")],
            [d.t("重い Transformer", "Heavy transformers"), "PACE, SPEM", d.t("大きな窓、球面の位置、kNN の位置符号化", "large windows, spherical position, kNN encoding"), d.t("非実時間", "not real-time"), d.t("遅い", "slow")],
            [d.t("変換型（非可逆）", "Transform (lossy)"), "PCGCv2, SparsePCGC", d.t("符号化側・復号側の変換", "analysis / synthesis transforms"), "—", d.t("疎な LiDAR で弱い", "weak on sparse LiDAR")],
            [d.t("復号後の補正", "Post-decoding refinement"), d.t("SparsePCGC の補正", "SparsePCGC offset"), d.t("格子点を少し動かす", "moves grid points"), d.t("約 0.5 秒（本研究で測定）", "~0.5 s (our measurement)"), d.t("細かい格子で窓が空", "empty windows at fine grids")]]
    table(s, 0.62, 1.4, 12.1, rows, [2.15, 2.25, 3.25, 2.55, 1.9], size=13, row_h=0.56, highlight=(2,))
    tagged(s, d, 0.62, 5.55, 12.1, [("insight", d.t("空白：実時間級のまま、走査に沿って窓の外を見る文脈 → GLIC の適応的なグラフ集約を持ち込む",
                                                    "Gap: context beyond the window along the scan, at real-time cost → bring in GLIC's adaptive graph aggregation"))], size=15)
    text(s, 0.62, 6.25, 12.1, 0.3, [d.t("速さは各論文の値（GPU が異なる）。TopNet と AnyPcc は ELiC・ELiCv2 の論文の実測、補正は本研究の測定。強調した行が今回の試験台",
                                       "Speeds are paper values on different GPUs; TopNet and AnyPcc as measured in the ELiC / ELiCv2 papers, refinement by us. Highlighted row: our testbed")],
         size=11, color=GREY)


def s_glic(d: Deck):
    s = d.slide(d.t("着想：GLIC は「どこを・何点見るか」を内容で決める", "Idea source: GLIC decides where and how many to look at by content"),
                d.t("着想の元は、CVPR 2026 の学習型画像圧縮 GLIC です。画像を潜在表現に変える変換の中に、グラフで特徴を集めるブロック（GFA）を入れました。\n"
                    "仕組みは右の 4 段階です。各位置について、近くの範囲と、画像全体から等間隔に抜いた遠くの点を候補にします。その中から特徴のコサイン類似度が高いものを選び、何点選ぶかは場所の複雑さ（Sobel 勾配）に比例させます。最後にマスク付きの注意で集めます。\n"
                    "左の図はその模式図で、濃い赤が注目する位置、枠が近くの候補、点が遠くの候補、塗った所と赤い点が選ばれた近傍です。\n"
                    "GLIC は Kodak で VTM 比 −19.29% を出しています。遠くの候補を外すと −16.98%、一様な kNN にすると −16.97% なので、遠くの候補と適応的な近傍数がそれぞれ約 2.3 ポイント効いています。\n"
                    "LiDAR では、手がかりが固定の窓の外にあるので、画像以上に効くはず、というのが中心仮説です。",
                    "Our idea comes from GLIC, a learned image codec at CVPR 2026, which puts graph feature aggregation blocks (GFA) inside "
                    "the transforms that map images to latents.\n"
                    "It works in four steps (right): candidates from a nearby region and from points sampled evenly across the image; "
                    "selection by cosine similarity of features; a number of neighbours proportional to local complexity (Sobel gradient); "
                    "and masked attention to aggregate.\n"
                    "The left figure sketches this: dark red is the node, the frame the nearby candidates, dots the far candidates, filled "
                    "cells and red dots the selected neighbours.\n"
                    "GLIC reaches −19.29% vs VTM on Kodak; removing the far candidates gives −16.98% and a uniform kNN graph −16.97%, so "
                    "far candidates and the adaptive neighbour count each bring about 2.3 points.\n"
                    "On LiDAR the useful context sits outside the fixed window, so we expected this to help even more: our central hypothesis."))
    gx, gy, c, nx, ny = 0.75, 1.55, 0.3, 17, 11
    node = (8, 5)
    sel_local = {(7, 4), (9, 5), (8, 6), (6, 6)}
    lattice = {(i, j) for i in range(1, nx, 4) for j in range(1, ny, 4)}
    sel_far = {(13, 1), (1, 9)}
    for i in range(nx):
        for j in range(ny):
            fill = MAROON if (i, j) == node else (MAROON_L if (i, j) in sel_local else WHITE)
            box(s, gx + i * c, gy + j * c, c, c, fill=fill, line=GREY_L, lw=0.5)
    box(s, gx + 5 * c, gy + 2 * c, 7 * c, 7 * c, fill=None, line=MAROON, lw=2.0)
    for (i, j) in lattice:
        oval(s, gx + (i + 0.5) * c, gy + (j + 0.5) * c, 0.07, fill=MAROON if (i, j) in sel_far else GREY_M)
    text(s, gx, gy + ny * c + 0.08, nx * c, 0.6, [
        {"t": [("■ ", {"color": MAROON}), (d.t("注目する位置  ", "node  "), {}), ("□ ", {"color": MAROON}),
               (d.t("近くの候補  ", "nearby candidates  "), {}), ("● ", {"color": GREY_M}), (d.t("遠くの候補", "far candidates"), {})], "size": 12},
        {"t": [("■ ", {"color": MAROON_L}), ("● ", {"color": MAROON}),
               (d.t("選ばれた近傍（特徴が似ている）", "selected neighbours (similar features)"), {})], "size": 12}], size=12, color=GREY_D)
    steps = [(d.t("候補", "Candidates"), d.t("近くの 16×16 の範囲 + 画像全体から等間隔の 16×16 点", "nearby 16×16 region + 16×16 points spread over the image")),
             (d.t("選別", "Selection"), d.t("特徴のコサイン類似度が高い順", "highest cosine similarity of features")),
             (d.t("近傍数", "Count"), d.t("場所の複雑さ（Sobel 勾配の RMS）に比例、平均 64", "∝ local complexity (Sobel RMS), mean 64")),
             (d.t("集約", "Aggregation"), d.t("マスク付き注意 + 相対位置のバイアス。変換の中に挿入", "masked attention + relative-position bias, inside the transforms"))]
    y = 1.45
    for i, (h, b) in enumerate(steps):
        box(s, 6.6, y, 1.45, 0.72, txt=h, fill=MAROON, line=None, size=14, bold=True, color=WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, 8.15, y + 0.02, 4.55, 0.72, [b], size=14, anchor=MSO_ANCHOR.MIDDLE)
        if i < 3:
            line(s, 7.32, y + 0.74, 7.32, y + 0.9, color=GREY, w=1.5, head=True)
        y += 0.92
    tagged(s, d, 6.6, 5.25, 6.1, [
        ("fact", d.t("Kodak で VTM 比 −19.29%。遠くの候補なし −16.98%、一様 kNN −16.97%（各約 2.3 pt）",
                     "Kodak: −19.29% vs VTM. No far candidates: −16.98%; uniform kNN: −16.97% (~2.3 pt each)")),
        ("hyp", d.t("LiDAR では手がかりが窓の外にあるので、画像以上に効くはず", "On LiDAR context lies outside the window, so it should help more"))], size=13)


def s_goal(d: Deck):
    s = d.slide(d.t("目的と進め方", "Goal and approach"),
                d.t("目的は、実時間級のコーデックの中で最高水準の圧縮性能を出すことです。比べる相手は ELiC、ELiCv2、TopNet、AnyPcc です。\n"
                    "中心仮説は、疎な LiDAR では予測に役立つ文脈の「場所」と「量」が点ごとに大きく違うので、走査に沿ってどこを見るか、難しさに応じて何点見るかを変える GLIC 型の集約は、画像以上に効く、というものです。\n"
                    "進め方です。試験台には ELiC を選び、公式のコードと重みを移植して、bpp が論文と 0.05〜0.35% 以内で一致することを確かめました。比べるときは、どの構成もゼロから同じ条件で学習し、GFA なしと比べます。主な比較は学習を 2 回やり直し、長く学習しても順位が変わらないことも確かめました。負けた結果も「その条件では下回った」と記録して、形を変えて再挑戦します。GFA-3D は、予測側・補正・変換側の 3 か所に入れて比べました。\n"
                    "下はこの繰り返しの流れです。",
                    "The goal is state-of-the-art compression among real-time codecs, compared with ELiC, ELiCv2, TopNet and AnyPcc.\n"
                    "The central hypothesis: in sparse LiDAR the location and amount of useful context differ greatly from point to point, "
                    "so GLIC-style aggregation that chooses where to look along the scan, and how many neighbours by difficulty, should help "
                    "more than on images.\n"
                    "How we work: the testbed is ELiC; we ported the official code and weights and confirmed bpp within 0.05–0.35% of the "
                    "paper. Every variant is trained from scratch under identical conditions and compared with no GFA; key comparisons are "
                    "repeated with a second training run, and rankings hold with longer training. A loss is recorded as 'below under that "
                    "condition' and retried in a new form. GFA-3D was tested at three places: prediction side, refinement, transform side.\n"
                    "Bottom: the loop we repeat."))
    card(s, 0.62, 1.4, 5.85, 4.0, d.t("目的", "Goal"), [
        d.t("実時間級のコーデックの中で SOTA", "State of the art among real-time codecs"),
        (d.t("比較：ELiC、ELiCv2、TopNet、AnyPcc", "vs ELiC, ELiCv2, TopNet, AnyPcc"), 1),
        d.t("中心仮説：疎な LiDAR では、役立つ文脈の場所と量が点ごとに大きく違う", "Hypothesis: in sparse LiDAR, where and how much useful context exists varies greatly per point"),
        (d.t("→ 走査に沿って「どこを」、難しさに応じて「何点」見る GLIC 型の集約は、画像以上に効くはず", "→ GLIC-style 'where / how many' aggregation along the scan should help more than on images"), 1)],
         d, size=d.t(19, 18))
    tag(s, d, 0.62 + 5.85 - tag_w(d) - 0.15, 1.5, "hyp", w=tag_w(d))
    card(s, 6.75, 1.4, 5.95, 4.0, d.t("進め方", "Approach"), [
        d.t("試験台：ELiC を自前に移植（bpp は論文と 0.05〜0.35% 以内で一致）", "Testbed: ELiC ported (bpp within 0.05–0.35% of the paper)"),
        d.t("比べ方：どの構成もゼロから同じ条件で学習し、GFA なしと比べる。主な比較は 2 seed、長い学習でも順位を確認",
            "Comparisons: every variant from scratch under identical conditions, against no GFA; 2 seeds for key ones; rankings rechecked with longer training"),
        d.t("見切らない：負けた方向も「その条件では下回った」と記録し、形を変えて再挑戦する", "Never close early: losses are recorded with their condition and retried in new forms"),
        d.t("入れる場所を変えて比べる：予測側・補正・変換側（GLIC 本来）", "Three places compared: prediction side, refinement, transform side (GLIC's use)")],
         d, size=d.t(18, 16))
    loop = [d.t("測る", "Measure"), d.t("仮説", "Hypothesise"), d.t("ゼロから学習して比べる", "Train from scratch & compare"), d.t("記録・次の仮説", "Record & next")]
    x = 0.95
    for i, lab in enumerate(loop):
        w = 2.55
        box(s, x, 5.7, w, 0.6, txt=lab, fill=TINT, line=MAROON, lw=1.0, size=14, bold=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        if i < 3:
            arrow_r(s, x + w + 0.05, 6.0, 0.35)
        x += w + 0.45
    text(s, x - 0.35, 5.78, 0.6, 0.45, ["↺"], size=24, color=MAROON, bold=True)


def s_overview(d: Deck):
    s = d.slide(d.t("提案：GFA-3D を 3 か所に入れる", "Proposal: insert GFA-3D at three places"),
                d.t("ここから提案手法です。まず全体像です。GLIC の考え方を 3 次元の疎な点群向けに作り直したモジュールを GFA-3D と呼び、濃い赤の箱の位置に入れました。\n"
                    "1 段目は予測側です。ELiC は八分木を粗いレベルから順に送り、各レベルで 8 ビットのコードを 4 ビットずつ 2 段で予測します。その 2 段それぞれの直前に GFA-3D を入れ、確率の予測に窓の外の近傍の情報を渡します。可逆で、今の主線です。\n"
                    "2 段目は補正です。ELiC で復号した格子点を、マスの中の本来の位置へ少し動かすネットワークに GFA-3D を入れます。追加のビットはありません。\n"
                    "3 段目は変換側で、GLIC 本来の使い方です。PCGCv2 型の変換符号化で、符号化側と復号側の変換に GFA-3D を入れます。粗い 13 bit の骨格は ELiC で可逆に送ります。\n"
                    "右端がそれぞれの今の結果です。次のスライドで GFA-3D の中身を説明し、そのあと 3 か所を順に見ます。",
                    "Now the proposed method, starting with the whole picture. GFA-3D is GLIC's idea rebuilt for sparse 3-D point clouds; "
                    "the dark-red boxes show where it goes.\n"
                    "Row 1, prediction side: ELiC codes the octree from coarse to fine and predicts each 8-bit code in two 4-bit stages. "
                    "GFA-3D sits right before each stage and feeds the probability model with context from outside the window. Lossless; our "
                    "main line.\n"
                    "Row 2, offset refinement: a network moves ELiC's decoded grid points towards their true position inside each cell; "
                    "GFA-3D goes inside it. No extra bits.\n"
                    "Row 3, transform side, GLIC's own use: GFA-3D inside the analysis and synthesis transforms of a PCGCv2-type codec; the "
                    "coarse 13-bit skeleton is sent losslessly by ELiC.\n"
                    "The right column gives current results. Next slide: inside GFA-3D; then the three places one by one."))
    rows = [(d.t("① 予測側", "① Prediction"), d.t("可逆・ELiC", "lossless, ELiC"), [
                (d.t("八分木（粗→細）", "Octree (coarse→fine)"), 1.3, False), (d.t("親の特徴", "Parent features"), 0.95, False),
                ("GFA-3D", 1.1, True), (d.t("確率（1 段目）", "Probs, stage 1"), 1.05, False),
                ("GFA-3D", 1.1, True), (d.t("確率（2 段目）", "Probs, stage 2"), 1.05, False), (d.t("算術符号", "Coder"), 0.85, False)],
             (d.t("ビット", "bits"), "−8.44%")),
            (d.t("② 補正", "② Refinement"), d.t("非可逆・復号後", "lossy, post-decoding"), [
                (d.t("ELiC で復号", "ELiC decode"), 1.2, False), (d.t("格子点", "Grid points"), 0.95, False),
                (d.t("補正ネット（5³ 畳み込み）", "Offset net (5³ conv)"), 1.9, False), ("GFA-3D × 2", 1.2, True),
                (d.t("動かした点（ビット増なし）", "Moved points (no extra bits)"), 2.15, False)],
             ("D1 BD-rate", "−15.13%")),
            (d.t("③ 変換側", "③ Transform"), d.t("GLIC 本来・PCGCv2", "GLIC's use, PCGCv2"), [
                (d.t("点群", "Points"), 0.75, False), (d.t("符号化側の変換 + GFA", "Analysis + GFA"), 1.75, True),
                (d.t("潜在表現 1/8", "Latent 1/8"), 1.15, False), (d.t("確率モデル", "Entropy model"), 1.15, False),
                (d.t("復号側の変換 + GFA", "Synthesis + GFA"), 1.75, True), (d.t("点群", "Points"), 0.75, False)],
             (d.t("損失", "loss"), d.t("−2.0〜−2.9%", "−2.0 to −2.9%")))]
    y = 1.45
    for name, sub, boxes, (res_lab, res_val) in rows:
        box(s, 0.62, y, 1.55, 1.25, txt=[{"t": name, "size": 15, "bold": True, "color": WHITE}, {"t": sub, "size": 11, "color": WHITE}],
            fill=GREY_D, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        x = 2.32
        for i, (lab, w, g) in enumerate(boxes):
            box(s, x, y + 0.3, w, 0.68, txt=lab, fill=MAROON if g else WHITE, line=MAROON if g else GREY_M, lw=1.0, size=12,
                bold=g, color=WHITE if g else INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
            if i < len(boxes) - 1:
                arrow_r(s, x + w + 0.02, y + 0.64, 0.13)
            x += w + 0.17
        box(s, 11.15, y + 0.22, 1.57, 0.84, txt=[{"t": res_lab, "size": 11, "color": MAROON},
                                                 {"t": res_val, "size": 16, "bold": True, "color": MAROON}],
            fill=TINT, line=MAROON, lw=1.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        y += 1.55
    text(s, 0.62, 6.08, 12.1, 0.3, [d.t("③ の骨格（13 bit の粗い点）は ELiC で可逆に送る。濃い赤の箱が GFA-3D を入れた場所。① は八分木の各レベルで繰り返す",
                                       "③: the coarse 13-bit skeleton is sent losslessly by ELiC. Dark-red boxes: where GFA-3D is inserted. ① repeats at every octree level")],
         size=12, color=GREY_D)


def _mini_ring(s, x, y, w, sel=None, cand=False, node=True):
    """A short arc of three rings with dots; returns dict of dot positions."""
    pts = {}
    for ri, dy in enumerate([0.68, 0.38, 0.08]):
        for k in range(-3, 4):
            px = x + w / 2 + k * 0.24
            py = y + dy + 0.02 * k * k
            pts[(ri, k)] = (px, py)
    if cand:
        box(s, x + w / 2 - 0.85, y + 0.3, 1.7, 0.18, fill=None, line=MAROON_L, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
        box(s, x + w / 2 - 0.12, y - 0.02, 0.24, 0.82, fill=None, line=MAROON, lw=1.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    if sel:
        for key, emph in sel:
            p = pts[key]
            line(s, pts[(1, 0)][0], pts[(1, 0)][1], p[0], p[1], color=MAROON if emph else GREY_D, w=1.75 if emph else 1.0)
    for key, (px, py) in pts.items():
        oval(s, px, py, 0.035, fill=GREY_M)
    if node:
        oval(s, pts[(1, 0)][0], pts[(1, 0)][1], 0.06, fill=MAROON, line=WHITE, lw=1.0)
    return pts


def s_module(d: Deck):
    s = d.slide(d.t("GFA-3D：走査に沿った候補から選び、相対位置つきで集める", "GFA-3D: choose from scan-aware candidates, aggregate with relative geometry"),
                d.t("GFA-3D の中身です。5 つの段階で動きます。\n"
                    "1 つ目、ノードはあるレベルの点を含むボクセルで、128 mm 以下の箱の細かいレベルで使います。\n"
                    "2 つ目、候補の作り方が GLIC との大きな違いです。ELiC はもともと Morton 順に点を並べているので、その並びの窓から近い 16 個をほぼ無料で取れます。さらに、方位角の列ごとに並べた走査の窓を足しました。リング番号を使わずに、96〜100% のボクセルで隣のリングの点を候補に入れられます。\n"
                    "3 つ目は選び方で、距離、特徴の類似度、学習したスコアの 3 つを比べました。近傍は 12 点です。\n"
                    "4 つ目、辺には相対位置を付けます。直交座標の差に加えて、センサから見た距離・方位・仰角の差を使います。\n"
                    "5 つ目、注意で集めます。GLIC との違いは、値にも相対位置を足すことで、近傍がどこにあるかそのものを伝えます。足す側の最後の層を 0 で始めるので、学習前は元のモデルと完全に同じです。\n"
                    "下の注は重要で、確率の予測に使う以上、復号側でまったく同じグラフを作れないと元に戻せません。整数座標と安定ソートだけで作り、集約も順番の決まった計算にしています。",
                    "Inside GFA-3D: five steps.\n"
                    "1. Nodes are the occupied voxels of a level; used at fine levels (boxes ≤ 128 mm).\n"
                    "2. Candidates are the main difference from GLIC. ELiC keeps points in Morton order, so windows over that order give 16 "
                    "nearby candidates almost for free. We add windows over a column-major scan order (azimuth columns), which bring "
                    "adjacent-ring points into the candidates for 96–100% of voxels without any ring index.\n"
                    "3. Selection: by distance, by feature similarity, or by a learned score; 12 neighbours.\n"
                    "4. Each edge carries relative geometry: Cartesian differences plus differences in range, azimuth and elevation seen "
                    "from the sensor.\n"
                    "5. Attention aggregates. Unlike GLIC we also add relative position to the values, so the message says where the "
                    "neighbour is. The last layer of each residual branch starts at zero, so before training the model is exactly the "
                    "original.\n"
                    "The note at the bottom matters: inside a probability model the decoder must build exactly the same graph. We build it "
                    "from integer coordinates and stable sorts only, and aggregate with order-fixed reductions."))
    steps = [(d.t("1 ノード", "1 Nodes"), d.t("点を含むボクセル（128 mm 以下の細かいレベル）", "occupied voxels at fine levels (boxes ≤ 128 mm)"), dict()),
             (d.t("2 候補", "2 Candidates"), d.t("Morton 順の窓 × 2 + 走査の列の窓 → 隣のリングを 96〜100% カバー", "Morton windows × 2 + scan-column window → adjacent rings for 96–100%"), dict(cand=True)),
             (d.t("3 選別", "3 Selection"), d.t("距離 / 特徴の類似度 / 学習したスコアで選ぶ。近傍は 12 点", "by distance / feature similarity / a learned score; 12 neighbours"),
              dict(sel=[((1, -1), False), ((1, 1), False), ((0, 0), True), ((2, 0), True)])),
             (d.t("4 辺の幾何", "4 Edge geometry"), d.t("Δxyz、|Δ|、Δr、r·Δaz、r·Δel", "Δxyz, |Δ|, Δr, r·Δaz, r·Δel"), dict(sel=[((0, 1), True)])),
             (d.t("5 集約", "5 Aggregation"), d.t("コサイン注意 + 幾何のバイアス + 値に相対位置。0 初期化の残差", "cosine attention + geometry bias + position in values; zero-init residual"),
              dict(sel=[((1, -1), False), ((0, 0), True), ((2, 0), True), ((1, 1), False)]))]
    x = 0.62
    w = 2.3
    for i, (h, b, kw) in enumerate(steps):
        box(s, x, 1.4, w, 3.15, fill=WHITE, line=GREY_L, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
        text(s, x + 0.12, 1.47, w - 0.2, 0.35, [h], size=15, bold=True, color=MAROON)
        _mini_ring(s, x + 0.05, 1.95, w - 0.1, **kw)
        if i == 3:
            p0, p1 = (x + w / 2, 1.95 + 0.38), (x + w / 2 + 0.24, 1.95 + 0.1)
            line(s, p0[0], p0[1], p1[0], p0[1], color=GREY, w=1.0, dash=True)
            line(s, p1[0], p0[1], p1[0], p1[1], color=GREY, w=1.0, dash=True)
        text(s, x + 0.1, 2.95, w - 0.2, 1.55, [b], size=14)
        if i < 4:
            arrow_r(s, x + w + 0.01, 2.95, 0.12)
        x += w + 0.15
    box(s, 0.62, 4.8, 7.7, 1.25, fill=PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(s, 0.78, 4.86, 7.4, 1.15, [
        {"t": "aᵢⱼ = softmaxⱼ( τ·cos(qᵢ, kⱼ) + 16 σ(MLP(gᵢⱼ)) )", "size": 15},
        {"t": "mᵢ = Σⱼ aᵢⱼ ( vⱼ + W gᵢⱼ ),   xᵢ ← xᵢ + Wₒ mᵢ  (Wₒ = 0 at init)", "size": 15},
        {"t": d.t("gᵢⱼ：辺の幾何（左の 4）。q、k、v は特徴から作るベクトル", "gᵢⱼ: edge geometry (step 4); q, k, v from features"), "size": 12, "color": GREY_D}], size=15)
    box(s, 8.5, 4.8, 4.22, 1.25, fill=WHITE, line=MAROON, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    tag(s, d, 8.62, 4.9, "fact")
    text(s, 8.62, 5.2, 4.0, 0.85, [d.t("復号側でも同じグラフ：整数座標と安定ソートで作り、順番の決まった計算で集約。実際に符号化して完全に復号できることを確認",
                                      "Same graph at the decoder: integer coordinates and stable sorts, order-fixed reductions. Real encode → decode verified to be exact")],
         size=12)
    text(s, 0.62, 6.15, 12.1, 0.35, [d.t("GLIC との違い：候補を走査に合わせる、幾何または学習したスコアで選ぶ、値にも相対位置を足す、復号側で決定的に再現する",
                                        "vs GLIC: scan-aware candidates, geometric or learned selection, position in the values, deterministic at the decoder")],
         size=12, color=GREY_D)


def s_pred_setup(d: Deck):
    s = d.slide(d.t("① 予測側：窓が空の細かいレベルに、リングの近傍の情報を渡す", "① Prediction side: context from ring neighbours for the fine levels"),
                d.t("ここから 1 つ目の場所、予測側です。課題、着想、提案の順に並べました。\n"
                    "課題は、孤立したノードが総ビットの約 41% を使っていて、1 ノードあたり約 2.4 ビットかかっていることです。周りに点があるノードでは 1.9〜2.0 ビットなので、0.4〜0.5 ビットの差があります。細かいレベルでは子はほぼ 1 つなので、問題は「8 つのどこにあるか」を当てることです。\n"
                    "着想は、同じリングや隣のリングの点の配置から、子の位置、特に高さ方向を推定できるはず、というものです。LiDAR のレーザーは仰角が決まっているからです。ただし、角度の情報だけをグラフなしで足す対照は −0.49% にとどまったので、近傍そのものが必要です。\n"
                    "提案は、ELiC の 2 段の予測それぞれの直前に GFA-3D を入れることです。\n"
                    "下が評価の条件です。どの構成もゼロから同じ条件で学習し、16・14・12 bit の 3 つのレートの bpp から BD-rate を出します。学習をやり直したときの差は 0.5 ポイント以内でした。ビットは推定値で、実際の符号化での一致はまだ確かめていません。",
                    "First place: the prediction side, as problem, idea, method.\n"
                    "Problem: isolated nodes take about 41% of all bits at about 2.4 bits each, against 1.9–2.0 bits for nodes with "
                    "neighbours, a gap of 0.4–0.5 bits. At fine levels a node has almost always one child, so the task is to guess which "
                    "of the eight it is.\n"
                    "Idea: the arrangement of points on the same and adjacent rings should reveal the child's position, especially its "
                    "height, since each laser has a fixed elevation. A control that adds only angles without a graph gets just −0.49%, so "
                    "the neighbours themselves are needed.\n"
                    "Method: GFA-3D right before each of ELiC's two prediction stages.\n"
                    "Bottom: how we evaluate. Every variant is trained from scratch under identical conditions; BD-rate comes from bpp at "
                    "16, 14 and 12 bit. Re-training changes results by less than 0.5 points. Bits are estimated; real coding is not yet "
                    "compared."))
    cols = [(d.t("課題", "Problem"), [d.t("孤立ノードが総ビットの約 41%（16 bit）", "isolated nodes: ~41% of all bits (16-bit)"),
                                     d.t("孤立ノードは約 2.4 bit、周りに点があれば 1.9〜2.0 bit", "~2.4 bit per isolated node vs 1.9–2.0 bit with neighbours"),
                                     d.t("子はほぼ 1 個 →「8 つのどこか」を当てる問題", "~1 child per node → guess which of 8")]),
            (d.t("着想", "Idea"), [d.t("同じリング・隣のリングの点の配置から、子の位置（特に高さ）が分かるはず", "point layout on the same and next rings should reveal the child's position (esp. height)"),
                                  d.t("角度だけを足す対照（グラフなし）は −0.49% → 近傍そのものが要る", "a control adding only angles (no graph) gives −0.49% → neighbours matter")]),
            (d.t("提案", "Method"), [d.t("GFA-3D を 2 段の予測それぞれの直前に入れる", "GFA-3D right before each of the two prediction stages"),
                                    d.t("128 mm 以下の細かいレベルで使う", "used at fine levels (boxes ≤ 128 mm)"),
                                    d.t("グラフはレベル内で共有。0 初期化で、学習前は ELiC と同じ", "graph shared within a level; zero-init, identical to ELiC before training")])]
    x = 0.62
    for i, (h, items) in enumerate(cols):
        card(s, x, 1.4, 3.9, 2.85, h, items, d, size=14, fill=TINT if i == 2 else WHITE)
        if i < 2:
            arrow_r(s, x + 3.92, 2.8, 0.18, color=MAROON)
        x += 4.1
    box(s, 0.62, 4.5, 12.1, 1.65, fill=PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    text(s, 0.8, 4.55, 4.0, 0.35, [d.t("評価の条件", "How we evaluate")], size=15, bold=True, color=MAROON)
    proto = [(d.t("データ", "Data"), d.t("SemanticKITTI。学習と評価は別のシーケンス", "SemanticKITTI; training and evaluation on different sequences")),
             (d.t("学習", "Training"), d.t("どの構成もゼロから、同じ学習量・初期値・データ順", "every variant from scratch, same budget, init and data order")),
             (d.t("指標", "Metric"), d.t("16 / 14 / 12 bit の bpp から BD-rate。学習をやり直したときの差は 0.5 pt 以内", "BD-rate from bpp at 16 / 14 / 12 bit; re-training varies by < 0.5 pt"))]
    x = 0.8
    for h, b in proto:
        text(s, x, 4.95, 3.85, 1.15, [{"t": h, "bold": True, "size": 13}, {"t": b, "size": 13}], size=13)
        x += 4.0
    tagged(s, d, 0.62, 6.25, 12.1, [("untested", d.t("ビットは推定値（交差エントロピー）。実際の符号化での一致は未確認（符号化して元に戻ることは確認済み）",
                                                     "Bits are estimated (cross-entropy); real coding not yet compared (encode → decode is verified to be exact)"))], size=12)


def s_res1(d: Deck):
    s = d.slide(d.t("結果①：類似度より距離で選ぶ方が強く、学習で選ぶ形が最良", "Result ①: distance beats similarity; a learned score is best"),
                d.t("1 つ目の結果は「どこを見るか」、つまり近傍の選び方の比較です。棒は ELiC との BD-rate で、右ほど良い（ビットが少ない）です。\n"
                    "上から、素の kNN が −2.25%、GLIC どおり走査の候補から特徴の類似度で選ぶ形が −3.39%、kNN に球面座標の相対位置を足すと −3.88%、同じ走査の候補を距離で選ぶ形が −4.05% です。ここまでは 2 seed の平均です。\n"
                    "読み取れることは 3 つです。まず、同じ候補なら、GLIC の類似度より距離で選ぶ方が強い。次に、球面座標の相対位置が効く。最後に、学習したスコア（注意のスコア）で選ぶと −5.02% で単独では最良になり、選ばずに全候補へ柔らかく重みを付ける形も −4.93% でした。\n"
                    "考察として、占有の予測に要るのは「近くの点がどこにあるか」という幾何の情報で、特徴が似ているだけの点はその情報が冗長だと考えています。一方で、GLIC の「内容で選ぶ」という考え方は、学習させる形にすると生きました。",
                    "First result: where to look, i.e. how neighbours are chosen. Bars are BD-rate vs ELiC; further right means fewer bits.\n"
                    "Plain kNN gives −2.25%; choosing among scan candidates by feature similarity, as GLIC does, −3.39%; kNN plus spherical "
                    "relative geometry −3.88%; the same scan candidates chosen by distance −4.05%. These four are means over 2 seeds.\n"
                    "Three points. With the same candidates, distance beats GLIC's similarity. Spherical relative geometry helps. And a "
                    "learned score (attention logits) is the best single variant at −5.02%; soft weighting over all candidates reaches "
                    "−4.93%.\n"
                    "Our reading: occupancy prediction needs where the nearby points are; points with merely similar features carry "
                    "redundant geometry. GLIC's 'choose by content' survives once the choice is learned."))
    cats = [d.t("kNN（直交座標）", "kNN, Cartesian"), d.t("走査候補、類似度で選ぶ（GLIC どおり）", "Scan cand., by similarity (as GLIC)"),
            d.t("kNN + 球面座標", "kNN + spherical"), d.t("走査候補、距離で選ぶ", "Scan cand., by distance"),
            d.t("走査候補、全候補に重み（選ばない）", "Scan cand., soft weights (no selection)"), d.t("走査候補、学習したスコアで選ぶ", "Scan cand., by learned score")]
    bar_chart(s, 0.62, 1.4, 7.35, 4.55, cats, [2.25, 3.39, 3.88, 4.05, 4.93, 5.02],
              [GREY_M, GREY_M, GREY, MAROON, MAROON_L, MAROON], fmt=BD_FMT, vmin=0, vmax=6.2, size=13)
    text(s, 0.62, 5.98, 7.35, 0.5, [d.t("ELiC 比の BD-rate（右ほど良い）。走査候補の 4 つは球面座標の相対位置つき。上 4 つは 2 seed の平均、下 2 つは 1 seed",
                                       "BD-rate vs ELiC, right is better. The scan-candidate variants use spherical relative geometry. Top four: mean of 2 seeds; bottom two: 1 seed")],
         size=11, color=GREY)
    tagged(s, d, 8.2, 1.5, 4.55, [
        ("fact", d.t("同じ候補なら、距離で選ぶ（−4.05%）方が、GLIC どおりの類似度（−3.39%）より強い", "Same candidates: distance (−4.05%) beats GLIC's similarity (−3.39%)")),
        ("fact", d.t("球面座標の相対位置が効く：kNN で −2.25% → −3.88%", "Spherical relative geometry helps: kNN −2.25% → −3.88%")),
        ("fact", d.t("学習したスコアで選ぶ形が単独で最良（−5.02%）", "A learned score is the best single variant (−5.02%)")),
        ("insight", d.t("占有の予測に要るのは「近くの点がどこにあるか」。似た特徴の点は幾何の情報が冗長", "Occupancy needs where nearby points are; similar-feature points are redundant")),
        ("insight", d.t("GLIC の「内容で選ぶ」は、学習させる形にすると生きる", "GLIC's 'choose by content' works once the choice is learned"))], size=14, gap=0.14)


def s_res2(d: Deck):
    s = d.slide(d.t("結果②：GLIC の部品をそのまま移すと効かなかったもの", "Result ②: GLIC parts that did not transfer as-is"),
                d.t("2 つ目は、うまくいかなかった試行の整理です。GLIC の部品をそのまま持ち込んだものの多くは、この条件では効きませんでした。\n"
                    "何点見るかを点ごとに変える適応的な近傍数は、GLIC の方式（特徴の複雑さ）、親のビット数、距離の 3 通りで試し、一様な 12 点との差は 0.2 ポイント以内でした。\n"
                    "GLIC の遠くの候補、つまり遠くの似た点を混ぜる形は、3 つの形すべてで近くの候補だけより悪くなりました。GLIC の構造に忠実な版は −0.83% で、大きく下回りました。ただしこれは複数の違いが重なっているので、原因はまだ分けていません。\n"
                    "似ていない近傍を選ぶ、相対位置の Fourier 特徴、複数レートでの学習も効きませんでした。\n"
                    "ただ、これらは方向を閉じたわけではなく、「その条件では下回った」と記録しています。右の列のように、形を変えた次の手を考えています。",
                    "Second, the attempts that did not work. Most of GLIC's parts moved over unchanged did not help under these conditions.\n"
                    "An adaptive number of neighbours per node was tried with three policies (GLIC's feature complexity, parent bits, "
                    "distance); all stay within 0.2 points of a uniform 12.\n"
                    "GLIC's far candidates, mixing in far similar points, were worse than nearby candidates alone in all three forms. A "
                    "GLIC-faithful structure gave only −0.83%; several differences overlap there, so the cause is not isolated yet.\n"
                    "Choosing dissimilar neighbours, Fourier features of relative position and multi-rate training also did not help.\n"
                    "None of these directions is closed; each is recorded as 'below under that condition', and the right column lists the "
                    "reshaped next attempts."))
    rows = [[d.t("試したこと", "Tried"), d.t("結果（ELiC 比）", "Result (vs ELiC)"), d.t("解釈（考察）", "Interpretation (insight)"), d.t("次の手", "Next")],
            [d.t("適応的な近傍数（特徴の複雑さ・親のビット数・距離）", "Adaptive neighbour count (complexity, parent bits, distance)"), d.t("差なし（一様との差 ≤ 0.2 pt）", "no difference (≤ 0.2 pt)"),
             d.t("12 点の範囲では、どこに配っても同程度", "with 12 neighbours, allocation barely matters"), d.t("予測の不確かさで配る", "allocate by uncertainty")],
            [d.t("遠くの候補（3 つの形）", "Far candidates (3 forms)"), d.t("−2.85〜−3.37%（近くだけより悪い）", "−2.85 to −3.37% (worse than nearby only)"),
             d.t("遠くの似た点が、局所の幾何を乱す", "far similar points disturb local geometry"), d.t("点ごとに揃えた格子", "per-node aligned lattice")],
            [d.t("GLIC に忠実な構造", "GLIC-faithful structure"), "−0.83%", d.t("複数の違いが重なり、原因は未分離", "several differences overlap; not isolated"),
             d.t("位置の情報を足した版", "add position messages")],
            [d.t("似ていない近傍を選ぶ", "Choose dissimilar neighbours"), "−2.70%", d.t("冗長さを避けるだけでは足りない", "avoiding redundancy is not enough"), "—"],
            [d.t("相対位置の Fourier 特徴", "Fourier features of position"), d.t("差なし（−4.24%）", "no difference (−4.24%)"), d.t("相対位置は既に表現されている", "position already well encoded"), "—"],
            [d.t("複数レートで学習（GFA なし）", "Multi-rate training (no GFA)"), "+0.75%", d.t("理屈が弱かった", "weak rationale"), d.t("GFA と組み合わせる", "combine with GFA")]]
    table(s, 0.62, 1.4, 12.1, rows, [3.45, 2.75, 3.35, 2.55], size=13, row_h=0.6)
    tagged(s, d, 0.62, 5.85, 12.1, [("insight", d.t("負けた結果は「その条件では下回った」と記録し、方向は閉じない。形を変えて再挑戦する",
                                                    "Losses are recorded with their condition; directions stay open and are retried in new forms"))], size=15)


def s_res3(d: Deck):
    s = d.slide(d.t("結果③：層を重ね、符号化の順番を変えると足し合わさる（−8.44%）", "Result ③: depth and coding order add up (−8.44%)"),
                d.t("3 つ目は組み合わせです。左の棒が全体の BD-rate、右の線がレベルごとのビットの削減率です。\n"
                    "距離で選ぶ GFA を各位置で 2 層重ねると −4.05% から −6.01% に伸びました。また、ELiCv2 の工夫である市松模様の符号化順は、GFA なしの ELiC に足すと −2.30%、距離で選ぶ GFA に足すと −7.11%（2 seed の平均）でした。両方を合わせた、2 層 + 市松模様が −8.44% で、今の最良です（1 seed）。\n"
                    "なぜ足し合わさるかは、右のグラフで分かります。GFA（赤）は細かいレベルほど大きく効き、最も細かい 8 mm の箱で約 19% 減らします。周りが空のレベルで、窓の外の手がかりが効くからです。一方、市松模様（青）は粗いレベルで効き、細かいレベルではほぼ効きません。粗いレベルでは子が複数あり、同じ親の中で先に送った子が手がかりになるからです。両方を合わせた線（灰）は、両方のレベルで減っています。\n"
                    "つまり、GFA と符号化の順番は、効く場所が違うので補い合う、というのが考察です。",
                    "Third, combinations. Left: overall BD-rate; right: bit reduction per level.\n"
                    "Stacking two distance-selection GFA layers moves −4.05% to −6.01%. The checkerboard coding order from ELiCv2 gives "
                    "−2.30% on plain ELiC and −7.11% with GFA (mean of 2 seeds). Both together, two layers plus checkerboard, give −8.44%, "
                    "our best so far (1 seed).\n"
                    "The right chart shows why they add up. GFA (red) helps more at finer levels, cutting about 19% at the 8 mm boxes, "
                    "where windows are empty and context from outside matters. The checkerboard order (blue) helps at coarse levels and "
                    "hardly at fine ones: there a node has several children, and children sent first give context for the rest. The "
                    "combination (grey) gains at both ends.\n"
                    "So GFA and the coding order act at different levels and complement each other."))
    cats = [d.t("距離で\n選ぶ", "By\ndistance"), d.t("距離で選ぶ\n× 2 層", "By distance\n× 2 layers"), d.t("ELiC +\n市松模様", "ELiC +\ncheckerboard"),
            d.t("距離で選ぶ\n+ 市松模様", "By distance\n+ checkerb."), d.t("× 2 層 +\n市松模様", "× 2 layers\n+ checkerb.")]
    bar_chart(s, 0.62, 1.75, 5.75, 3.75, cats, [4.05, 6.01, 2.30, 7.11, 8.44], [MAROON_L, MAROON_L, BLUE, MAROON_L, MAROON],
              fmt=BD_FMT, horizontal=False, vmin=0, vmax=10, size=12, gap=55)
    text(s, 0.62, 1.38, 5.75, 0.35, [d.t("全体の BD-rate（ELiC 比、上ほど良い）", "Overall BD-rate vs ELiC (higher is better)")], size=14, bold=True)
    text(s, 0.62, 5.5, 5.75, 0.45, [d.t("赤は GFA（距離で選ぶ）あり、青は GFA なし。1 番目と 4 番目は 2 seed の平均",
                                       "Red: with GFA (by distance); blue: no GFA. First and fourth bars: mean of 2 seeds")], size=11, color=GREY)
    text(s, 6.65, 1.38, 6.05, 0.35, [d.t("レベルごとのビット削減率（%、16 bit）", "Bit reduction per level (%, 16-bit)")], size=14, bold=True)
    line_chart(s, 6.65, 1.75, 6.05, 3.75, ["512", "256", "128", "64", "32", "16", "8"],
               [(d.t("GFA（距離で選ぶ）", "GFA (by distance)"), [0.3, 0.1, 1.3, 3.2, 7.2, 13.1, 18.9], MAROON),
                (d.t("市松模様だけ", "checkerboard only"), [3.0, 3.2, 3.0, 2.6, 1.3, -0.1, -0.5], BLUE),
                (d.t("両方", "both"), [3.2, 3.4, 4.9, 6.6, 9.3, 13.5, 17.7], GREY_D)], vmin=-4, vmax=20, major=4)
    text(s, 6.65, 5.5, 6.05, 0.45, [d.t("横軸：箱の大きさ（mm、右ほど細かいレベル）", "x: box size in mm (finer levels to the right)")], size=11, color=GREY)
    tagged(s, d, 0.62, 6.0, 12.1, [("insight", d.t("GFA は細かいレベル（周りが空）、市松模様は粗いレベル（同じ親の中に手がかり）で効く → 補い合う",
                                                   "GFA acts at fine levels (empty windows), checkerboard at coarse ones (cues within the parent) → complementary"))], size=14)


def s_res4(d: Deck):
    s = d.slide(d.t("結果④：長い学習・別のセンサ・別のベースでも効く", "Result ④: holds for longer training, other sensors and bases"),
                d.t("4 つ目は、効きが条件に依存しないかの確認です。\n"
                    "まず、2.5 倍長く学習しても、距離で選ぶ形、類似度で選ぶ形、素の kNN の順位はそのままで、差はむしろ広がりました。短い学習で方向を決めてよい、という裏づけになります。\n"
                    "32 本のレーザーの nuScenes では、距離で選ぶ GFA が −6.40% と、64 本の KITTI の −4.05% より大きく効きました。疎なセンサほど効く、という仮説と合います。\n"
                    "別のベースの RENO と、2 倍の幅の ELiC-Large の上でも、GFA は 4.8〜6.1% 効きました。\n"
                    "GLIC 以外の改良として、市松模様と 5×5×5 の畳み込みを GFA なしで重ねると −5.12% で、それぞれの −2.30% と −3.60% がほぼ足し合わさりました。GFA ともさらに組み合わせられると見ています。",
                    "Fourth, does the effect depend on the conditions?\n"
                    "With 2.5 times longer training, the ranking of distance selection, similarity selection and plain kNN is unchanged and "
                    "the gaps grow. That supports choosing directions with shorter runs.\n"
                    "On nuScenes, with 32 lasers, distance-selection GFA gives −6.40%, more than −4.05% on 64-laser KITTI, consistent with "
                    "'sparser sensors benefit more'.\n"
                    "On another base, RENO, and on the twice-as-wide ELiC-Large, GFA still gives 4.8–6.1%.\n"
                    "Among GLIC-independent improvements, checkerboard order plus 5×5×5 kernels without GFA gives −5.12%: −2.30% and "
                    "−3.60% almost add up. We expect these to stack with GFA as well."))
    rows = [[d.t("確かめたこと", "Check"), d.t("結果", "Result")],
            [d.t("長い学習（2.5 倍）", "Longer training (2.5×)"), d.t("距離で選ぶ −5.05%、類似度で選ぶ −3.82%、kNN −2.71%（順位は同じ、差は拡大）",
                                                                "by distance −5.05%, by similarity −3.82%, kNN −2.71% (same ranking; gaps grow)")],
            [d.t("別のセンサ（nuScenes、32 本）", "Other sensor (nuScenes, 32 lasers)"), d.t("距離で選ぶ −6.40%（KITTI の −4.05% より大きい）", "by distance −6.40% (vs −4.05% on KITTI)")],
            [d.t("別のベース（RENO）", "Other base (RENO)"), d.t("GFA を足して RENO 比 −6.06%", "with GFA: −6.06% vs RENO")],
            [d.t("大きいモデル（ELiC-Large）", "Larger model (ELiC-Large)"), d.t("GFA を足して ELiC-Large 比 −4.82%", "with GFA: −4.82% vs ELiC-Large")],
            [d.t("GLIC 以外の改良", "GLIC-independent"), d.t("市松模様 + 5×5×5 の畳み込み（GFA なし）−5.12%（−2.30% と −3.60% がほぼ加算）",
                                                        "checkerboard + 5×5×5 kernels (no GFA) −5.12% (−2.30% and −3.60% nearly add)")]]
    table(s, 0.62, 1.4, 7.85, rows, [2.75, 5.1], size=13, row_h=0.66)
    tag(s, d, 0.62, 5.55, "fact")
    text(s, 1.35 if d.lang == "ja" else 1.78, 5.5, 7.0, 0.6, [d.t("GLIC 型の集約の効きは条件を変えても消えず、GLIC 以外の改良とも足し合わせられる",
                                                                  "The gain survives changes of conditions and stacks with GLIC-independent improvements")], size=14)
    box(s, 8.75, 1.4, 3.97, 2.1, fill=WHITE, line=MAROON, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    tag(s, d, 8.9, 1.52, "insight", w=tag_w(d))
    text(s, 8.9, 1.88, 3.7, 1.55, [d.t("長く学習しても順位は変わらない → 短い学習の比較で方向を決められる",
                                      "Rankings hold with longer training → shorter runs are enough to choose directions")], size=14)
    box(s, 8.75, 3.75, 3.97, 2.1, fill=WHITE, line=GREY, lw=1.0, dash=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    tag(s, d, 8.9, 3.87, "hyp", w=tag_w(d))
    text(s, 8.9, 4.23, 3.7, 1.55, [d.t("疎なセンサほど効く？（32 本の nuScenes の方が効きが大きい）",
                                      "Sparser sensors benefit more? (32-laser nuScenes gains more)")], size=14)


def s_offset(d: Deck):
    s = d.slide(d.t("② 補正：ビットを増やさずに、位置のずれを減らす", "② Offset refinement: less position error at zero extra bits"),
                d.t("2 つ目の場所、復号後の補正です。\n"
                    "課題：可逆のコーデックで復号した点は格子点の上にあり、元の点との間に各軸で最大で格子の間隔の半分のずれがあります。既存の補正ネットワーク（SparsePCGC）は畳み込みでこれを推定しますが、細かい格子では周りの窓が空で、4 mm の格子では +0.03 dB しか改善できません。\n"
                    "着想：予測側と同じく、リングの近傍の配置から、マスの中の本来の位置、特に高さを推定できるはずです。\n"
                    "提案：SparsePCGC の補正ネットワークを移植し、GFA-3D を 1 か所または 2 か所に入れました。ビット列は ELiC のままなので、追加のビットはありません。\n"
                    "結果：右のグラフが格子の間隔ごとの D1 PSNR の改善です。GFA なしの補正は細かい格子でほぼ 0 ですが、GFA ありは 4 mm でも +1.68 dB 改善します。D1 の BD-rate では、公式の重みが −5.55%、同じ学習量の GFA なしが −7.03%、GFA 1 か所で −12.64%、2 か所で −15.13% でした。\n"
                    "考察：細かい格子ほど GFA の効きが大きく、窓の外の手がかりを走査の近傍が補っています。注意点は、これは非可逆であることと、補正ネットワーク自体が 1 フレーム約 0.5 秒かかるので、実時間には軽くする必要があることです。",
                    "Second place: post-decoding refinement.\n"
                    "Problem: points decoded by a lossless codec sit on grid points, up to half the grid spacing away from the originals per "
                    "axis. The existing refinement network (SparsePCGC) estimates this with convolutions, but at fine grids the windows are "
                    "empty: only +0.03 dB on a 4 mm grid.\n"
                    "Idea: as on the prediction side, the arrangement of ring neighbours should reveal the true position inside the cell, "
                    "especially its height.\n"
                    "Method: we ported SparsePCGC's refinement network and put GFA-3D at one or two places. The bitstream is ELiC's, so no "
                    "extra bits.\n"
                    "Result (right): D1 PSNR gain per grid spacing. Without GFA the gain is ~0 at fine grids; with GFA it is +1.68 dB even "
                    "at 4 mm. D1 BD-rate: official weights −5.55%, no GFA with the same training −7.03%, GFA at one place −12.64%, two "
                    "places −15.13%.\n"
                    "Insight: the finer the grid, the more GFA helps; scan neighbours supply what the window lacks. Caveats: this is lossy, "
                    "and the network itself takes about 0.5 s per frame, so it must become lighter for real time."))
    items = [(d.t("課題", "Problem"), d.t("復号した点は格子点（各軸で最大で間隔の半分のずれ）。畳み込みだけの補正は、細かい格子でほぼ無力（4 mm で +0.03 dB）",
                                         "decoded points sit on grid points (≤ half a spacing off per axis); conv-only refinement does ~nothing at fine grids (+0.03 dB at 4 mm)")),
             (d.t("着想", "Idea"), d.t("リングの近傍の配置から、マスの中の本来の位置（特に高さ）を推定する", "infer the true position inside the cell (esp. height) from ring neighbours")),
             (d.t("提案", "Method"), d.t("SparsePCGC の補正ネット（5³、128 ch、8.28M）に GFA-3D を 1〜2 か所。追加のビットなし",
                                        "SparsePCGC's offset net (5³, 128 ch, 8.28M) + GFA-3D at 1–2 places; no extra bits"))]
    y = 1.4
    for i, (h, b) in enumerate(items):
        box(s, 0.62, y, 1.05, 1.2, txt=h, fill=MAROON if i == 2 else GREY_D, line=None, size=14, bold=True, color=WHITE,
            shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, 1.8, y, 4.55, 1.2, [b], size=13, anchor=MSO_ANCHOR.MIDDLE)
        y += 1.35
    text(s, 6.65, 1.38, 6.05, 0.35, [d.t("D1 PSNR の改善（dB）", "D1 PSNR gain (dB)")], size=14, bold=True)
    line_chart(s, 6.65, 1.72, 6.05, 2.75, ["4", "8", "16", "32", "64"],
               [(d.t("公式の補正", "Official"), [0.02, 0.20, 0.84, 1.31, 1.50], GREY_M),
                (d.t("補正（GFA なし）", "No GFA"), [0.03, 0.36, 1.13, 1.63, 1.75], BLUE),
                (d.t("補正 + GFA-3D（1 か所）", "+ GFA-3D (1 place)"), [1.68, 2.09, 2.32, 2.27, 2.00], MAROON)], vmin=0, vmax=2.5, major=0.5, fmt='0.0')
    rows = [[d.t("補正", "Refinement"), "D1 BD-rate", "D2 BD-rate"],
            [d.t("公式の重み", "Official weights"), "−5.55%", "−7.90%"],
            [d.t("GFA なし（同じ学習量）", "No GFA (same training)"), "−7.03%", "−9.73%"],
            [d.t("GFA-3D 1 か所", "GFA-3D, 1 place"), "−12.64%", "−18.96%"],
            [d.t("GFA-3D 2 か所", "GFA-3D, 2 places"), "−15.13%", "−21.53%"]]
    table(s, 6.65, 4.55, 6.05, rows, [2.65, 1.7, 1.7], size=12, row_h=0.3, highlight=(4,), align_right_cols=(1, 2))
    text(s, 6.65, 6.1, 6.05, 0.3, [d.t("横軸：格子の間隔（mm）。KITTI テスト 110 フレーム、ビットは ELiC と同じ", "x: grid spacing (mm). 110 KITTI test frames, ELiC's bits")],
         size=11, color=GREY)
    tagged(s, d, 0.62, 5.55, 5.8, [("insight", d.t("細かい格子ほど GFA が効く（窓の外の手がかりを走査の近傍が補う）", "Finer grids gain most: scan neighbours supply missing context")),
                                  ("fact", d.t("非可逆。補正ネットは 1 フレーム約 0.5 秒 → 軽量化が必要", "Lossy; the net takes ~0.5 s per frame → needs to be lighter"))], size=13, gap=0.08)


def s_tr_setup(d: Deck):
    s = d.slide(d.t("③ 変換側（GLIC 本来の使い方）：PCGCv2 の変換に GFA-3D を入れる", "③ Transform side (GLIC's own use): GFA-3D inside PCGCv2"),
                d.t("3 つ目の場所、変換側です。GLIC 本来の使い方で、一番興味のある方向です。\n"
                    "土台は PCGCv2 です。公式の実装を、GFA-3D を差し込めるライブラリ（TorchSparse）に移植し、公式の重みで出力が一致することを確かめました。16 bit の点を符号化側の変換で 3 回縮小して 1/8 の潜在表現（8 チャンネル）を作り、復号側の変換で 3 回拡大して、上位 k 個の子を残して点に戻します。13 bit の粗い骨格は ELiC で可逆に送ります。GFA-3D は、符号化側と復号側の各段の 6 か所に入れました。\n"
                    "損失は、復元の誤りの BCE とビットの重み付き和です。最初に PCGCv2 の既定の重み（α = 1）で学習すると、潜在表現が 0 ビットに潰れ、正しく復元できた点は 1〜2% でした。BCE は候補 1 つあたりの平均なので、疎な LiDAR ではビットに比べて軽すぎ、「何も送らない」が最適になったためです。\n"
                    "そこで右の表のように α を振り、α = 32 から符号化器として働くことを確かめました。以降の比較は α = 32 です。",
                    "Third place: the transform side, GLIC's own usage and the direction we care most about.\n"
                    "The base is PCGCv2. We ported the official implementation to a library where GFA-3D plugs in (TorchSparse) and "
                    "confirmed identical outputs with the official weights. The analysis transform downsamples 16-bit points three times to "
                    "a 1/8 latent with 8 channels; the synthesis transform upsamples three times and keeps the top-k children. The coarse "
                    "13-bit skeleton goes losslessly through ELiC. GFA-3D sits at six places, after each stage on both sides.\n"
                    "The loss weighs reconstruction BCE against bits. With PCGCv2's default weight (α = 1) the latent collapsed to zero bits "
                    "and only 1–2% of points were recovered: BCE is averaged per candidate, so on sparse LiDAR it is too light against the "
                    "bits, and sending nothing becomes optimal.\n"
                    "We swept α (table): from α = 32 the codec works. The comparisons that follow use α = 32."))
    flow = [(d.t("点\n（16 bit）", "Points\n(16 bit)"), 1.05, False), (d.t("符号化側の変換\n3 回縮小 + GFA × 3", "Analysis\n3× down + GFA × 3"), 2.0, True),
            (d.t("潜在表現\n1/8、8 ch", "Latent\n1/8, 8 ch"), 1.35, False), (d.t("確率モデル\n（文脈なし）", "Entropy model\n(no context)"), 1.55, False),
            (d.t("復号側の変換\n3 回拡大 + top-k + GFA × 3", "Synthesis\n3× up + top-k + GFA × 3"), 2.45, True), (d.t("点", "Points"), 0.8, False)]
    x = 0.62
    for i, (lab, w, g) in enumerate(flow):
        box(s, x, 1.85, w, 0.95, txt=lab, fill=MAROON if g else WHITE, line=MAROON if g else GREY_M, lw=1.0, size=12, bold=g,
            color=WHITE if g else INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        if i < len(flow) - 1:
            arrow_r(s, x + w + 0.03, 2.32, 0.24)
        x += w + 0.32
    box(s, 5.3, 1.35, 4.1, 0.38, txt=d.t("骨格（13 bit の粗い点）は ELiC で可逆に送る", "Skeleton (coarse 13-bit points): lossless via ELiC"),
        fill=PANEL, line=None, size=12, color=GREY_D, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    line(s, 9.4, 1.54, 9.65, 1.85, color=GREY, w=1.25, head=True)
    box(s, 0.62, 3.05, 12.1, 0.55, txt=d.t("L = α · Σ 段 BCE（復元の誤り） + β · 潜在表現のビット ÷ 点の数", "L = α · Σ stage BCE (reconstruction error) + β · latent bits ÷ points"),
        fill=PANEL, line=None, size=15, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    tagged(s, d, 0.62, 3.9, 6.6, [
        ("fact", d.t("PCGCv2 の既定（α = 1）では潜在表現が 0 ビットに潰れた（正しく復元できた点 1〜2%）", "PCGCv2's default α = 1: the latent collapsed to 0 bits (1–2% of points recovered)")),
        ("insight", d.t("BCE は候補 1 つあたりの平均で、疎な LiDAR ではビットに比べて軽すぎた", "BCE is per candidate, too light against the bits on sparse LiDAR")),
        ("fact", d.t("公式の重みで、移植の出力が公式と一致することを確認", "Port verified against the official weights"))], size=14)
    rows = [["α", d.t("潜在表現", "Latent"), d.t("正しく復元", "Recovered")],
            ["1", "0.00 bpp", "1.2%"], ["8", "1.03 bpp", "1.9%"], ["32", "10.5 bpp", "78.6%"], ["128", "20.8 bpp", "93.7%"]]
    table(s, 7.6, 3.9, 5.1, rows, [1.1, 2.0, 2.0], size=13, row_h=0.4, highlight=(3, 4), align_right_cols=(1, 2))
    text(s, 7.6, 5.95, 5.1, 0.5, [d.t("短い学習での見当（α = 1 だけ長い学習）。以降の比較は α = 32", "Short trial runs (α = 1 trained longer). Comparisons below use α = 32")],
         size=11, color=GREY)


def s_tr_result(d: Deck):
    s = d.slide(d.t("③ 結果：ゼロからだと負け、学習済みのモデルに足すと勝つ", "③ Result: loses from scratch, wins when added to a trained model"),
                d.t("変換側の結果です。左の棒は検証の損失（ビット + 32 × 復元の誤り）の変化で、右ほど良いです。\n"
                    "上の 3 本はゼロから学習した場合です。GLIC と同じく符号化側と復号側の両方に GFA を入れると、GFA なしより 7.64% 悪くなりました。片側ずつに分けると、復号側だけはほぼ同じ、符号化側だけはむしろ 1.13% 良くなりました。両側を同時に入れたときだけ大きく負けます。\n"
                    "右のグラフが原因の手がかりです。ゼロからの学習で、GFA ありは学習の初めに正しく復元できる点の割合が低く（学習の 4 分の 1 の時点で 52% 対 80%）、潜在表現のビットも少ない状態でした。復号側の GFA が文脈だけで当てにいき、潜在表現を使い始めるのが遅れたように見えます。VAE の posterior collapse に似た現象です。\n"
                    "そこで、学習済みの GFA なしのモデルに GFA を足して学習を続けました。比較相手は、GFA なしのまま同じだけ学習を続けたモデルです。下の 4 本のとおり、距離で選ぶ形と学習で選ぶ形の 2 種類、それぞれ 2 回の学習のすべてで勝ち、学習で選ぶ形が −2.92% / −2.63% で最良でした。比較相手どうしの差は 0.07% なので、差は十分大きいです。",
                    "Transform-side results. Bars show the change of validation loss (bits + 32 × reconstruction error); right is better.\n"
                    "Top three: training from scratch. GFA on both sides, as in GLIC, is 7.64% worse than no GFA. Split by side, decoder-only "
                    "is about equal and encoder-only is even 1.13% better. Only both sides together lose badly.\n"
                    "The right chart hints at the cause: from scratch, the GFA model recovers fewer points early (52% vs 80% a quarter of "
                    "the way in) and spends fewer latent bits. The decoder-side GFA seems to guess from context and starts using the latent "
                    "late, like posterior collapse in VAEs.\n"
                    "So we added GFA to a trained no-GFA model and continued training, against a model that continues without GFA for the "
                    "same steps. Bottom four: both variants (by distance, by learned score) win in both runs; the learned score is best at "
                    "−2.92% / −2.63%. The two reference models differ by only 0.07%, so the gap is clear."))
    cats = [d.t("ゼロから：両側", "Scratch: both sides"), d.t("ゼロから：復号側だけ", "Scratch: decoder only"),
            d.t("ゼロから：符号化側だけ", "Scratch: encoder only"), d.t("学習済みから：距離で選ぶ（1 回目）", "Trained: by distance (run 1)"),
            d.t("学習済みから：距離で選ぶ（2 回目）", "Trained: by distance (run 2)"), d.t("学習済みから：学習で選ぶ（1 回目）", "Trained: learned (run 1)"),
            d.t("学習済みから：学習で選ぶ（2 回目）", "Trained: learned (run 2)")]
    bar_chart(s, 0.62, 1.4, 7.3, 4.4, cats, [-7.64, -0.66, 1.13, 2.13, 2.00, 2.92, 2.63],
              [GREY_M, GREY_M, GREY, MAROON_L, MAROON_L, MAROON, MAROON], fmt=BD_FMT, vmin=-9.5, vmax=4.2, size=12)
    text(s, 0.62, 5.82, 7.3, 0.7, [d.t("検証の損失の変化（右ほど良い）。ゼロから：GFA なし（同じ学習量）比。学習済みから：GFA なしのまま同じだけ学習を続けたモデル比。α = 32",
                                      "Change of validation loss (right is better). Scratch: vs no GFA, same training. Trained: vs a model trained equally long without GFA. α = 32")],
         size=11, color=GREY)
    text(s, 8.2, 1.38, 4.5, 0.35, [d.t("ゼロからの学習：正しく復元できた点（%）", "From scratch: points recovered (%)")], size=13, bold=True)
    line_chart(s, 8.2, 1.7, 4.5, 2.65, ["1/4", "2/4", "3/4", d.t("最後", "end")],
               [(d.t("GFA なし", "No GFA"), [80.1, 81.3, 90.8, 91.5], GREY_M), (d.t("GFA 両側", "GFA both"), [52.3, 67.2, 88.9, 90.7], MAROON)],
               vmin=50, vmax=100, major=10)
    tagged(s, d, 8.2, 4.5, 4.5, [
        ("fact", d.t("学習済みから足すと 2 種類 × 2 回すべてで勝つ（比較相手どうしの差 0.07%）", "Added to a trained model, both variants win in both runs (references differ by 0.07%)")),
        ("insight", d.t("両側の GFA を同時にゼロから学ぶと、潜在表現を使い始めるのが遅れる（posterior collapse 様）", "Both-side GFA from scratch delays use of the latent (posterior-collapse-like)"))], size=13)


def s_tr_discuss(d: Deck):
    s = d.slide(d.t("③ 考察：変換型の土台はまだ ELiC に遠い → 確率モデルを改良する", "③ Discussion: the transform base is still far from ELiC → improve its prior"),
                d.t("ただし、変換型には大きな課題があります。左は 1 点あたりのビットの内訳で、灰色が ELiC で送る 13 bit までの骨格、青が ELiC で送る細かい 3 レベル、赤が変換型の潜在表現です。\n"
                    "ELiC は合計 12.04 bpp で可逆に送ります。変換型は GFA を足しても約 15 bpp で、しかも正しく復元できる点は約 93%、つまり非可逆です。ビットが多くて品質も低いので、D1 を測るまでもなく ELiC を下回っています。GFA の 2〜3% の改善は、この差に比べると小さいです。\n"
                    "原因として、潜在表現の確率モデルが文脈を使わず、復号側がすでに持っている骨格を使えていないことを考えています。そこで、骨格から潜在表現の平均と幅を予測するガウス型の確率モデル（さらに市松模様の 2 段）を実装しました。\n"
                    "短い試行で、条件づけた確率モデルは学習の初めに潜在表現を潰しやすいことが分かりました。ビットの重みを 0 から少しずつ上げる方法（VAE の KL annealing と同じ）で防げることを確かめています。どこまで差が縮むかは、これから確かめます。",
                    "But the transform codec has a big issue. Left: bits per point, broken down. Grey is the 13-bit skeleton sent by ELiC, "
                    "blue ELiC's finest three levels, red the transform's latent.\n"
                    "ELiC needs 12.04 bpp in total, losslessly. The transform codec needs about 15 bpp even with GFA and recovers about 93% of "
                    "points, i.e. it is lossy. More bits and lower quality: it loses to ELiC without even measuring D1. GFA's 2–3% gain is "
                    "small against this gap.\n"
                    "We attribute this to the latent prior, which uses no context and ignores the skeleton the decoder already has. So we "
                    "implemented a Gaussian prior whose mean and scale are predicted from the skeleton, optionally with a two-pass "
                    "checkerboard.\n"
                    "Short trials showed that the conditioned prior tends to collapse the latent early in training; ramping the bit weight "
                    "up from zero (like KL annealing in VAEs) prevents it. How much of the gap it closes is still to be measured."))
    rows = [(d.t("ELiC（可逆）", "ELiC (lossless)"), 7.15, BLUE, d.t("可逆", "lossless")),
            (d.t("変換型、GFA なし", "Transform, no GFA"), 10.28, MAROON_L, "91.5%"),
            (d.t("+ GFA、距離で選ぶ", "+ GFA, by distance"), 10.23, MAROON, "93.3%"),
            (d.t("+ GFA、学習で選ぶ", "+ GFA, learned"), 10.07, MAROON, "93.2%")]
    sk = 4.89
    x0, scale = 3.05, 3.4 / 16
    y = 1.85
    text(s, 0.62, 1.38, 7.0, 0.35, [d.t("1 点あたりのビット（16 bit、目安）", "Bits per point (16-bit, approx.)")], size=13, bold=True)
    for lab, v, c, q in rows:
        text(s, 0.62, y, 2.35, 0.55, [lab], size=13, anchor=MSO_ANCHOR.MIDDLE)
        box(s, x0, y + 0.1, sk * scale - 0.02, 0.36, fill=GREY_M, line=None)
        box(s, x0 + sk * scale, y + 0.1, v * scale, 0.36, fill=c, line=None)
        text(s, x0 + (sk + v) * scale + 0.08, y + 0.02, 1.4, 0.5, [{"t": f"{sk + v:.2f} bpp", "bold": True, "size": 13},
                                                                    {"t": q, "size": 11, "color": GREY_D}], size=13)
        y += 0.75
    text(s, 0.62, y + 0.05, 7.0, 0.6, [{"t": [("■ ", {"color": GREY_M}), (d.t("骨格（13 bit まで、ELiC）  ", "skeleton (≤13 bit, ELiC)  "), {}),
                                              ("■ ", {"color": BLUE}), (d.t("細かい 3 レベル（ELiC）  ", "finest 3 levels (ELiC)  "), {}),
                                              ("■ ", {"color": MAROON}), (d.t("潜在表現（変換型）", "latent (transform)"), {})], "size": 12}], size=12, color=GREY_D)
    text(s, 0.62, y + 0.45, 7.0, 0.35, [d.t("GFA は学習済みのモデルに足したもの。右の数字の下段：4 mm の格子で正しく復元できた点の割合",
                                           "GFA added to a trained model. Lower figure: share of points recovered on the 4 mm grid")],
         size=11, color=GREY)
    tagged(s, d, 7.95, 1.45, 4.75, [
        ("fact", d.t("変換型はビットが多く、しかも非可逆 → 品質を測るまでもなく ELiC を下回る", "More bits and lossy → below ELiC without measuring quality")),
        ("insight", d.t("潜在表現の確率モデルが文脈を使わず、復号側が持つ骨格を使えていない", "The latent prior uses no context and ignores the skeleton the decoder has")),
        ("hyp", d.t("骨格で条件づけたガウス型の確率モデル（+ 市松模様の 2 段）で差を縮められるはず", "A skeleton-conditioned Gaussian prior (+ checkerboard) should close the gap")),
        ("fact", d.t("短い試行：条件づけた確率モデルは学習の初めに潜在表現を潰しやすい → ビットの重みを 0 から上げると防げる",
                     "Short trials: the conditioned prior tends to collapse the latent early → ramping the bit weight from zero prevents it")),
        ("untested", d.t("どこまで差が縮むかは未検証", "How much of the gap it closes is untested"))], size=13, gap=0.1)


def s_cost(d: Deck):
    s = d.slide(d.t("計算コスト：計算量は点数に比例、ただし今は ELiC の約 3〜5 倍", "Compute: linear in the number of points, but 3–5× ELiC today"),
                d.t("計算コストです。左は最初の実装での推論時間（ネットワーク部分）で、ELiC の 57 ms に対し、GFA 入りは 194〜279 ms、約 3〜5 倍でした。グラフを 2 か所で共有すると 185〜232 ms です。最良の組み合わせの時間は、まだ測っていません。\n"
                    "計算量の面では、GFA-3D は候補を窓で絞ってから選ぶので、点の数 N に比例します。全部の点どうしを比べると N² で、12 万点では 140 億組になるので、候補を絞るという GLIC の考え方そのものが計算を抑えています。\n"
                    "時間の内訳を見ると、集約（82 ms）と候補づくり（38 ms）が大半です。集約は近傍の特徴をメモリから集める処理が中心なので、専用のカーネルにまとめれば大きく縮むと見ています。\n"
                    "右は他手法の論文の値です。ELiC と RENO は約 0.1 秒、TopNet は復号に平均約 22 分かかり、AnyPcc は ELiC の約 2〜5 倍、ELiCv2 は ELiC と同程度か速いです。GPU が違うので目安ですが、TopNet より大幅に速く、AnyPcc と同程度、ELiCv2 には速さで負けている、というのが今の位置です。",
                    "Compute cost. Left: inference time of the network part in our first implementation: 57 ms for ELiC vs 194–279 ms with "
                    "GFA, about 3–5×; sharing the graph between the two sites gives 185–232 ms. The best combination has not been timed yet.\n"
                    "In complexity, GFA-3D narrows candidates with windows before choosing, so it is linear in the number of points N. "
                    "All-pairs comparison is N², 14 billion pairs for 120k points; narrowing first is exactly what keeps GLIC's idea cheap.\n"
                    "By breakdown, most time goes to aggregation (82 ms) and building candidates (38 ms). Aggregation is mostly gathering "
                    "neighbour features from memory, so fused kernels should cut it substantially.\n"
                    "Right: values from the papers. ELiC and RENO take about 0.1 s; TopNet needs about 22 minutes on average to decode; "
                    "AnyPcc about 2–5× ELiC; ELiCv2 is as fast as ELiC or faster. GPUs differ, so this is a guide: we are far faster than "
                    "TopNet, similar to AnyPcc, and slower than ELiCv2."))
    text(s, 0.62, 1.38, 5.2, 0.35, [d.t("推論の時間（ネットワーク部分、最初の実装）", "Inference time (network part, first implementation)")], size=13, bold=True)
    bar_chart(s, 0.62, 1.7, 5.2, 2.75, ["ELiC", d.t("+ GFA\n（kNN）", "+ GFA\n(kNN)"), d.t("+ GFA\n（類似度）", "+ GFA\n(similarity)"),
                                         d.t("+ GFA（類似度\n+ 適応的な数）", "+ GFA (similarity\n+ adaptive count)")],
              [57, 194, 234, 279], [GREY_M, MAROON_L, MAROON, MAROON], fmt='0" ms"', horizontal=False, vmin=0, vmax=330, size=12, gap=70)
    text(s, 0.62, 4.45, 5.2, 0.5, [d.t("1 フレーム、半精度、近傍 12 点。グラフを 2 か所で共有すると 185〜232 ms",
                                      "1 frame, half precision, 12 neighbours. Sharing the graph between the two sites: 185–232 ms")],
         size=11, color=GREY)
    tagged(s, d, 0.62, 5.0, 5.2, [
        ("fact", d.t("GFA-3D は O(N·M)（候補 M ≈ 30）。全点どうしは O(N²)：12 万点で 1.4×10¹⁰ 組", "GFA-3D is O(N·M), M ≈ 30; all-pairs is O(N²): 1.4×10¹⁰ pairs for 120k points")),
        ("insight", d.t("時間の大半は集約（82 ms、近傍の特徴を集める処理）と候補づくり（38 ms）→ 専用カーネルで短縮できる見込み",
                        "Most time: aggregation (82 ms, mostly gathering neighbour features) and candidates (38 ms) → fused kernels")),
        ("untested", d.t("最良の組み合わせ（2 層 + 市松模様）の時間は未測定", "The best combination (2 layers + checkerboard) is not timed yet"))], size=12, gap=0.06)
    rows = [[d.t("手法", "Method"), d.t("符号化 / 復号", "Encode / decode"), d.t("条件", "Setting")],
            ["ELiC", d.t("0.121 / 0.111 秒", "0.121 / 0.111 s"), d.t("論文、RTX 3090", "paper, RTX 3090")],
            ["RENO", d.t("0.124 / 0.120 秒", "0.124 / 0.120 s"), d.t("同上（ELiC の論文の実測）", "same (ELiC paper)")],
            ["TopNet", d.t("1.06 秒 / 1306 秒", "1.06 s / 1306 s"), d.t("同上", "same")],
            ["AnyPcc", d.t("ELiC の約 2〜5 倍", "~2–5× ELiC"), d.t("論文・ELiCv2 の実測（要確認）", "papers incl. ELiCv2 (to verify)")],
            ["ELiCv2", d.t("ELiC と同程度か速い", "≈ ELiC or faster"), d.t("Jetson Thor（要確認）", "Jetson Thor (to verify)")],
            [d.t("GFA-3D（本研究）", "GFA-3D (ours)"), d.t("ELiC の約 3〜5 倍（最適化前）", "~3–5× ELiC (unoptimised)"), d.t("ネットワーク部分", "network part")]]
    table(s, 6.15, 1.4, 6.55, rows, [1.8, 2.45, 2.3], size=12, row_h=0.5, highlight=(6,))
    text(s, 6.15, 5.0, 6.55, 0.9, [d.t("TopNet の復号は 1 フレーム平均約 22 分（16 bit では約 39 分）。論文ごとに GPU が違うので目安",
                                      "TopNet decodes in ~22 min per frame on average (~39 min at 16-bit). GPUs differ between papers: a guide only")],
         size=12, color=GREY_D)


def s_evolution(d: Deck):
    s = d.slide(d.t("試行錯誤の流れ（11/17 → 12/1）", "How the work evolved (11/17 → 12/1)"),
                d.t("ここまでの試行錯誤を時系列でまとめます。\n"
                    "11/17〜18：まず点の並びを測り、細かいレベルでは窓が空だと分かりました。ELiC を試験台に選び、GFA-3D を設計しました。このとき、学習済みのモデルに足して短く学習する簡易な比べ方をやめ、どの構成もゼロから同じ条件で学習して比べると決めました。\n"
                    "11/20：1 巡目で、距離で選ぶ方が類似度より強く、適応的な近傍数は差がないと分かりました。\n"
                    "11/21〜24：2 巡目で、学習で選ぶ形と、ELiCv2 の市松模様が効くと分かり、補正にも効きました。ここで、GLIC 本来の使い方である変換側も試すことにしました。\n"
                    "11/25〜28：組み合わせで最良の −8.44%、補正で D1 −15% に達しました。一方、変換型は損失の重みの尺度の問題で潜在表現が潰れ、α を見直しました。\n"
                    "11/29〜12/1：変換型でゼロからは負けましたが、原因を切り分けて、学習済みから足すと勝つことを 2 回の学習で確かめました。\n"
                    "教訓は下の 2 つです。",
                    "The trial and error so far, in time order.\n"
                    "17–18 Nov: we measured the point layout and found empty windows at fine levels, chose ELiC as the testbed and designed "
                    "GFA-3D. We dropped quick add-on fine-tuning comparisons in favour of from-scratch training of every variant under "
                    "identical conditions.\n"
                    "20 Nov: the first round showed distance beats similarity and an adaptive neighbour count makes no difference.\n"
                    "21–24 Nov: the second round found the learned score and ELiCv2's checkerboard order, and GFA also helped refinement. We "
                    "then decided to test GLIC's own usage, the transform side, as well.\n"
                    "25–28 Nov: combinations reached −8.44% and refinement D1 −15%. The transform codec's latent collapsed because of the "
                    "loss scale, so we recalibrated α.\n"
                    "29 Nov–1 Dec: from scratch the transform with GFA lost; after isolating the cause, adding GFA to a trained model won, "
                    "confirmed with two training runs.\n"
                    "Two lessons at the bottom."))
    ev = [("11/17–18", d.t("測る・決める", "Measure, decide"), [d.t("細かいレベルの窓は空", "empty windows at fine levels"), d.t("ELiC を試験台に、GFA-3D を設計", "ELiC testbed, GFA-3D design"), d.t("比べ方：ゼロから同じ条件", "compare: from scratch, same setup")]),
          ("11/20", d.t("1 巡目", "Round 1"), [d.t("距離 > 類似度", "distance > similarity"), d.t("適応的な近傍数は差なし", "adaptive count: no effect")]),
          ("11/21–24", d.t("2 巡目", "Round 2"), [d.t("学習で選ぶ −5.02%", "learned score −5.02%"), d.t("市松模様と合わせて 約 −7%", "with checkerboard ~−7%"), d.t("補正にも効く", "helps refinement")]),
          ("11/24", d.t("方針", "Direction"), [d.t("GLIC 本来の使い方（変換側）も試す", "also test GLIC's own use (transform side)")]),
          ("11/25–28", d.t("組み合わせ", "Combine"), [d.t("最良 −8.44%", "best −8.44%"), d.t("補正 D1 −15%", "refinement D1 −15%"), d.t("変換型は α = 1 で崩壊", "transform collapses at α = 1")]),
          ("11/29–12/1", d.t("変換側", "Transform"), [d.t("ゼロからは負け", "loses from scratch"), d.t("学習済みからは勝ち", "wins from trained"), d.t("骨格の確率モデルを実装", "skeleton prior implemented")])]
    x0, step = 0.62, 2.03
    line(s, x0 + 0.2, 2.2, x0 + 5 * step + 1.6, 2.2, color=GREY_M, w=2.0)
    for i, (dt, h, items) in enumerate(ev):
        x = x0 + i * step
        oval(s, x + 0.2, 2.2, 0.11, fill=MAROON, line=WHITE, lw=1.5)
        text(s, x, 1.45, 1.95, 0.4, [dt], size=14, bold=True, color=MAROON)
        text(s, x, 2.45, 1.95, 0.4, [h], size=15, bold=True)
        bullets(s, x - 0.05, 2.9, 1.98, 2.0, items, size=12, space=3)
    box(s, 0.62, 5.05, 12.1, 1.45, fill=PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    tag(s, d, 0.8, 5.17, "insight")
    bullets(s, 0.75, 5.5, 11.8, 1.0, [
        d.t("簡易な比べ方をやめ、ゼロから同じ条件で比べたことで、判断がぶれなくなった（学習をやり直しても差は 0.5 pt 以内）",
            "Switching from quick add-on comparisons to identical from-scratch training made decisions stable (re-training varies by < 0.5 pt)"),
        d.t("負けた結果（変換型）も、原因を切り分けると勝ちに変わった。早く見切らないことが効いた", "A loss (transform side) turned into a win once its cause was isolated: not closing early paid off")], size=13, space=2)


def s_issues(d: Deck):
    s = d.slide(d.t("現状の課題", "Open issues"),
                d.t("現状の課題です。ラベルで確かさを区別しています。\n"
                    "1 つ目は速さで、最適化前の実装では ELiC の約 3〜5 倍かかっています。実時間級を主張するには、専用カーネルや辺・レベルの削減が必要です。\n"
                    "2 つ目と 3 つ目は評価の課題です。比較は推定ビットで行っていて、学習済みの重みで実際の符号量が推定と一致するかは、まだ確かめていません。また、最終評価として、テストセットでの長い学習、実際のビット列、速度、G-PCC の版と設定を明記した比較が残っています。\n"
                    "4 つ目、最良の −8.44% はまだ学習 1 回の結果なので、学習をやり直して再現性を確かめます。\n"
                    "5 つ目、変換側は土台が ELiC から遠く、GFA 入りはメモリの都合で 45° の扇形に切って学習しています。\n"
                    "6 つ目、SOTA の手法との比較は、学習量、評価フレーム、比べる相手が違うので、今は目安にとどまります。",
                    "Open issues, with labels for how certain each is.\n"
                    "First, speed: the unoptimised implementation takes about 3–5× ELiC; a real-time claim needs fused kernels and fewer "
                    "edges or levels.\n"
                    "Second and third, evaluation: comparisons use estimated bits, and we have not yet confirmed that real coding with "
                    "trained weights matches. The final evaluation is also open: longer training on the test set, real bitstreams, speed, "
                    "and G-PCC comparisons with stated version and settings.\n"
                    "Fourth, the best −8.44% comes from a single training run; we will re-train to check it.\n"
                    "Fifth, the transform base is far from ELiC, and with GFA it trains on 45-degree sectors for memory.\n"
                    "Sixth, comparisons with state-of-the-art methods are only guides, since training budget, frames and baselines differ."))
    items = [("fact", d.t("速さ：最適化前で、ネットワーク部分が ELiC の約 3〜5 倍 → 専用カーネル、辺・レベルの削減", "Speed: network part ~3–5× ELiC, unoptimised → fused kernels, fewer edges / levels")),
             ("untested", d.t("実際の符号化：学習済みの重みで「実際の符号量 ≈ 推定」を未確認", "Real coding: 'real ≈ estimated bits' unchecked with trained weights")),
             ("untested", d.t("最終評価：テストセットでの長い学習、実際のビット列、速度。G-PCC との比較は版と設定を明記", "Final evaluation: longer training on the test set, real bitstreams, speed; G-PCC version / settings stated")),
             ("fact", d.t("最良の −8.44% はまだ学習 1 回 → 学習をやり直して再現性を確かめる", "The best −8.44% is from one training run → re-train to confirm")),
             ("fact", d.t("変換側：土台が ELiC に遠い。GFA 入りはメモリのため 45° の扇形で学習", "Transform side: base far from ELiC; GFA version trains on 45° sectors (memory)")),
             ("insight", d.t("SOTA との比較は目安（学習量・評価フレーム・比べる相手が違う）", "SOTA comparisons are rough (budget, frames, baselines differ)"))]
    y = 1.5
    for i, (k, txt) in enumerate(items):
        box(s, 0.62, y - 0.06, 12.1, 0.72, fill=PANEL if i % 2 == 0 else WHITE, line=None)
        tag(s, d, 0.8, y + 0.12, k, w=tag_w(d))
        text(s, 1.85 if d.lang == "ja" else 2.15, y, 10.6, 0.6, [txt], size=15, anchor=MSO_ANCHOR.MIDDLE)
        y += 0.82


def s_next(d: Deck):
    s = d.slide(d.t("今後の方針：3 つの方向で進める", "Next steps: three directions"),
                d.t("今後の方針です。3 つの方向で並行して進めます。\n"
                    "1 つ目は集約そのものを強くする方向です。単独で最良だった学習で選ぶ形を、GLIC 並みの近傍数（48〜64）で試すことや、予測の不確かさや走査の飛びで近傍数を配ることを試します。距離の測り方（向きによる重み、球面座標）や、球面の位置符号化も候補です。\n"
                    "2 つ目は GLIC が効く土台にする方向です。骨格で条件づけた確率モデルに、学習済みから GFA を足す形を試します。ほかに、補正に小さな潜在表現を送る形（GRASP-Net 型）や、粗いレベルは可逆、細かいレベルだけ変換するハイブリッドも候補です。\n"
                    "3 つ目は、GLIC 以外の改良で土台そのものを強くする方向です。5×5×5 の畳み込みや市松模様と GFA の組み合わせ、1 レベルをより多くの段に分けて符号化すること、細かいレベルの特徴を粗い密な格子で計算することを考えています。\n"
                    "下は次回までと、その先の予定です。表現やアーキテクチャを一から組み直す大きな見直しは、仮説と実験の繰り返しを優先したうえで、その先で検討します。",
                    "Next steps, in three directions in parallel.\n"
                    "First, a stronger aggregation: try the learned score, our best single variant, with GLIC-like 48–64 neighbours; "
                    "allocate neighbours by prediction uncertainty or by range jumps along the scan; also other distance measures "
                    "(direction-weighted, spherical) and spherical position encoding.\n"
                    "Second, a base where GLIC works: add GFA from a trained model on top of the skeleton-conditioned prior; candidates also "
                    "include sending a small latent to the refinement network (GRASP-Net style) and a hybrid with lossless coarse levels "
                    "and transform-coded fine levels.\n"
                    "Third, a stronger base through GLIC-independent changes: combining GFA with 5×5×5 kernels and the checkerboard order, "
                    "more coding stages per level, and computing sparse fine-level features on a coarse dense grid.\n"
                    "Bottom: what comes by the next report and after. A full redesign of representation and architecture comes later, "
                    "after the hypothesis-driven experiments."))
    lanes = [(d.t("集約を強くする", "Stronger aggregation"), d.t("GLIC の考え方を伸ばす", "extend GLIC's idea"),
              [d.t("学習で選ぶ形を GLIC 並みの近傍数（48〜64）に", "learned score with 48–64 neighbours, like GLIC"),
               d.t("予測の不確かさ・走査の飛びで近傍数を配る", "allocate by uncertainty or range jumps"),
               d.t("距離の測り方（向き・球面）、球面の位置符号化", "distance measures (direction, spherical), spherical position encoding")]),
             (d.t("GLIC が効く土台にする", "A base where GLIC works"), d.t("変換型・補正を強くする", "stronger transform and refinement"),
              [d.t("骨格の確率モデル + GFA（学習済みから）", "skeleton prior + GFA (from trained)"),
               d.t("補正に小さな潜在表現（GRASP-Net 型）", "small latent for refinement (GRASP-Net style)"),
               d.t("粗いレベルは可逆、細かいだけ変換", "lossless coarse, transform-coded fine levels")]),
             (d.t("土台そのものを強くする", "A stronger base"), d.t("GLIC 以外の改良", "GLIC-independent changes"),
              [d.t("5×5×5 の畳み込み・市松模様と GFA の組み合わせ", "GFA with 5×5×5 kernels and checkerboard order"),
               d.t("1 レベルをより多くの段で符号化", "more coding stages per level"),
               d.t("細かいレベルの特徴を粗い密な格子で計算", "fine features on a coarse dense grid")])]
    x = 0.62
    for h, sub, items in lanes:
        box(s, x, 1.4, 3.9, 3.25, fill=WHITE, line=GREY_L, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
        box(s, x, 1.4, 3.9, 0.75, txt=[{"t": h, "size": 16, "bold": True, "color": WHITE}, {"t": sub, "size": 12, "color": WHITE}],
            fill=MAROON, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        tag(s, d, x + 0.15, 2.3, "hyp", w=tag_w(d))
        bullets(s, x + 0.1, 2.65, 3.7, 1.95, items, size=14, space=4)
        x += 4.1
    plan = [(d.t("次回まで", "By the next report"), [d.t("最良の形の再現性（学習のやり直し）と処理時間", "re-train and time the best model"),
                                                    d.t("骨格の確率モデルで、変換型の差がどこまで縮むか", "how far the skeleton prior closes the transform gap"),
                                                    d.t("5×5×5 の畳み込みと GFA の組み合わせ", "GFA combined with 5×5×5 kernels")]),
            (d.t("その先", "After that"), [d.t("最終評価：テストセット、実際の符号化、速度", "final evaluation: test set, real coding, speed"),
                                           d.t("表現・アーキテクチャ全体の見直し", "rethink representation and architecture")])]
    x = 0.62
    for i, (h, items) in enumerate(plan):
        w = 6.6 if i == 0 else 5.35
        box(s, x, 4.85, w, 1.55, fill=TINT if i == 0 else PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
        text(s, x + 0.15, 4.9, w - 0.3, 0.35, [h], size=14, bold=True, color=MAROON)
        bullets(s, x + 0.1, 5.25, w - 0.25, 1.1, items, size=13, space=2)
        if i == 0:
            arrow_r(s, x + w + 0.03, 5.62, 0.1)
        x += w + 0.15


def s_conclusion(d: Deck):
    s = d.slide(d.t("まとめ", "Summary"),
                d.t("まとめです。\n"
                    "1 つ目、疎な LiDAR では、予測の手がかりは固定の窓の外、走査に沿った近傍にあります。\n"
                    "2 つ目、GLIC の考え方を LiDAR 向けに作り直した GFA-3D で、予測側のビットを −8.44%、補正の D1 を −15.13% 改善しました。GLIC の部品をそのまま移すと効かず、走査に合わせた候補、幾何や学習したスコアによる選別、相対位置が効きました。\n"
                    "3 つ目、GLIC 本来の変換側でも、学習済みのモデルに足すと −2.0〜−2.9% 効きました。ただし土台の改良が先です。\n"
                    "4 つ目、次は速さ、実際の符号化と最終評価、土台の改良です。引き続き、見切らずに仮説と実験を繰り返します。\n"
                    "以上です。ご質問やご意見をお願いします。",
                    "To summarise.\n"
                    "One: in sparse LiDAR the useful context lies outside the fixed window, along the scan.\n"
                    "Two: GFA-3D, GLIC's idea rebuilt for LiDAR, cuts bits by 8.44% on the prediction side and improves D1 by 15.13% in "
                    "refinement. GLIC's parts moved over unchanged did not help; scan-aware candidates, geometric or learned selection and "
                    "relative geometry did.\n"
                    "Three: on GLIC's own transform side, adding GFA to a trained model gives −2.0 to −2.9%, but the base must improve "
                    "first.\n"
                    "Four: next come speed, real coding and the final evaluation, and the base. We keep iterating hypotheses and "
                    "experiments without closing directions early.\n"
                    "Thank you; questions and comments are welcome."))
    items = [d.t("疎な LiDAR では、予測の手がかりは固定の窓の外（走査に沿った近傍）にある", "In sparse LiDAR, the useful context lies outside the fixed window, along the scan"),
             d.t("GFA-3D（走査に沿った候補 + 幾何や学習で選ぶ + 相対位置）で、予測側のビット −8.44%、補正の D1 −15.13%", "GFA-3D (scan-aware candidates, geometric / learned selection, relative geometry): bits −8.44%, refinement D1 −15.13%"),
             d.t("GLIC 本来の変換側でも、学習済みのモデルに足すと −2.0〜−2.9%。ただし土台の改良が先", "On GLIC's own transform side, −2.0 to −2.9% when added to a trained model; the base must improve first"),
             d.t("次は速さ・実際の符号化と最終評価・土台の改良。見切らずに仮説と実験を繰り返す", "Next: speed, real coding and final evaluation, the base. Keep iterating without closing early")]
    y = 1.6
    for i, txt in enumerate(items):
        oval(s, 1.05, y + 0.38, 0.32, fill=MAROON)
        text(s, 0.73, y + 0.12, 0.64, 0.55, [str(i + 1)], size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 1.65, y, 11.0, 0.8, [txt], size=18, anchor=MSO_ANCHOR.MIDDLE)
        y += 1.15


def s_app_results(d: Deck):
    s = d.slide(d.t("補足：主な構成の結果（KITTI、ELiC 比）", "Appendix: results of the main variants (KITTI, vs ELiC)"),
                d.t("補足として、主な構成の結果をまとめた表です。BD-rate は ELiC との比で、2 回学習したものは平均です。各レートの列は 1 回目の学習での bpp の変化で、ELiC の行だけは bpp そのものです。質問への回答用に置いています。",
                    "Appendix: results of the main variants. BD-rate is relative to ELiC, averaged where there are two training runs. The "
                    "per-rate columns give the bpp change in the first run; the ELiC row shows bpp itself. Kept for questions."))
    R = [(d.t("ELiC（基準、bpp）", "ELiC (reference, bpp)"), "±0", "12.043", "7.145", "2.927", "3"),
         (d.t("kNN（直交座標）", "kNN, Cartesian"), "−2.25%", "−4.61%", "−1.99%", "−0.12%", "2"),
         (d.t("走査候補、類似度で選ぶ（GLIC どおり）", "Scan cand., by similarity (GLIC)"), "−3.39%", "−6.76%", "−3.07%", "−0.55%", "2"),
         (d.t("kNN + 球面座標", "kNN + spherical"), "−3.88%", "−7.75%", "−3.35%", "−0.61%", "2"),
         (d.t("走査候補、距離で選ぶ", "Scan cand., by distance"), "−4.05%", "−8.62%", "−3.46%", "−0.54%", "2"),
         (d.t("走査候補、学習したスコアで選ぶ", "Scan cand., by learned score"), "−5.02%", "−9.84%", "−4.29%", "−0.69%", "1"),
         (d.t("走査候補、全候補に重み（選ばない）", "Scan cand., soft weights"), "−4.93%", "−9.46%", "−4.24%", "−0.89%", "1"),
         (d.t("距離で選ぶ、近傍 24 点", "By distance, 24 neighbours"), "−4.78%", "−9.07%", "−4.23%", "−0.87%", "1"),
         (d.t("距離で選ぶ、粗いレベル（512 mm）からも", "By distance, also from 512 mm level"), "−4.81%", "−8.83%", "−3.93%", "−1.52%", "1"),
         (d.t("距離で選ぶ × 2 層", "By distance × 2 layers"), "−6.01%", "−11.78%", "−5.01%", "−0.92%", "1"),
         (d.t("ELiC + 市松模様", "ELiC + checkerboard"), "−2.30%", "−1.28%", "−2.39%", "−3.22%", "1"),
         (d.t("距離で選ぶ + 市松模様", "By distance + checkerboard"), "−7.11%", "−10.20%", "−6.48%", "−4.26%", "2"),
         (d.t("学習で選ぶ + 市松模様 + 粗いレベル + 子への特徴", "Learned + checkerb. + coarse levels + child features"), "−8.27%", "−11.73%", "−7.66%", "−5.32%", "1"),
         (d.t("距離で選ぶ × 2 層 + 市松模様（最良）", "By distance × 2 layers + checkerb. (best)"), "−8.44%", "−12.89%", "−7.75%", "−4.50%", "1"),
         (d.t("ELiC + 市松模様 + 5×5×5（GFA なし）", "ELiC + checkerb. + 5×5×5 (no GFA)"), "−5.12%", "−6.25%", "−5.20%", "−3.88%", "1"),
         (d.t("ELiC-Large（幅 2 倍、GFA なし）", "ELiC-Large (2× width, no GFA)"), "−4.97%", "−6.11%", "−5.48%", "−3.28%", "1")]
    rows = [[d.t("構成", "Variant"), "BD-rate", "16 bit", "14 bit", "12 bit", d.t("学習回数", "runs")]] + [list(r) for r in R]
    table(s, 0.62, 1.35, 12.1, rows, [5.1, 1.4, 1.4, 1.4, 1.4, 1.4], size=12, row_h=0.31, highlight=(14,), align_right_cols=(1, 2, 3, 4, 5))


def s_app_terms(d: Deck):
    s = d.slide(d.t("補足：用語", "Appendix: terminology"),
                d.t("補足として、スライドで使った用語の意味をまとめています。",
                    "Appendix: the terms used in the slides."))
    rows = [[d.t("用語", "Term"), d.t("意味", "Meaning")],
            [d.t("格子の間隔", "grid spacing"), d.t("座標を丸める間隔。4 / 16 / 64 mm → 座標は 16 / 14 / 12 bit", "quantisation step; 4 / 16 / 64 mm → 16 / 14 / 12-bit coordinates")],
            [d.t("レベル（箱の大きさ）", "level (box size)"), d.t("八分木の深さ。細かいレベルほど箱が小さい（最も細かい親の箱は 8 mm）", "octree depth; finer levels have smaller boxes (finest parents: 8 mm)")],
            [d.t("占有コード", "occupancy code"), d.t("8 つの子のどれに点があるかを表す 8 bit。ELiC は 4 bit ずつ 2 段で予測", "8 bits for which children are occupied; ELiC predicts two 4-bit stages")],
            ["BD-rate", d.t("同じ品質に要るビットの増減。可逆どうしでは各レートの bpp 比の幾何平均", "bit change at equal quality; for lossless codecs the geometric mean of bpp ratios")],
            ["D1 / D2", d.t("点と点 / 点と面の距離による PSNR（非可逆の品質）", "point-to-point / point-to-plane PSNR (lossy quality)")],
            ["GFA-3D", d.t("GLIC の適応的なグラフ集約を、疎な 3 次元点群向けに作り直したモジュール", "GLIC's adaptive graph aggregation rebuilt for sparse 3-D point clouds")],
            [d.t("予測側・変換側・補正", "prediction / transform / refinement"), d.t("GFA-3D を入れる場所：確率の予測 / 符号化・復号の変換 / 復号後の位置の補正", "where GFA-3D goes: probability model / analysis-synthesis transforms / post-decoding")],
            [d.t("走査候補", "scan candidates"), d.t("点の並び（Morton 順と、方位角の列ごとの順）の窓から取る近傍の候補", "neighbour candidates from windows over Morton order and azimuth-column order")],
            [d.t("市松模様の符号化順", "checkerboard order"), d.t("8 つの子を 3 次元の市松模様で 2 組に分けて送る（ELiCv2）", "children sent in two 3-D checkerboard groups (ELiCv2)")],
            ["seed", d.t("学習の乱数。seed を変えて学習をやり直し、結果のばらつきを見る", "training randomness; re-training with another seed shows the spread")]]
    table(s, 0.62, 1.4, 12.1, rows, [3.0, 9.1], size=13, row_h=0.44, first_col_bold=True)


def s_app_caveats(d: Deck):
    s = d.slide(d.t("補足：評価の注意点", "Appendix: evaluation caveats"),
                d.t("補足として、数値を読むときの注意点です。推定ビットであること、学習のやり直しによるばらつき、G-PCC の基準の影響、SOTA との比較の条件の違い、変換側の比較の相手、扇形での学習、補正が非可逆であること、をまとめています。",
                    "Appendix: caveats for reading the numbers: estimated bits, the spread from re-training, the G-PCC anchor, differing "
                    "conditions in SOTA comparisons, what the transform-side comparison is against, sector crops, and the lossy nature of "
                    "refinement."))
    bullets(s, 0.62, 1.4, 12.1, 5.2, [
        d.t("ビットは推定値（交差エントロピー）。符号化して元に戻ることは確認済み、学習済みの重みでの符号量の一致は未確認",
            "Bits are estimated (cross-entropy). Encode → decode is verified to be exact; the code length with trained weights is not yet compared"),
        d.t("学習のやり直しによるばらつきは BD-rate で 0.3〜0.44 pt → 0.5 pt を超える差を意味のある差とみなす",
            "Re-training spreads BD-rate by 0.3–0.44 pt → differences above 0.5 pt count"),
        d.t("G-PCC 比は、G-PCC の設定だけで 7〜11%、版で 3〜4% 動く → 主な比較は ELiC との直接比較",
            "G-PCC ratios move by 7–11% with settings and 3–4% with version → main comparisons are against ELiC directly"),
        d.t("SOTA の目安（TopNet、AnyPcc、ELiCv2）は論文の値の換算。学習量・評価フレーム・基準が違う",
            "SOTA guides (TopNet, AnyPcc, ELiCv2) are converted paper values; budgets, frames and baselines differ"),
        d.t("変換側の「学習済みから足す」比較の相手は、GFA なしのまま同じだけ学習を続けたモデル",
            "The transform warm-start comparison is against a model trained equally long without GFA"),
        d.t("変換型はメモリのため 45° の扇形で学習・評価（どの構成も同じ）",
            "Transform codecs train and validate on 45° sectors for memory (same for all variants)"),
        d.t("補正の結果は非可逆。可逆の手法と比べるときは、相手にも同じ補正をかけて並べる",
            "Refinement results are lossy; compare lossless codecs with the same refinement applied")], size=17, space=12)


def build(lang: str, template: str, out: str):
    d = Deck(template, lang, date="2026/12/2", footer="Katto Lab. Waseda University")
    for f in (s_title, s_summary, s_background, s_problem, s_existing, s_glic, s_goal, s_overview, s_module, s_pred_setup,
              s_res1, s_res2, s_res3, s_res4, s_offset, s_tr_setup, s_tr_result, s_tr_discuss, s_cost, s_evolution, s_issues,
              s_next, s_conclusion, s_app_results, s_app_terms, s_app_caveats):
        f(d)
    d.save(out)
    print("wrote", out, len(d.prs.slides), "slides")


if __name__ == "__main__":
    template, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for lang in ("ja", "en"):
        build(lang, template, os.path.join(out_dir, f"progress_2026-12-02_{lang}.pptx"))
