"""Progress-report deck for the lab seminar of 2026-12-02 (Japanese and English), on the lab's slide template.

    python scripts/slides/build_progress_20261202.py <template.pptx> <out_dir>

The style follows the lab's own progress reports: short topic titles, a few large bullets typed into the template's
content box, paper figures, matplotlib plots and plain tables. Detailed numbers appear only on result slides, methods
are named by what they do, and the state of the experiment machine is left out.

Needs python-pptx, matplotlib and Pillow. Two figures come from the GLIC paper (arXiv 2603.25316): panel (a) of
Fig. 1 and of Fig. 2 (https://arxiv.org/html/2603.25316v1/sec/figs/teasor.png and method.png), cropped to
<out_dir>/assets/glic_fig1a.png and glic_fig2a.png. Plots are written to <out_dir>/figs/.
"""
from __future__ import annotations

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from pptx_kit import GREY, GREY_D, INK, WHITE, Deck, booktabs, box, cite, line, oval, picture, polyline, text  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches  # noqa: E402

RED = RGBColor(0xC0, 0x39, 0x2B)
PINK = RGBColor(0xFA, 0xDB, 0xD8)
BLUE = RGBColor(0x44, 0x72, 0xC4)
LIGHT_BLUE = RGBColor(0x9D, 0xC3, 0xE6)
EDGE = RGBColor(0x59, 0x59, 0x59)
GLIC_REF = "[1] GLIC: Adaptive Learned Image Compression with Graph Neural Networks, CVPR 2026 (arXiv 2603.25316)"


# =========================================================================================== plots
def _style(lang):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 13, "axes.grid": True, "grid.alpha": 0.35, "axes.axisbelow": True,
                         "savefig.dpi": 220, "savefig.bbox": "tight", "legend.fontsize": 12})
    if lang == "ja":
        from matplotlib import font_manager
        for f in glob.glob("/usr/share/fonts/**/NotoSansCJK-Regular.ttc", recursive=True)[:1]:
            font_manager.fontManager.addfont(f)              # not in matplotlib's cache by default
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
        plt.rcParams["axes.unicode_minus"] = False


def fig_isolated(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    vals = [7.1, 15.8, 30.8, 54.8, 88.1]
    bars = ax.bar(["128", "64", "32", "16", "8"], vals, color="tab:blue", width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_xlabel(d.t("ノードの箱の大きさ (mm)　→ 細かい", "box size of the node (mm)  → finer"))
    ax.set_ylabel(d.t("3×3×3 に他の点がない (%)", "no other point in 3×3×3 (%)"))
    fig.savefig(path)
    plt.close(fig)


def fig_levels(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    x = ["512", "256", "128", "64", "32", "16", "8"]
    ax.plot(x, [0.3, 0.1, 1.3, 3.2, 7.2, 13.1, 18.9], "o-", color="tab:red", label="GFA-3D")
    ax.plot(x, [3.0, 3.2, 3.0, 2.6, 1.3, -0.1, -0.5], "s-", color="tab:blue", label=d.t("市松模様", "checkerboard"))
    ax.plot(x, [3.2, 3.4, 4.9, 6.6, 9.3, 13.5, 17.7], "^-", color="tab:gray", label=d.t("両方", "both"))
    ax.set_xlabel(d.t("箱の大きさ (mm)　→ 細かい", "box size (mm)  → finer"))
    ax.set_ylabel(d.t("ELiC 比のビットの削減 (%)", "bit reduction vs. ELiC (%)"))
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def fig_refine(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    x = ["4", "8", "16", "32", "64"]
    ax.plot(x, [0.02, 0.20, 0.84, 1.31, 1.50], "s-", color="tab:gray", label=d.t("SparsePCGC（公式）", "SparsePCGC (official)"))
    ax.plot(x, [0.03, 0.36, 1.13, 1.63, 1.75], "o-", color="tab:blue", label=d.t("GFA なし", "no GFA"))
    ax.plot(x, [1.68, 2.09, 2.32, 2.27, 2.00], "^-", color="tab:red", label="+ GFA-3D")
    ax.set_xlabel(d.t("格子の間隔 (mm)", "grid spacing (mm)"))
    ax.set_ylabel(d.t("D1 PSNR の改善 (dB)", "D1 PSNR gain (dB)"))
    ax.set_ylim(0, 2.6)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_recovery(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = [25, 50, 75, 100]
    ax.plot(x, [80.1, 81.3, 90.8, 91.5], "s-", color="tab:gray", label=d.t("GFA なし", "no GFA"))
    ax.plot(x, [52.3, 67.2, 88.9, 90.7], "o-", color="tab:red", label=d.t("GFA（両側）", "GFA (both sides)"))
    ax.set_xticks(x)
    ax.set_ylim(45, 100)
    ax.set_xlabel(d.t("学習の進み (%)", "training progress (%)"))
    ax.set_ylabel(d.t("正しく復元できた点 (%)", "points recovered (%)"))
    ax.set_title(d.t("ゼロからの学習", "training from scratch"), fontsize=13)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_bits(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    names = [d.t("ELiC（可逆）", "ELiC (lossless)"), d.t("変換型", "Transform"), d.t("変換型 + GFA-3D", "Transform + GFA-3D")]
    y = [2, 1, 0]
    coarse, fine = 4.89, [7.15, 10.28, 10.07]
    ax.barh(y, [coarse] * 3, color="tab:gray", height=0.55, label=d.t("粗いレベル（ELiC）", "coarse levels (ELiC)"))
    ax.barh(y[0], fine[0], left=coarse, color="tab:blue", height=0.55, label=d.t("細かいレベル（ELiC）", "fine levels (ELiC)"))
    ax.barh(y[1:], fine[1:], left=coarse, color="tab:red", height=0.55, label=d.t("潜在表現（変換型）", "latent (transform)"))
    for yy, f in zip(y, fine):
        ax.text(coarse + f + 0.2, yy, f"{coarse + f:.1f}", va="center", fontsize=12)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 18)
    ax.set_xlabel(d.t("1 点あたりのビット（16 bit）", "bits per point (16-bit)"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2, fontsize=12, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def make_figs(d, out_dir):
    fd = os.path.join(out_dir, "figs")
    os.makedirs(fd, exist_ok=True)
    paths = {}
    for name, fn in (("isolated", fig_isolated), ("levels", fig_levels), ("refine", fig_refine),
                     ("recovery", fig_recovery), ("bits", fig_bits)):
        paths[name] = os.path.join(fd, f"{name}_{d.lang}.png")
        fn(d, paths[name])
    return paths


# =========================================================================================== diagrams
def block(s, x, y, w, h, label, kind="plain", size=14):
    style = {"plain": dict(fill=WHITE, line=EDGE, color=INK, bold=False),
             "gfa": dict(fill=RED, line=RED, color=WHITE, bold=True),
             "soft": dict(fill=PINK, line=RED, color=INK, bold=False)}[kind]
    return box(s, x, y, w, h, txt=label, lw=1.0, size=size, **style)


def arrow(s, x1, y1, x2, y2, color=EDGE):
    line(s, x1, y1, x2, y2, color=color, w=1.5, head=True)


def flow(s, x, y, labels, widths, kinds, h=0.75, gap=0.4, size=14):
    for i, (lab, w, k) in enumerate(zip(labels, widths, kinds)):
        block(s, x, y, w, h, lab, k, size=size)
        if i < len(labels) - 1:
            arrow(s, x + w + 0.04, y + h / 2, x + w + gap - 0.04, y + h / 2)
        x += w + gap


def block_arrow(s, x, y, w=0.42, h=0.34):
    sh = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = BLUE
    sh.line.fill.background()
    sh.shadow.inherit = False


def octree_figure(s, d, x, y):
    occ = {1: {(0, 0)}, 2: {(0, 1), (1, 1)}, 4: {(0, 2), (1, 3), (2, 2), (3, 3)}}
    sz, gap = 1.35, 0.62
    for k, n in enumerate((1, 2, 4)):
        gx = x + k * (sz + gap)
        c = sz / n
        for i in range(n):
            for j in range(n):
                box(s, gx + i * c, y + j * c, c, c, fill=LIGHT_BLUE if (i, j) in occ[n] else WHITE, line=EDGE, lw=0.75)
        if k < 2:
            block_arrow(s, gx + sz + 0.1, y + sz / 2 - 0.17)
    text(s, x - 0.2, y + sz + 0.1, 3 * sz + 2 * gap + 0.4, 0.35,
         [d.t("八分木（2 次元で表示）：点のあるマスだけを分ける", "Octree (2-D view): only occupied cells are split")],
         size=13, color=GREY_D, align=PP_ALIGN.CENTER)


def ring_sketch(s, d, x, y, w):
    """Three scan rings, a node with its (empty) 3x3x3 window, and arrows from neighbours on the rings."""
    cx = x + w / 2
    bases = [y + 0.55, y + 1.75, y + 2.95]
    curv = 0.045

    def ry(base, px):
        return base + curv * (px - cx) ** 2

    for base in bases:
        polyline(s, [(x + 0.1 + i * (w - 0.2) / 30, ry(base, x + 0.1 + i * (w - 0.2) / 30)) for i in range(31)],
                 color=RGBColor(0xBF, 0xBF, 0xBF), w=1.0)
    phases = [0.28, 0.0, 0.22]
    for base, ph in zip(bases, phases):
        for k in range(-6, 7):
            px = cx + ph + k * 0.48
            if x + 0.15 < px < x + w - 0.15 and not (base == bases[1] and k == 0):
                oval(s, px, ry(base, px), 0.05, fill=RGBColor(0x7F, 0x7F, 0x7F))
    node = (cx, ry(bases[1], cx))
    box(s, node[0] - 0.2, node[1] - 0.2, 0.4, 0.4, fill=None, line=INK, lw=1.25)
    oval(s, node[0], node[1], 0.08, fill=RED)
    nbrs = [(cx - 0.48, ry(bases[1], cx - 0.48)), (cx + 0.48, ry(bases[1], cx + 0.48)),
            (cx + 0.28, ry(bases[0], cx + 0.28)), (cx + 0.22 - 0.48, ry(bases[2], cx + 0.22 - 0.48)),
            (cx + 0.22, ry(bases[2], cx + 0.22))]
    for (px, py) in nbrs:
        dx, dy = node[0] - px, node[1] - py
        n = (dx * dx + dy * dy) ** 0.5
        arrow(s, px + dx / n * 0.07, py + dy / n * 0.07, node[0] - dx / n * 0.24, node[1] - dy / n * 0.24, color=RED)
        oval(s, px, py, 0.06, fill=RED)
    text(s, x, node[1] + 0.45, w / 2 - 0.3, 0.6, [d.t("3×3×3 の窓（空）", "3×3×3 window (empty)")], size=14,
         color=INK, align=PP_ALIGN.RIGHT)
    line(s, x + w / 2 - 0.3, node[1] + 0.55, node[0] - 0.2, node[1] + 0.2, color=INK, w=0.75)
    text(s, x + w - 2.4, bases[0] - 0.5, 2.4, 0.35, [d.t("走査のリング", "scan rings")], size=14, color=GREY_D,
         align=PP_ALIGN.RIGHT)
    text(s, x, bases[2] + 0.45, w, 0.35, [d.t("赤：リングに沿った近傍", "red: neighbours along the rings")], size=14,
         color=RED, align=PP_ALIGN.CENTER)


# =========================================================================================== slides
def s_title(d):
    d.title_slide("Progress Report", [
        (d.t("（氏名）", "(Name)"), 20, GREY, False),
        (d.t("（学年）　Katto Lab", "(Year) master course student at Katto Lab"), 20, GREY, False)],
        d.t("本日は、疎な LiDAR 点群のジオメトリ圧縮に、画像圧縮の GLIC の考え方を持ち込む研究の進捗を報告します。",
            "Today I will report my progress on bringing ideas from GLIC, a learned image codec, to geometry compression "
            "of sparse LiDAR point clouds."))


def s_topic(d):
    s = d.blank(d.t("テーマはこちらです。背景と課題、GLIC の考え方と提案手法を説明したあと、3 つの実験の結果と今後の予定を話します。",
                    "This is the topic. I will go through the background, the problem, GLIC and our method, then the "
                    "results of three experiments and the next steps."))
    text(s, 0.75, 2.75, 11.8, 1.6, [d.t("疎な LiDAR 点群のジオメトリ圧縮への", "Adaptive Graph Aggregation (GLIC) for"),
                                    d.t("GLIC 型の適応的グラフ集約の導入", "Sparse LiDAR Geometry Compression")], size=30, space=2)


def s_background(d):
    s = d.content(d.t("背景", "Background"),
                  d.t("LiDAR 点群のジオメトリ圧縮では、八分木で空間を分けていき、各ノードで 8 つの子のどれに点があるかを予測して、算術符号で送るのが主流です。予測が当たるほどビットが減ります。\n"
                      "最近は RENO や ELiC のように、学習型で実時間に動くコーデックがあり、各レベルで周りの 3×3×3 の近傍を疎な畳み込みで見て確率を予測しています。今回は ELiC をベースにしています。",
                      "For LiDAR geometry, the usual approach is octree coding: space is split repeatedly, and for each node we "
                      "predict which of its eight children are occupied and entropy-code that. Better prediction means fewer bits.\n"
                      "Recent learned codecs such as RENO and ELiC run in real time and predict these probabilities from the "
                      "3×3×3 neighbourhood with sparse convolutions. We use ELiC as our base."),
                  [d.t("LiDAR 点群のジオメトリ圧縮", "LiDAR point cloud geometry compression"),
                   (d.t("八分木：8 つの子のどれに点があるかを予測して符号化", "Octree: predict which of the 8 children are occupied, then entropy-code"), 1),
                   (d.t("予測が当たるほどビットが減る", "Better prediction → fewer bits"), 1),
                   d.t("実時間の学習型コーデック：RENO、ELiC", "Learned real-time codecs: RENO, ELiC"),
                   (d.t("各レベルで **3×3×3 の近傍**を疎な畳み込みで見る", "Sparse convolution over the **3×3×3 neighbourhood**"), 1)],
                  box=(0.62, 1.2, 6.3, 5.3))
    octree_figure(s, d, 7.35, 1.55)
    flow(s, 7.0, 3.95, [d.t("占有コード\n（8 bit）", "Occupancy code\n(8 bit)"), d.t("文脈モデル\n（確率を予測）", "Context model\n(probabilities)"),
                        d.t("算術符号", "Arithmetic\ncoder")], [1.75, 1.75, 1.4], ["plain", "soft", "plain"], gap=0.38, size=13)


def s_problem(d, F):
    s = d.content(d.t("課題：細かいレベルでは近傍が空", "Problem: Empty Neighbourhood at Fine Levels"),
                  d.t("ところが LiDAR の点は疎で、細かいレベルほど 3×3×3 の窓の中に他の点がありません。右のグラフのとおり、一番細かいレベルでは 9 割近くのノードで窓が空です。\n"
                      "LiDAR の点はレーザーのリングに沿って並ぶので、予測の手がかりは窓の外の、リングの上にあります。窓を大きくしても近い点の多くは入らないので、「どこを見るか」自体を変える必要があります。",
                      "But LiDAR points are sparse: the finer the level, the emptier the 3×3×3 window. As the chart shows, at "
                      "the finest level almost 90% of nodes have no other point in it.\n"
                      "Points lie along the laser rings, so the useful context is outside the window, on the rings. A larger "
                      "window still misses most of the nearest points, so we need to change where we look."),
                  [d.t("細かいレベルでは、ほとんどのノードで 3×3×3 の窓に**他の点がない**", "At fine levels, most nodes have **no other point** in the 3×3×3 window"),
                   d.t("点は**走査のリング**に沿って並ぶ → 手がかりは窓の外にある", "Points lie on **scan rings** → the useful context is outside the window"),
                   d.t("窓を大きくしても、近い点の多くは入らない", "A larger window still misses most of the nearest points")],
                  box=(0.62, 1.2, 6.2, 5.3))
    picture(s, F["isolated"], 7.0, 1.45, w=5.7)
    text(s, 7.0, 5.25, 5.7, 0.3, [d.t("公式の ELiC、KITTI、16 bit", "Official ELiC, KITTI, 16-bit")], size=11, color=GREY, align=PP_ALIGN.CENTER)


def s_related(d):
    s = d.content(d.t("関連研究", "Related Work"),
                  d.t("関連研究です。RENO、ELiC、ELiCv2 は実時間で動きますが、局所的な窓しか見ません。TopNet や AnyPcc は広い文脈を使って性能は高いのですが、そのぶん遅く、特に TopNet は復号にとても時間がかかります。そこで、実時間のまま窓の外まで適応的に見ることを目標にしました。",
                      "Related work. RENO, ELiC and ELiCv2 run in real time but only look at a local window. TopNet and AnyPcc "
                      "use wider context and compress better, but they are slower; TopNet's decoding in particular is very slow. "
                      "Our goal is adaptive, wider context at real-time cost."),
                  [d.t("実時間のものは**局所の窓**だけを見る。広く見るものは遅い", "Real-time codecs look only at a **local window**; wider context is slow"),
                   d.t("**目標**：実時間のまま、窓の外まで適応的に見る", "**Goal**: adaptive, wider context at real-time cost")],
                  box=(0.62, 4.75, 12.1, 1.7))
    rows = [[d.t("手法", "Method"), d.t("発表", "Venue"), d.t("文脈の取り方", "Context"), d.t("速さ", "Speed")],
            ["G-PCC", d.t("MPEG 標準", "MPEG standard"), d.t("人が設計した規則", "hand-crafted rules"), d.t("中程度（CPU）", "moderate (CPU)")],
            ["RENO", "CVPR 2025", d.t("3×3×3 の疎な畳み込み", "3×3×3 sparse convolution"), d.t("実時間", "real-time")],
            ["ELiC", "CVPR 2026", d.t("3×3×3 の疎な畳み込み", "3×3×3 sparse convolution"), d.t("実時間", "real-time")],
            ["ELiCv2", "arXiv 2026", d.t("疎な畳み込み ＋ 前のフレーム", "sparse convolution + previous frame"), d.t("実時間", "real-time")],
            ["AnyPcc", "CVPR 2026", d.t("市松模様・チャネルの文脈", "checkerboard / channel context"), d.t("ELiC より遅い", "slower than ELiC")],
            ["TopNet", "CVPR 2025", d.t("スライド窓の注意", "sliding-window attention"), d.t("復号がとても遅い", "very slow decoding")]]
    booktabs(s, 1.2, 1.35, 10.9, rows, [1.9, 2.3, 4.3, 2.4], size=d.t(16, 17), row_h=0.44, shade_rows=(3,))


def s_glic(d, A):
    s = d.content("GLIC (CVPR 2026)",
                  d.t("着想の元は、CVPR 2026 の画像圧縮 GLIC です。図のとおり、普通の畳み込みや窓の注意は決まった範囲しか見ません。GLIC はグラフを使い、近くと画像全体から候補を取って、特徴が似ているものを選んでつなぎます。さらに、複雑な場所ほど多くつなぎます。この考え方を LiDAR に持ち込むのが今回の研究です。",
                      "Our idea comes from GLIC, an image codec at CVPR 2026. As in the figure, convolution and window attention "
                      "look at a fixed region. GLIC builds a graph instead: it takes candidates from nearby and across the image, "
                      "connects the ones with similar features, and gives complex regions more connections. We bring this idea to LiDAR."),
                  [d.t("学習型画像圧縮に、グラフで特徴を集めるブロック（GFA）を導入 [1]", "Graph-based feature aggregation (GFA) for learned image compression [1]"),
                   d.t("**どこを見るか**：近く＋画像全体の候補から、特徴が似ているものを選ぶ", "**Where to look**: candidates nearby and across the image, chosen by feature similarity"),
                   d.t("**何点見るか**：複雑な場所ほど多くつなぐ", "**How many**: more connections for complex regions")],
                  box=(0.62, 1.15, 12.1, 2.0), sizes=d.t((20, 18), (22, 18)))
    fig = os.path.join(A, "glic_fig1a.png")
    if os.path.exists(fig):
        picture(s, fig, 2.65, 3.15, w=8.0)
    cite(s, GLIC_REF + d.t("。図は論文より", ". Figure from the paper"), y=6.48)


def s_idea(d):
    s = d.content(d.t("アイデア", "Idea"),
                  d.t("LiDAR では、役立つ手がかりがどこにあるかが点ごとに大きく違います。なので、GLIC の「どこを・何点見るか」という考え方は、画像以上に効くはずだと考えました。これは仮説です。\n"
                      "ただし画像とは事情が違うので、固定の窓ではなくリングに沿って近傍を探し、近傍との 3 次元の相対位置を使うことにしました。右の図の赤い点が、リングに沿って選んだ近傍のイメージです。",
                      "In LiDAR, where the useful context lies changes a lot from point to point, so we expected GLIC's 'where "
                      "and how many to look' to help even more than in images. That is our hypothesis.\n"
                      "But LiDAR differs from images, so we search neighbours along the rings instead of in a fixed window, and "
                      "use their relative 3-D positions. The red points on the right sketch neighbours chosen along the rings."),
                  [d.t("疎な LiDAR では、手がかりの場所が点ごとに大きく違う", "In sparse LiDAR, where the useful context lies varies from point to point"),
                   (d.t("→ GLIC の「どこを・何点見るか」は画像以上に効くはず（仮説）", "→ GLIC's 'where / how many to look' should matter even more (hypothesis)"), 1),
                   d.t("ただし画像とは違う", "But LiDAR is not an image"),
                   (d.t("固定の窓ではなく、**走査のリング**に沿って探す", "Search along the **scan rings**, not in a fixed window"), 1),
                   (d.t("近傍の **3 次元の相対位置**を使う", "Use the **relative 3-D position** of each neighbour"), 1)],
                  box=(0.62, 1.2, 6.6, 5.3))
    ring_sketch(s, d, 7.35, 1.55, 5.3)


def s_gfa3d(d):
    s = d.content(d.t("提案手法：GFA-3D", "Proposed Module: GFA-3D"),
                  d.t("提案モジュールの GFA-3D です。まず、点の並びの窓から候補を取ります。ELiC はもともと Morton 順に点を並べているので、その窓は安く取れます。さらに方位角の順の窓を足して、隣のリングの点も候補に入れます。\n"
                      "次に、距離、特徴の類似度、学習したスコアのどれかで上位 k 個を選び、相対位置つきの注意で集めます。グラフは決定的に作るので、復号側でもまったく同じグラフを作れます。",
                      "This is our module, GFA-3D. Candidates come from windows over the point order: ELiC already sorts points "
                      "in Morton order, so these are cheap, and we add a window over the azimuth order to reach the adjacent rings.\n"
                      "We then pick the top k by distance, feature similarity or a learned score, and aggregate with attention that "
                      "uses relative geometry. The graph is built deterministically, so the decoder rebuilds exactly the same graph."),
                  [d.t("**候補**：点の並び（Morton 順＋方位角の順）の窓から取る", "**Candidates**: windows over the point order (Morton order + azimuth order)"),
                   d.t("**選別**：距離・特徴の類似度・学習したスコアのどれかで上位 k 個", "**Selection**: top-k by distance, feature similarity, or a learned score"),
                   d.t("**集約**：相対位置（Δxyz、距離・方位・仰角）つきの注意", "**Aggregation**: attention with relative geometry (Δxyz, range, azimuth, elevation)"),
                   d.t("グラフは決定的に作る → 復号側でも同じグラフを作れる", "Deterministic graph → the decoder rebuilds exactly the same graph")],
                  box=(0.62, 1.2, 12.1, 3.0), sizes=d.t((20, 18), (22, 18)))
    labels = [d.t("ボクセルの特徴", "Voxel features"), d.t("候補\n（並びの窓）", "Candidates\n(order windows)"),
              d.t("上位 k 個を選ぶ", "Top-k selection"), d.t("注意\n＋ 相対位置", "Attention\n+ rel. geometry"), d.t("出力の特徴", "Output features")]
    ws, gap, y = [1.9, 2.1, 1.9, 2.2, 1.9], 0.42, 4.3
    x0 = (13.333 - (sum(ws) + gap * 4)) / 2
    xs = [x0 + sum(ws[:i]) + gap * i for i in range(5)]
    box(s, xs[1] - 0.18, y - 0.42, xs[3] + ws[3] - xs[1] + 0.36, 0.75 + 0.6, fill=None, line=RED, lw=1.25, dash=True)
    text(s, xs[1] - 0.15, y - 0.4, 2.0, 0.3, ["GFA-3D"], size=13, bold=True, color=RED)
    flow(s, x0, y, labels, ws, ["plain", "soft", "soft", "soft", "plain"], gap=gap, size=14)


def s_places(d):
    s = d.content(d.t("GFA-3D を入れる場所", "Where to Insert GFA-3D"),
                  d.t("GFA-3D は 3 か所に入れて試しました。1 つ目は予測側で、ELiC の占有の予測の直前です。可逆で、今の主線です。2 つ目は復号後の補正で、格子点の位置を少し動かすネットワークの中です。3 つ目は変換側で、GLIC 本来の使い方です。順に結果を見ていきます。",
                      "We tried GFA-3D in three places. First, the prediction side, right before ELiC's occupancy prediction; this is "
                      "lossless and our main line. Second, the refinement network that moves points after decoding. Third, the "
                      "transform side, which is how GLIC itself uses it. Let's go through them in order."))
    rows = [(d.t("① 予測側\n（可逆）", "1. Prediction side\n(lossless)"),
             [d.t("八分木の\nレベル", "Octree\nlevel"), d.t("特徴", "Features"), "GFA-3D", d.t("占有の確率", "Occupancy\nprobability"), d.t("算術符号", "Arithmetic\ncoder")],
             [1.55, 1.45, 1.45, 1.75, 1.55], ["plain", "plain", "gfa", "plain", "plain"]),
            (d.t("② 補正\n（復号後）", "2. Refinement\n(after decoding)"),
             [d.t("ELiC で復号", "ELiC\ndecoding"), d.t("格子点", "Grid points"), d.t("補正ネット\n＋ GFA-3D", "Offset net\n+ GFA-3D"), d.t("補正した点", "Refined\npoints")],
             [1.75, 1.6, 2.1, 1.75], ["plain", "plain", "gfa", "plain"]),
            (d.t("③ 変換側\n（GLIC 本来）", "3. Transform side\n(GLIC's use)"),
             [d.t("点群", "Points"), d.t("符号化側\n＋ GFA-3D", "Encoder\n+ GFA-3D"), d.t("潜在表現", "Latent"), d.t("復号側\n＋ GFA-3D", "Decoder\n+ GFA-3D"), d.t("点群", "Points")],
             [1.2, 1.9, 1.5, 1.9, 1.2], ["plain", "gfa", "plain", "gfa", "plain"])]
    y = 1.6
    for lab, labels, ws, kinds in rows:
        text(s, 0.62, y - 0.02, 2.6, 0.85, lab.split("\n"), size=17, bold=True, color=INK)
        flow(s, 3.4, y, labels, ws, kinds, h=0.8, gap=0.42, size=14)
        y += 1.6


def s_exp1(d):
    s = d.content(d.t("実験①：予測側", "Experiment 1: Prediction Side"),
              d.t("まず予測側の実験です。ベースは自前で再実装した ELiC で、論文の性能を再現できています。GFA-3D は細かいレベルで、占有の予測の直前に入れます。データは SemanticKITTI で、比較を公平にするため、どの構成もゼロから同じ設定で学習しています。評価は 3 つのレートでの ELiC 比の BD-rate です。",
                  "First, the prediction side. The base is our re-implementation of ELiC, which reproduces the paper. GFA-3D goes "
                  "right before the occupancy prediction at the fine levels. We use SemanticKITTI, and to keep the comparison fair, "
                  "every variant is trained from scratch with the same setting. The metric is BD-rate against ELiC over three rates."),
              [d.t("ベース：ELiC（再実装し、論文の性能を再現）", "Base: ELiC (our re-implementation reproduces the paper)"),
               d.t("細かいレベルで、占有の予測の直前に GFA-3D を入れる", "GFA-3D right before the occupancy prediction at fine levels"),
               d.t("データ：SemanticKITTI", "Dataset: SemanticKITTI"),
               d.t("どの構成も**ゼロから同じ設定で**学習して比べる", "Every variant is trained **from scratch with the same setting**"),
               d.t("評価：3 つのレートでの ELiC 比の BD-rate（bpp）", "Metric: BD-rate (bpp) vs. ELiC over three rates")],
              box=(0.62, 1.2, 12.1, 3.0))
    flow(s, 1.55, 4.75, [d.t("八分木の\nレベル", "Octree\nlevel"), d.t("特徴", "Features"), "GFA-3D", d.t("占有の確率", "Occupancy\nprobability"),
                         d.t("算術符号", "Arithmetic\ncoder")], [1.7, 1.5, 1.6, 1.9, 1.7], ["plain", "plain", "gfa", "plain", "plain"],
         h=0.8, gap=0.42, size=15)


def s_res_select(d):
    s = d.content(d.t("結果①：近傍の選び方", "Results 1: How to Choose Neighbours"),
                  d.t("近傍の選び方の比較です。同じ候補で比べると、GLIC どおり特徴の類似度で選ぶより、距離で選ぶ方が良くなりました。また、学習したスコアで選ぶ形が一番良い結果でした。\n"
                      "占有の予測に必要なのは、特徴が似ているかより、近傍がどこにあるかだと考えています。一方で、GLIC の「内容で選ぶ」という考え方も、学習させる形なら効きました。",
                      "Comparing how neighbours are chosen: with the same candidates, choosing by distance beats choosing by feature "
                      "similarity as in GLIC, and a learned score works best.\n"
                      "Our reading is that occupancy prediction needs where the neighbours are more than how similar they look; "
                      "still, GLIC's 'choose by content' works when the choice is learned."),
                  [d.t("同じ候補なら **距離 > 特徴の類似度**", "Same candidates: **distance > feature similarity**"),
                   d.t("**学習したスコア**で選ぶ形が最良", "**Learned score** is the best"),
                   d.t("→ 占有の予測には、似ているかより「どこにあるか」が効く", "→ Occupancy needs where the neighbours are, more than how similar they look")],
                  box=(0.62, 4.65, 12.1, 1.85), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("候補", "Candidates"), d.t("相対位置", "Relative geometry"), d.t("選び方", "Selection"), "BD-rate"],
            ["kNN", d.t("直交座標", "Cartesian"), d.t("距離", "distance"), "−2.25%"],
            ["kNN", d.t("＋ 球面座標", "+ spherical"), d.t("距離", "distance"), "−3.88%"],
            [d.t("走査候補", "scan-aware"), d.t("＋ 球面座標", "+ spherical"), d.t("特徴の類似度（GLIC）", "feature similarity (GLIC)"), "−3.39%"],
            [d.t("走査候補", "scan-aware"), d.t("＋ 球面座標", "+ spherical"), d.t("距離", "distance"), "−4.05%"],
            [d.t("走査候補", "scan-aware"), d.t("＋ 球面座標", "+ spherical"), d.t("選ばずに全候補へ重み †", "soft weights, no selection †"), "−4.93%"],
            [d.t("走査候補", "scan-aware"), d.t("＋ 球面座標", "+ spherical"), d.t("学習したスコア †", "learned score †"), "−5.02%"]]
    booktabs(s, 1.4, 1.3, 10.5, rows, [2.3, 2.5, 4.1, 1.6], size=16, row_h=0.42, align=["l", "l", "l", "r"],
             shade_rows=(6,), bold_rows=(6,))
    text(s, 1.4, 4.28, 10.5, 0.3, [d.t("ELiC 比の BD-rate（小さいほど良い）。2 回の学習の平均。† は 1 回",
                                      "BD-rate vs. ELiC (lower is better). Mean of 2 runs; † 1 run")], size=11, color=GREY)


def s_res_combo(d, F):
    s = d.content(d.t("結果①：組み合わせ", "Results 1: Combination"),
                  d.t("組み合わせの結果です。GFA-3D を 2 層にすると伸び、さらに ELiCv2 の市松模様の符号化順と組み合わせると、ELiC 比で −8.44% になりました。今の最良です。\n"
                      "右のグラフのとおり、GFA-3D は細かいレベルで、市松模様は粗いレベルで効いていて、効く場所が違うので足し合わさると考えています。",
                      "Combinations. Two GFA-3D layers help further, and adding ELiCv2's checkerboard coding order brings us to "
                      "−8.44% against ELiC, our best so far.\n"
                      "As the plot shows, GFA-3D helps at fine levels and the checkerboard order at coarse levels, so the two add up."),
                  [d.t("GFA-3D は**細かい**レベル、市松模様は**粗い**レベルで効く → 補い合う",
                       "GFA-3D helps **fine** levels, checkerboard helps **coarse** levels → complementary")],
                  box=(0.62, 5.6, 12.1, 0.9), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("構成", "Model"), "BD-rate"],
            [d.t("GFA-3D（距離で選ぶ）", "GFA-3D (distance)"), "−4.05%"],
            [d.t("GFA-3D × 2 層", "GFA-3D × 2 layers"), "−6.01%"],
            [d.t("ELiC ＋ 市松模様", "ELiC + checkerboard"), "−2.30%"],
            [d.t("GFA-3D ＋ 市松模様", "GFA-3D + checkerboard"), "−7.11%"],
            [d.t("GFA-3D × 2 ＋ 市松模様", "GFA-3D × 2 + checkerboard"), "−8.44%"]]
    booktabs(s, 0.75, 1.45, 5.6, rows, [4.1, 1.5], size=17, row_h=0.46, align=["l", "r"], shade_rows=(5,), bold_rows=(5,))
    text(s, 0.75, 4.32, 5.6, 0.6, [d.t("市松模様の符号化順は ELiCv2 のもの。最良は学習 1 回",
                                      "Checkerboard coding order from ELiCv2. Best: 1 run")], size=11, color=GREY)
    picture(s, F["levels"], 6.75, 1.3, w=5.9)


def s_res_glic(d):
    s = d.content(d.t("結果①：GLIC の部品をそのまま使うと", "Results 1: GLIC Components As-Is"),
                  d.t("一方で、GLIC の部品をそのまま持ってきたものは効きませんでした。複雑さに応じて近傍の数を変えても固定の数と差がなく、遠くの候補を足すとむしろ悪くなりました。効いたのは、リングに合わせて作り直した部分です。\n"
                      "ただし方向は閉じず、たとえば予測の不確かさで近傍の数を配るなど、形を変えて試します。",
                      "On the other hand, GLIC's components moved over as-is did not help. An adaptive number of neighbours was no "
                      "better than a fixed one, and far candidates made things worse. What worked were the parts redesigned for the rings.\n"
                      "We are not closing these directions; we will retry them in other forms, for example allocating neighbours by "
                      "prediction uncertainty."),
                  [d.t("GLIC の部品をそのまま使っても、この条件では**効かなかった**", "GLIC's components as-is did **not** help in this setting"),
                   d.t("効いたのは、走査に沿った候補 ＋ 幾何や学習による選び方", "What worked: scan-aware candidates + geometric / learned selection"),
                   d.t("方向は閉じず、形を変えて再挑戦（例：予測の不確かさで近傍の数を配る）", "Not closed: retry in other forms (e.g. neighbours by prediction uncertainty)")],
                  box=(0.62, 4.1, 12.1, 2.4), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("構成", "Setting"), d.t("ELiC 比の BD-rate", "BD-rate vs. ELiC")],
            [d.t("近傍の数を適応的に変える（3 通り）", "Adaptive number of neighbours (3 variants)"), d.t("固定の数と差なし", "no gain over fixed")],
            [d.t("遠くの候補を足す（3 通り）", "Global candidates (3 variants)"), d.t("−2.85〜−3.37%", "−2.85 to −3.37%")],
            [d.t("GLIC に忠実な構造", "GLIC-faithful structure"), "−0.83%"],
            [d.t("提案：走査候補 ＋ 距離で選ぶ", "Ours: scan-aware + distance"), "−4.05%"]]
    booktabs(s, 1.6, 1.4, 10.1, rows, [6.4, 3.7], size=17, row_h=0.48, align=["l", "r"], shade_rows=(4,))


def s_res_general(d):
    s = d.content(d.t("結果①：他の条件でも", "Results 1: Other Settings"),
                  d.t("条件を変えても効くかを確かめました。長く学習しても、別のセンサの nuScenes でも、別のベースの RENO や大きい ELiC-Large でも、効果は残りました。\n"
                      "レーザーの本数が少ない nuScenes の方が効きが大きいので、疎なセンサほど効くのではないかと考えています。これは仮説です。",
                      "We also checked other settings: longer training, another sensor (nuScenes), and other bases (RENO, "
                      "ELiC-Large). The gain holds in all of them.\n"
                      "It is larger on nuScenes, which has fewer lasers, so sparser sensors may benefit more. That is a hypothesis."),
                  [d.t("長い学習・別のセンサ・別のベースでも効果は残る", "The gain holds with longer training, another sensor and other bases"),
                   d.t("疎なセンサほど効きが大きい → 疎なデータほど効くのでは（仮説）", "Larger gain on the sparser sensor → sparser data may benefit more (hypothesis)")],
                  box=(0.62, 4.65, 12.1, 1.8), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("条件", "Setting"), d.t("BD-rate（それぞれのベース比）", "BD-rate (vs. its own base)")],
            [d.t("（参考）KITTI、通常の学習", "(reference) KITTI, standard training"), "−4.05%"],
            [d.t("長い学習（2.5 倍）", "Longer training (2.5×)"), "−5.05%"],
            [d.t("別のセンサ：nuScenes（32 本）", "Other sensor: nuScenes (32 lasers)"), "−6.40%"],
            [d.t("別のベース：RENO", "Other base: RENO"), "−6.06%"],
            [d.t("大きいベース：ELiC-Large", "Larger base: ELiC-Large"), "−4.82%"]]
    booktabs(s, 1.6, 1.3, 10.1, rows, [6.4, 3.7], size=17, row_h=0.46, align=["l", "r"])
    text(s, 1.6, 4.1, 10.1, 0.3, [d.t("GFA-3D（走査候補 ＋ 距離で選ぶ）", "GFA-3D (scan-aware + distance)")], size=11, color=GREY)


def s_refine(d, F):
    s = d.content(d.t("実験②：復号後の補正", "Experiment 2: Offset Refinement"),
                  d.t("2 つ目は復号後の補正です。復号した点は格子点の上にあるので、それを本来の位置に少し動かします。ビットは増えません。\n"
                      "畳み込みだけの補正は細かい格子ではほとんど効きませんが、GFA-3D を入れると細かい格子でも大きく改善し、D1 の BD-rate で約 15% 良くなりました。ただし非可逆で、補正ネット自体はまだ実時間ではありません。",
                      "Second, refinement after decoding. Decoded points sit on grid points, so a network moves them slightly towards "
                      "their true positions, with no extra bits.\n"
                      "Convolution alone does little on fine grids, but with GFA-3D the gain is large even there, about 15% in D1 "
                      "BD-rate. This is lossy, and the network itself is not real-time yet."),
                  [d.t("復号した格子点を本来の位置へ少し動かす（**ビットは増えない**）", "Move decoded grid points towards their true positions (**no extra bits**)"),
                   d.t("ベース：SparsePCGC の補正ネットワーク", "Base: refinement network of SparsePCGC"),
                   d.t("畳み込みだけでは、細かい格子でほぼ効かない", "Convolution alone does little on fine grids"),
                   d.t("**GFA-3D を入れると、細かい格子でも大きく改善**", "**+ GFA-3D: large gain, also on fine grids**"),
                   d.t("非可逆。補正ネットはまだ実時間ではない", "Lossy; the network is not real-time yet")],
                  box=(0.62, 1.2, 5.9, 5.3), sizes=d.t((20, 18), (22, 18)))
    picture(s, F["refine"], 7.05, 1.2, w=5.35)
    rows = [[d.t("補正", "Refinement"), "D1 BD-rate", "D2 BD-rate"],
            [d.t("SparsePCGC（公式）", "SparsePCGC (official)"), "−5.55%", "−7.90%"],
            [d.t("自前、GFA なし", "Ours, no GFA"), "−7.03%", "−9.73%"],
            ["+ GFA-3D × 1", "−12.64%", "−18.96%"],
            ["+ GFA-3D × 2", "−15.13%", "−21.53%"]]
    booktabs(s, 7.0, 4.85, 5.6, rows, [2.6, 1.5, 1.5], size=14, row_h=0.32, align=["l", "r", "r"], shade_rows=(4,), bold_rows=(4,))


def s_transform(d, A):
    s = d.content(d.t("実験③：変換側（GLIC 本来の使い方）", "Experiment 3: Transform Side (GLIC's Use)"),
                  d.t("3 つ目は変換側で、GLIC 本来の使い方です。GLIC は右の図のように、符号化側と復号側の変換の中に GFA ブロックを入れています。私たちは PCGCv2 を再実装して、その変換に GFA-3D を入れました。粗いレベルは ELiC で可逆に送ります。\n"
                      "最初、既定の損失の重みでは潜在表現が潰れてしまったので、重みを調整しています。",
                      "Third, the transform side, which is how GLIC itself works: as in the figure, GFA blocks sit inside the "
                      "encoder and decoder transforms. We re-implemented PCGCv2 and put GFA-3D into its transforms, with the coarse "
                      "levels sent losslessly by ELiC.\n"
                      "With the default loss weight the latent collapsed, so we re-weighted the loss."),
                  [d.t("GLIC は GFA を**符号化側・復号側の変換の中**に入れている [1]", "GLIC puts GFA blocks **inside the encoder / decoder transforms** [1]"),
                   d.t("提案：PCGCv2（再実装）の変換に GFA-3D を入れる", "Ours: PCGCv2 (re-implemented) with GFA-3D in its transforms"),
                   (d.t("粗いレベルは ELiC で可逆に送る", "Coarse levels are sent losslessly by ELiC"), 1),
                   d.t("既定の損失の重みでは潜在表現が潰れた → 重みを調整", "The default loss weight collapsed the latent → re-weighted")],
                  box=(0.62, 1.2, 7.4, 5.0), sizes=d.t((20, 18), (22, 18)))
    fig = os.path.join(A, "glic_fig2a.png")
    if os.path.exists(fig):
        picture(s, fig, 8.45, 1.2, h=5.05)
    cite(s, GLIC_REF + d.t("。図は論文より", ". Figure from the paper"), y=6.48)


def s_res_transform(d, F):
    s = d.content(d.t("結果③：変換側", "Results 3: Transform Side"),
                  d.t("結果です。ゼロから学習すると、両側に GFA を入れた場合は逆に悪くなりました。右のグラフのとおり、学習の初めに潜在表現をあまり使わず、復元できる点の割合が低い状態が続きます。VAE の posterior collapse に似た現象だと考えています。\n"
                      "そこで、学習済みのモデルに GFA を足して学習を続けると、2 回の学習のどちらでも改善しました。",
                      "Results. Trained from scratch, GFA on both sides made things worse: as the plot shows, the model barely uses "
                      "the latent early in training and recovers fewer points, which looks like posterior collapse in VAEs.\n"
                      "When we add GFA to an already trained model and continue training, it improves in both runs."),
                  [d.t("ゼロから：両側の GFA だと、潜在表現を使い始めるのが遅れる（posterior collapse に似る）",
                       "From scratch: both-side GFA delays the use of the latent (like posterior collapse)"),
                   d.t("学習済みのモデルに足すと、2 回とも改善", "Added to a trained model: improves in both runs")],
                  box=(0.62, 5.0, 12.1, 1.5), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("条件", "Setting"), d.t("損失の変化", "Δ loss")],
            [d.t("ゼロから：両側", "From scratch: both sides"), "+7.64%"],
            [d.t("ゼロから：復号側だけ", "From scratch: decoder only"), "+0.66%"],
            [d.t("ゼロから：符号化側だけ", "From scratch: encoder only"), "−1.13%"],
            [d.t("学習済みに追加（距離で選ぶ）", "Added to trained (distance)"), "−2.13 / −2.00%"],
            [d.t("学習済みに追加（学習で選ぶ）", "Added to trained (learned)"), "−2.92 / −2.63%"]]
    booktabs(s, 0.75, 1.3, 6.4, rows, [4.3, 2.1], size=16, row_h=0.44, align=["l", "r"], shade_rows=(5,), bold_rows=(5,))
    text(s, 0.75, 4.0, 6.4, 0.6, [d.t("GFA なしと比べた検証の損失（小さいほど良い）。下の 2 行は 2 回の学習",
                                     "Validation loss vs. no GFA (lower is better). Two runs for the last two rows")], size=11, color=GREY)
    picture(s, F["recovery"], 7.55, 1.2, w=5.1)


def s_discuss(d, F):
    s = d.content(d.t("考察：変換型の土台", "Discussion: Transform Base"),
                  d.t("ただ、変換型の土台にはまだ大きな課題があります。ELiC より 1 点あたりのビットが多く、しかも非可逆です。GFA の改善は、この差に比べると小さいです。\n"
                      "原因は、潜在表現の確率モデルが、復号側が持っている粗い骨格を使っていないことだと考えています。そこで、骨格で条件づけた確率モデルを実装しました。評価はこれからです。",
                      "But the transform base itself is still weak: it needs more bits per point than ELiC and is lossy, and GFA's "
                      "gain is small compared with this gap.\n"
                      "We think the latent prior ignores the coarse skeleton the decoder already has, so we implemented a "
                      "skeleton-conditioned prior; its evaluation is next."),
                  [d.t("変換型はまだ ELiC より**ビットが多く**、しかも非可逆", "The transform codec still needs **more bits** than ELiC, and is lossy"),
                   d.t("GFA の改善は、この差に比べて小さい", "GFA's gain is small compared with this gap"),
                   d.t("原因：潜在表現の確率モデルが粗い骨格を使っていない（仮説）", "Cause: the latent prior ignores the coarse skeleton (hypothesis)"),
                   d.t("→ 骨格で条件づけた確率モデルを実装（評価はこれから）", "→ Skeleton-conditioned prior implemented (evaluation next)")],
                  box=(7.1, 1.2, 5.6, 5.3), sizes=d.t((20, 18), (21, 18)))
    picture(s, F["bits"], 0.7, 1.45, w=6.3)


def s_cost(d):
    s = d.content(d.t("計算量", "Complexity"),
                  d.t("計算量です。候補を窓で絞ってから選ぶので、計算量は点の数に比例します。今の実装ではネットワーク部分が ELiC の 3〜5 倍かかりますが、時間の多くは近傍の特徴を集める処理なので、専用のカーネルで縮められると見ています。TopNet のような広い文脈の手法よりは大幅に速いです。",
                      "Complexity. Because candidates are limited by windows, the cost is linear in the number of points. The current "
                      "network takes about 3–5× ELiC, but most of that is gathering neighbour features, which fused kernels should "
                      "cut. It is still far faster than wide-context methods like TopNet."),
                  [d.t("計算量は点の数に**比例**（候補を窓で絞るため）", "Cost is **linear** in the number of points (candidates limited by windows)"),
                   d.t("今の実装のネットワーク部分は ELiC の約 3〜5 倍（未最適化）", "Current network: about 3–5× ELiC (not optimised yet)"),
                   d.t("時間の多くは近傍の特徴を集める処理 → 専用カーネルで縮める", "Most time is gathering neighbour features → fused kernels"),
                   d.t("TopNet のような広い文脈の手法よりは大幅に速い", "Much faster than wide-context methods such as TopNet")],
                  box=(0.62, 1.2, 12.1, 3.2))
    rows = [[d.t("構成", "Model"), d.t("1 フレームの時間", "Time per frame")],
            ["ELiC", "57 ms"],
            ["ELiC + GFA-3D", "194–279 ms"]]
    booktabs(s, 3.4, 4.0, 6.5, rows, [3.6, 2.9], size=17, row_h=0.46, align=["l", "r"])
    text(s, 3.4, 5.45, 6.5, 0.3, [d.t("ネットワーク部分、RTX 4070 Ti SUPER、最初の実装", "Network part, RTX 4070 Ti SUPER, first implementation")],
         size=11, color=GREY)


def s_summary(d):
    d.content(d.t("まとめ", "Summary"),
              d.t("まとめです。GLIC の適応的なグラフ集約を、リングに沿って探す形に作り直して LiDAR に持ち込みました。予測側では ELiC 比でビットを約 8% 減らし、補正では D1 で約 15% 改善しました。変換側では学習済みのモデルに足すと効きますが、土台の改良が先です。",
                  "To summarise: we brought GLIC's adaptive graph aggregation to LiDAR, redesigned to search along the rings. It "
                  "cuts bits by about 8% against ELiC on the prediction side and improves D1 by about 15% in refinement. On the "
                  "transform side it helps when added to a trained model, but the base needs work first."),
              [d.t("GLIC の適応的なグラフ集約を、疎な LiDAR のジオメトリ圧縮に導入", "Brought GLIC's adaptive graph aggregation to sparse LiDAR geometry compression"),
               d.t("LiDAR 向けに作り直した：走査に沿った候補、幾何や学習による選び方", "Redesigned for LiDAR: scan-aware candidates, geometric / learned selection"),
               d.t("予測側：ELiC 比でビット **−8.4%**", "Prediction side: **−8.4%** bits vs. ELiC"),
               d.t("補正：ビットを増やさずに D1 BD-rate **−15%**", "Refinement: **−15%** D1 BD-rate with no extra bits"),
               d.t("変換側：学習済みのモデルに足すと効く。土台の改良が先", "Transform side: helps when added to a trained model; the base needs work")])


def s_todo(d):
    d.content(d.t("今後の予定", "TODOs"),
              d.t("今後は、最良の形をもう一度学習し直して確かめ、実際のビット列と速度を測ります。変換側では骨格の確率モデルの効果を確かめます。また、GLIC と同じくらい近傍を増やした形や、5×5×5 の畳み込みとの組み合わせも試します。以上です。",
                  "Next, I will re-train the best model to confirm it and measure real bitstreams and speed, evaluate the "
                  "skeleton-conditioned prior on the transform side, and try learned selection with as many neighbours as GLIC, plus "
                  "the combination with 5×5×5 convolution. That is all, thank you."),
              [d.t("最良の形を学習し直して確認。実際のビット列と速度を測る", "Re-train the best model; measure real bitstreams and speed"),
               d.t("変換側：骨格で条件づけた確率モデルを評価", "Transform side: evaluate the skeleton-conditioned prior"),
               d.t("学習で選ぶ形を、GLIC 並みの近傍数で試す", "Learned selection with more neighbours (as many as GLIC)"),
               d.t("5×5×5 の畳み込みとの組み合わせ", "Combine with 5×5×5 convolution"),
               d.t("実装の高速化（専用カーネル）", "Faster implementation (fused kernels)")])


def s_appendix(d):
    s = d.content(d.t("補足：全結果", "Appendix: All Results"),
                  d.t("質問用の補足です。予測側の主な構成の結果をまとめています。BD-rate は ELiC 比で、2 回学習したものは平均です。各レートの列は 1 回目の学習での bpp の変化です。",
                      "Backup for questions: results of the main prediction-side variants. BD-rate is relative to ELiC, averaged "
                      "where there are two runs; the per-rate columns give the bpp change in the first run."))
    R = [(d.t("ELiC（基準、bpp）", "ELiC (reference, bpp)"), "±0", "12.043", "7.145", "2.927"),
         (d.t("kNN（直交座標）", "kNN, Cartesian"), "−2.25%", "−4.61%", "−1.99%", "−0.12%"),
         (d.t("kNN ＋ 球面座標", "kNN + spherical"), "−3.88%", "−7.75%", "−3.35%", "−0.61%"),
         (d.t("走査候補、類似度で選ぶ（GLIC）", "Scan-aware, similarity (GLIC)"), "−3.39%", "−6.76%", "−3.07%", "−0.55%"),
         (d.t("走査候補、距離で選ぶ", "Scan-aware, distance"), "−4.05%", "−8.62%", "−3.46%", "−0.54%"),
         (d.t("走査候補、全候補へ重み", "Scan-aware, soft weights"), "−4.93%", "−9.46%", "−4.24%", "−0.89%"),
         (d.t("走査候補、学習したスコア", "Scan-aware, learned score"), "−5.02%", "−9.84%", "−4.29%", "−0.69%"),
         (d.t("距離で選ぶ、近傍 24 点", "Distance, 24 neighbours"), "−4.78%", "−9.07%", "−4.23%", "−0.87%"),
         (d.t("距離で選ぶ、粗いレベルからも", "Distance, also coarse levels"), "−4.81%", "−8.83%", "−3.93%", "−1.52%"),
         (d.t("距離で選ぶ × 2 層", "Distance × 2 layers"), "−6.01%", "−11.78%", "−5.01%", "−0.92%"),
         (d.t("ELiC ＋ 市松模様", "ELiC + checkerboard"), "−2.30%", "−1.28%", "−2.39%", "−3.22%"),
         (d.t("距離で選ぶ ＋ 市松模様", "Distance + checkerboard"), "−7.11%", "−10.20%", "−6.48%", "−4.26%"),
         (d.t("距離で選ぶ × 2 ＋ 市松模様（最良）", "Distance × 2 + checkerboard (best)"), "−8.44%", "−12.89%", "−7.75%", "−4.50%"),
         (d.t("ELiC ＋ 市松模様 ＋ 5×5×5（GFA なし）", "ELiC + checkerboard + 5×5×5 (no GFA)"), "−5.12%", "−6.25%", "−5.20%", "−3.88%")]
    rows = [[d.t("構成", "Model"), "BD-rate", "16 bit", "14 bit", "12 bit"]] + [list(r) for r in R]
    booktabs(s, 0.9, 1.25, 11.5, rows, [5.3, 1.55, 1.55, 1.55, 1.55], size=13, row_h=0.335,
             align=["l", "r", "r", "r", "r"], shade_rows=(13,), bold_rows=(13,))


def build(lang, template, out_dir):
    d = Deck(template, lang, date="2026/12/2", footer="Katto Lab. Waseda University")
    F = make_figs(d, out_dir)
    A = os.path.join(out_dir, "assets")
    s_title(d)
    s_topic(d)
    s_background(d)
    s_problem(d, F)
    s_related(d)
    s_glic(d, A)
    s_idea(d)
    s_gfa3d(d)
    s_places(d)
    s_exp1(d)
    s_res_select(d)
    s_res_combo(d, F)
    s_res_glic(d)
    s_res_general(d)
    s_refine(d, F)
    s_transform(d, A)
    s_res_transform(d, F)
    s_discuss(d, F)
    s_cost(d)
    s_summary(d)
    s_todo(d)
    s_appendix(d)
    out = os.path.join(out_dir, f"progress_2026-12-02_{lang}.pptx")
    d.save(out)
    print("wrote", out, len(d.prs.slides), "slides")


if __name__ == "__main__":
    template, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for lang in ("ja", "en"):
        build(lang, template, out_dir)
