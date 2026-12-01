"""Progress-report deck for the lab seminar of 2026-12-02 (Japanese and English), on the lab's slide template.

    python scripts/slides/make_pointcloud_assets.py      # real-scan illustrations  -> <out_dir>/assets/revised/
    python scripts/slides/fetch_paper_figures.py         # RENO paper figures       -> <out_dir>/assets/revised/
    python scripts/slides/build_progress_20261202.py <template.pptx> <out_dir>

This is the merged deck: the structure and figures of the Codex revision (task definition, real-scan pictures,
quantization, probability and code length, the two codec families, RENO and ELiC, candidate sketches, the
checkerboard order, the transform flow, D1 / D2, references) combined with the lab's own slide format (title slide,
topic slide, bullets typed into the template's content box, short titles) and plain, short wording. Detailed numbers
appear only on result slides; methods are named by what they do; the state of the experiment machine is left out.

Two figures come from the GLIC paper (arXiv 2603.25316, panel (a) of Fig. 1 and Fig. 2), cropped to
<out_dir>/assets/glic_fig1a.png and glic_fig2a.png. Plots are written to <out_dir>/figs/.
Numbers: docs/experiments (ladder, EXP-0060-0062, EXP-0084-0108), docs/analysis (ANA-0002, ANA-0003), as of
2026-12-02 (best prediction-side model EXP-0107 included).
"""
from __future__ import annotations

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from pptx_kit import (GREY, GREY_D, INK, MAROON, WHITE, Deck, booktabs, box, bullets, line, oval, picture,  # noqa: E402
                      polyline, text)
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches  # noqa: E402

RED = RGBColor(0xC0, 0x39, 0x2B)
PINK = RGBColor(0xFA, 0xDB, 0xD8)
BLUE = RGBColor(0x44, 0x72, 0xC4)
ORANGE = RGBColor(0xED, 0x7D, 0x31)
LIGHT_BLUE = RGBColor(0x9D, 0xC3, 0xE6)
LIGHT_ORANGE = RGBColor(0xFB, 0xE5, 0xD6)
PALE_BLUE = RGBColor(0xDE, 0xEB, 0xF7)
EDGE = RGBColor(0x59, 0x59, 0x59)
DOT = RGBColor(0x7F, 0x7F, 0x7F)
RING = RGBColor(0xBF, 0xBF, 0xBF)

BEST_C, GFA_C, BASE_C = "#a50f15", "tab:blue", "tab:gray"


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


def _minus(d):
    return "-" if d.lang == "ja" else "−"


def fig_hbars(d, path, labels, vals, colors, figsize, bold=(), fs=16):
    """Horizontal bars of the reduction (longer = fewer bits); labels show the signed change."""
    _style(d.lang)
    fig, ax = plt.subplots(figsize=figsize)
    n = len(labels)
    ys = list(range(n))[::-1]
    mags = [abs(v) for v in vals]
    ax.barh(ys, mags, color=colors, height=0.62)
    for yy, m, v, c, i in zip(ys, mags, vals, colors, range(n)):
        ax.text(m + max(mags) * 0.012, yy, f"{_minus(d) if v < 0 else '+'}{m:.2f}%", va="center", fontsize=fs,
                color=c if i in bold else "black", fontweight="bold" if i in bold else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=fs)
    for i, lab in enumerate(ax.get_yticklabels()):
        if (n - 1 - ys[i]) in bold:
            lab.set_fontweight("bold")
    ax.set_xlim(0, max(mags) * 1.16)
    ax.xaxis.set_visible(False)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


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


def fig_select(d, path):
    labels = [d.t("kNN（直交座標）", "kNN, Cartesian"), d.t("kNN ＋ 球面座標", "kNN + spherical"),
              d.t("走査候補 ＋ 特徴の類似度（GLIC どおり）", "scan-aware + feature similarity (as GLIC)"),
              d.t("走査候補 ＋ 距離", "scan-aware + distance"),
              d.t("走査候補 ＋ 全候補に重み（選ばない）", "scan-aware + soft weights (no selection)"),
              d.t("走査候補 ＋ 学習したスコア", "scan-aware + learned score")]
    fig_hbars(d, path, labels, [-2.25, -3.88, -3.39, -4.05, -4.93, -5.02],
              [GFA_C] * 5 + [BEST_C], figsize=(10.6, 3.4), bold=(5,))


def fig_combo(d, path):
    labels = [d.t("ELiC ＋ 市松模様（GFA なし）", "ELiC + checkerboard (no GFA)"),
              d.t("ELiC ＋ 市松模様 ＋ 5×5×5（GFA なし）", "ELiC + checkerboard + 5×5×5 (no GFA)"),
              d.t("GFA-3D（距離で選ぶ）", "GFA-3D (distance)"), d.t("GFA-3D × 2 層", "GFA-3D × 2 layers"),
              d.t("GFA-3D ＋ 市松模様", "GFA-3D + checkerboard"), d.t("GFA-3D × 2 ＋ 市松模様", "GFA-3D × 2 + checkerboard"),
              d.t("GFA-3D × 2 ＋ 市松模様 ＋ 5×5×5", "GFA-3D × 2 + checkerboard + 5×5×5")]
    fig_hbars(d, path, labels, [-2.30, -5.12, -4.05, -6.01, -7.11, -8.44, -9.72],
              [BASE_C, BASE_C, GFA_C, GFA_C, GFA_C, GFA_C, BEST_C], figsize=(10.6, 3.6), bold=(6,))


def fig_settings(d, path):
    labels = [d.t("KITTI（通常の学習）", "KITTI (standard)"), d.t("長い学習（2.5 倍）", "longer training (2.5×)"),
              d.t("nuScenes（32 本）", "nuScenes (32 lasers)"), d.t("ベースを RENO に", "RENO as the base"),
              d.t("ベースを ELiC-Large に", "ELiC-Large as the base")]
    fig_hbars(d, path, labels, [-4.05, -5.05, -6.40, -6.06, -4.82], [BASE_C] + [GFA_C] * 4, figsize=(6.2, 5.0), fs=15)


def fig_levels(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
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
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = ["4", "8", "16", "32", "64"]
    ax.plot(x, [0.02, 0.20, 0.84, 1.31, 1.50], "s-", color="tab:gray", label=d.t("SparsePCGC（公式）", "SparsePCGC (official)"))
    ax.plot(x, [0.03, 0.36, 1.13, 1.63, 1.75], "o-", color="tab:blue", label=d.t("GFA なし", "no GFA"))
    ax.plot(x, [1.68, 2.09, 2.32, 2.27, 2.00], "^-", color="tab:red", label="+ GFA-3D")
    ax.set_xlabel(d.t("格子の間隔 (mm)　← 細かい", "grid spacing (mm)  ← finer"))
    ax.set_ylabel(d.t("D1 PSNR の改善 (dB)", "D1 PSNR gain (dB)"))
    ax.set_ylim(0, 2.6)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_recovery(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    x = [25, 50, 75, 100]
    ax.plot(x, [80.1, 81.3, 90.8, 91.5], "s-", color="tab:gray", label=d.t("GFA なし", "no GFA"))
    ax.plot(x, [52.3, 67.2, 88.9, 90.7], "o-", color="tab:red", label=d.t("GFA（両側）", "GFA (both sides)"))
    ax.set_xticks(x)
    ax.set_ylim(45, 100)
    ax.set_xlabel(d.t("学習の進み (%)", "training progress (%)"))
    ax.set_ylabel(d.t("正しく復元できた点 (%)", "points recovered (%)"))
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_bits(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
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
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, fontsize=12, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_time(d, path):
    _style(d.lang)
    fig, ax = plt.subplots(figsize=(8.4, 1.8))
    y = [1, 0]
    segs = [(d.t("ELiC 本体", "ELiC network"), [57, 57], "tab:gray"),
            (d.t("候補づくり", "building candidates"), [0, 38], "tab:orange"),
            (d.t("選別", "selection"), [0, 7], "tab:green"),
            (d.t("集約（近傍の特徴を集める）", "aggregation (gathering neighbours)"), [0, 82], "tab:red"),
            (d.t("その他", "other"), [0, 6], "lightgray")]
    left = [0, 0]
    for name, vals, col in segs:
        ax.barh(y, vals, left=left, color=col, height=0.5, label=name)
        left = [a + b for a, b in zip(left, vals)]
    ax.text(57 + 3, 1, "57 ms", va="center", fontsize=12)
    ax.text(left[1] + 3, 0, d.t("約 190 ms", "~190 ms"), va="center", fontsize=12)
    ax.set_yticks(y)
    ax.set_yticklabels(["ELiC", d.t("ELiC + GFA-3D\n（kNN で選ぶ形）", "ELiC + GFA-3D\n(kNN selection)")])
    ax.set_xlim(0, 225)
    ax.set_xlabel(d.t("1 フレームの時間 (ms)　ネットワーク部分、RTX 4070 Ti SUPER、最初の実装",
                      "time per frame (ms): network part, RTX 4070 Ti SUPER, first implementation"), fontsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=11)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def make_figs(d, out_dir):
    fd = os.path.join(out_dir, "figs")
    os.makedirs(fd, exist_ok=True)
    paths = {}
    for name, fn in (("isolated", fig_isolated), ("select", fig_select), ("combo", fig_combo),
                     ("settings", fig_settings), ("levels", fig_levels), ("refine", fig_refine),
                     ("recovery", fig_recovery), ("bits", fig_bits), ("time", fig_time)):
        paths[name] = os.path.join(fd, f"{name}_{d.lang}.png")
        fn(d, paths[name])
    return paths


# =========================================================================================== diagrams
def img_h(path, w):
    """Displayed height of a picture inserted at width w."""
    iw, ih = Image.open(path).size
    return w * ih / iw


def fit(s, path, x, y, w, h):
    """Picture centred in the box (x, y, w, h), aspect ratio kept."""
    iw, ih = Image.open(path).size
    f = min(w / iw, h / ih)
    return picture(s, path, x + (w - iw * f) / 2, y + (h - ih * f) / 2, w=iw * f, h=ih * f)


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


def centred_flow(s, y, labels, widths, kinds, h=0.75, gap=0.4, size=14, x0=0.0, width=13.333):
    total = sum(widths) + gap * (len(widths) - 1)
    flow(s, x0 + (width - total) / 2, y, labels, widths, kinds, h=h, gap=gap, size=size)


def block_arrow(s, x, y, w=0.42, h=0.34):
    sh = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = BLUE
    sh.line.fill.background()
    sh.shadow.inherit = False


def caption(s, x, y, w, txt, align=PP_ALIGN.LEFT):
    text(s, x, y, w, 0.3, [txt], size=11, color=GREY, align=align)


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


def children_example(s, d, x, y):
    """One node: its 8 children drawn as two 2x2 layers, one occupied, and the 8-bit code."""
    c = 0.4
    for L, (lab, ox) in enumerate(((d.t("下の層", "lower"), x), (d.t("上の層", "upper"), x + 2 * c + 0.25))):
        for i in range(2):
            for j in range(2):
                o = i + 2 * (1 - j) + 4 * L
                box(s, ox + i * c, y + j * c, c, c, txt=str(o), fill=LIGHT_BLUE if o == 5 else WHITE, line=EDGE, lw=0.75,
                    size=11, color=INK)
        text(s, ox, y + 2 * c + 0.02, 2 * c, 0.3, [lab], size=11, color=GREY, align=PP_ALIGN.CENTER)
    ax = x + 4 * c + 0.4
    arrow(s, ax, y + c, ax + 0.45, y + c)
    block(s, ax + 0.55, y + c - 0.3, 1.55, 0.6, "0010 0000", size=15)
    text(s, ax + 0.45, y + c + 0.33, 1.8, 0.3, [d.t("占有コード", "occupancy code")], size=11, color=GREY, align=PP_ALIGN.CENTER)
    text(s, x - 0.05, y + 2 * c + 0.38, 5.4, 0.35,
         [d.t("例：1 つのノードの 8 つの子のうち、5 番だけに点がある", "Example: of a node's 8 children, only child 5 is occupied")],
         size=13, color=GREY_D)


def neigh_grids(s, d, x, y):
    """3x3 neighbourhood (2-D view) around a node: some neighbours at a coarse level, none at a fine level."""
    c = 0.34
    cases = [(d.t("粗いレベル：近傍がある", "coarse level: neighbours"), {(0, 1), (1, 0), (2, 2), (0, 2), (2, 1)}),
             (d.t("細かいレベル：窓の中が空", "fine level: empty window"), set())]
    for k, (lab, occ) in enumerate(cases):
        gx = x + k * 2.9
        for i in range(3):
            for j in range(3):
                fill = RED if (i, j) == (1, 1) else (LIGHT_BLUE if (i, j) in occ else WHITE)
                box(s, gx + i * c, y + j * c, c, c, fill=fill, line=EDGE, lw=0.75)
        text(s, gx - 0.75, y + 3 * c + 0.05, 3 * c + 1.5, 0.3, [lab], size=13, color=INK, align=PP_ALIGN.CENTER)
    arrow(s, x + 3 * c + 0.45, y + 1.5 * c, x + 2.9 - 0.45, y + 1.5 * c)
    text(s, x - 0.3, y + 3 * c + 0.4, 5.9, 0.3,
         [d.t("赤：予測するノード　青：点のあるマス（3×3×3 を 2 次元で表示）", "red: node to predict, blue: occupied cells (3×3×3 shown in 2-D)")],
         size=12, color=GREY)


def offset_example(s, d, x, y):
    """Decoded grid points (grey, cell centres) moved to their true positions (red)."""
    c = 0.62
    offs = [(0.15, -0.17), (-0.19, 0.1), (0.16, 0.18), (-0.12, -0.18), (0.2, 0.06), (-0.17, 0.15)]
    for k, (dx, dy) in enumerate(offs):
        i, j = k % 3, k // 3
        box(s, x + i * c, y + j * c, c, c, fill=WHITE, line=RING, lw=0.75)
        cx, cy = x + (i + 0.5) * c, y + (j + 0.5) * c
        arrow(s, cx, cy, cx + dx * 0.85, cy + dy * 0.85, color=RED)
        oval(s, cx, cy, 0.05, fill=DOT)
        oval(s, cx + dx, cy + dy, 0.05, fill=RED)
    text(s, x + 3 * c + 0.25, y + 0.1, 3.4, 1.1, [
        {"t": [("● ", {"color": DOT}), (d.t("復号した格子点", "decoded grid points"), {})]},
        {"t": [("● ", {"color": RED}), (d.t("本来の位置（ずれを予測）", "true positions (offset predicted)"), {})]}],
         size=13, space=4)


def ring_sketch(s, d, x, y, w):
    """Three scan rings, a node with its (empty) 3x3x3 window, and arrows from neighbours on the rings."""
    cx = x + w / 2
    bases = [y + 0.55, y + 1.75, y + 2.95]
    curv = 0.045

    def ry(base, px):
        return base + curv * (px - cx) ** 2

    for base in bases:
        polyline(s, [(x + 0.1 + i * (w - 0.2) / 30, ry(base, x + 0.1 + i * (w - 0.2) / 30)) for i in range(31)],
                 color=RING, w=1.0)
    phases = [0.28, 0.0, 0.22]
    for base, ph in zip(bases, phases):
        for k in range(-6, 7):
            px = cx + ph + k * 0.48
            if x + 0.15 < px < x + w - 0.15 and not (base == bases[1] and k == 0):
                oval(s, px, ry(base, px), 0.05, fill=DOT)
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


def ring_panel(s, x, y, w, h, mode):
    """Three ring segments; mode 'window' (fixed window), 'knn' (Cartesian kNN), 'scan' (scan-aware candidates)."""
    cx, cy = x + w / 2, y + h / 2
    pts = []
    for ri, base in enumerate((cy - 0.8, cy, cy + 0.8)):
        polyline(s, [(x + 0.12 + j * (w - 0.24) / 30, base + 0.035 * (x + 0.12 + j * (w - 0.24) / 30 - cx) ** 2)
                     for j in range(31)], color=RING, w=0.8)
        for k in range(-4, 5):
            px = cx + k * 0.35 + (0 if ri == 1 else 0.13)
            if x + 0.1 < px < x + w - 0.1:
                pts.append((px, base + 0.035 * (px - cx) ** 2, ri, k))
    if mode == "knn":
        nbr = [p for p in pts if p[2] == 1 and p[3] in (-2, -1, 1, 2)]
    elif mode == "scan":
        nbr = [p for p in pts if (p[2] == 1 and p[3] in (-1, 1)) or (p[2] != 1 and p[3] in (-1, 0))]
    else:
        nbr = []
    for px, py, _, _ in nbr:
        line(s, cx, cy, px, py, color=RED, w=1.5)
    for p in pts:
        if p[2] == 1 and p[3] == 0:
            continue
        oval(s, p[0], p[1], 0.048, fill=RED if p in nbr else DOT)
    if mode == "window":
        box(s, cx - 0.22, cy - 0.22, 0.44, 0.44, fill=PINK, line=RED, lw=1.25)
    oval(s, cx, cy, 0.075, fill=RED, line=WHITE, lw=1.0)


def gap_sketch(s, d, x, y, w):
    """Two rings with dense points and a tiny window on one of them: the window is far smaller than the ring gap."""
    y1, y2, sp = y + 0.3, y + 1.4, 0.24
    for yy, ph in ((y1, 0.12), (y2, 0.0)):
        line(s, x, yy, x + w, yy, color=RING, w=1.0)
        k = 0
        while x + 0.15 + ph + k * sp < x + w - 0.05:
            oval(s, x + 0.15 + ph + k * sp, yy, 0.032, fill=DOT)
            k += 1
    nx = x + 0.15 + 9 * sp
    box(s, nx - 0.08, y2 - 0.08, 0.16, 0.16, fill=PINK, line=RED, lw=1.0)
    oval(s, nx, y2, 0.04, fill=RED)
    ax = nx + 0.75
    line(s, ax, y2 - 0.05, ax, y1 + 0.05, color=INK, w=1.0, both=True)
    text(s, ax + 0.1, (y1 + y2) / 2 - 0.17, 2.6, 0.35, [d.t("リングの間隔", "gap between rings")], size=13, color=INK)
    text(s, x, y2 + 0.12, nx - x + 0.35, 0.3, [d.t("3×3×3 の窓", "3×3×3 window")], size=13, color=RED, align=PP_ALIGN.RIGHT)
    text(s, x, y2 + 0.45, w, 0.3, [d.t("模式図：細かい格子では、窓はリングの間隔よりずっと小さい", "Schematic: on fine grids the window is far smaller than the ring gap")],
         size=11, color=GREY)


def checker_steps(s, d, x, y):
    """2-D sketch of the two-group (checkerboard) coding order."""
    c, n = 0.34, 4
    grid_w = n * c
    occ = {(0, 1), (1, 0), (1, 3), (2, 2), (3, 1), (0, 3), (2, 0), (3, 2), (1, 1), (2, 3)}
    titles = [d.t("① 子を 2 組に分ける", "1. Split the children"), d.t("② 1 組目を先に送る", "2. Send group 1 first"),
              d.t("③ 2 組目は 1 組目を見て予測", "3. Predict group 2 from group 1")]
    step = 4.05
    for k in range(3):
        gx = x + k * step
        text(s, gx - 1.0, y - 0.5, grid_w + 2.0, 0.35, [titles[k]], size=15, bold=True, align=PP_ALIGN.CENTER)
        for i in range(n):
            for j in range(n):
                g1 = (i + j) % 2 == 0
                box(s, gx + i * c, y + j * c, c, c, fill=PALE_BLUE if g1 else LIGHT_ORANGE, line=WHITE, lw=1.0)
                show = (k >= 1 and g1) or (k == 2 and not g1)
                if show and (i, j) in occ:
                    oval(s, gx + (i + 0.5) * c, y + (j + 0.5) * c, 0.07, fill=BLUE if g1 else ORANGE)
        if k < 2:
            arrow(s, gx + grid_w + 0.45, y + grid_w / 2, gx + step - 0.45, y + grid_w / 2)
    text(s, x - 0.2, y + grid_w + 0.2, 3 * step, 0.35, [
        {"t": [("■ ", {"color": PALE_BLUE}), (d.t("1 組目　", "group 1   "), {}), ("■ ", {"color": LIGHT_ORANGE}),
               (d.t("2 組目　", "group 2   "), {}), ("● ", {"color": BLUE}), ("● ", {"color": ORANGE}),
               (d.t("点のある子", "occupied children"), {})]}], size=13, color=GREY_D)


def elic_diagram(s, d, x, y):
    rows = [(d.t("粗いレベル", "Coarse level"), [d.t("疎な畳み込み\nの特徴", "Sparse-conv\nfeatures"), d.t("占有の確率", "Occupancy\nprobability"),
                                                d.t("符号化", "Coding")], [2.0, 1.9, 1.5], ["plain", "plain", "plain"]),
            (d.t("細かいレベル", "Fine level"), [d.t("疎な畳み込み\nの特徴", "Sparse-conv\nfeatures"), d.t("GFA-3D\n（今回）", "GFA-3D\n(ours)"),
                                               d.t("占有の確率", "Occupancy\nprobability"), d.t("符号化", "Coding")],
             [2.0, 1.5, 1.9, 1.5], ["plain", "gfa", "plain", "plain"])]
    for r, (lab, labels, ws, kinds) in enumerate(rows):
        yy = y + r * 1.25
        text(s, x, yy + 0.18, 1.8, 0.45, [lab], size=15, bold=True)
        flow(s, x + 1.9, yy, labels, ws, kinds, h=0.72, gap=0.38, size=13)
    ax = x + 1.9 + 1.0
    arrow(s, ax, y + 0.74, ax, y + 1.23, color=RED)
    text(s, ax + 0.12, y + 0.8, 4.0, 0.35, [d.t("特徴を次のレベルへ渡す", "features passed to the next level")], size=12, color=RED)


def transform_flow(s, d, x, y):
    """Analysis / synthesis with the coarse skeleton sent by ELiC (U-shaped flow)."""
    h, gap = 0.78, 0.45
    top = [(d.t("点群（16 bit）", "Points (16 bit)"), 2.0, "plain"), (d.t("符号化側の変換\n＋ GFA-3D", "Analysis transform\n+ GFA-3D"), 2.6, "gfa"),
           (d.t("粗い骨格（13 bit）\n＋ 潜在表現", "Coarse skeleton (13 bit)\n+ latent"), 3.2, "plain")]
    bot = [(d.t("復元した点群", "Decoded points"), 2.0, "plain"), (d.t("復号側の変換\n＋ GFA-3D", "Synthesis transform\n+ GFA-3D"), 2.6, "gfa"),
           (d.t("粗い骨格\n＋ 潜在表現", "Coarse skeleton\n+ latent"), 3.2, "plain")]
    xs = [x, x + 2.0 + gap, x + 2.0 + gap + 2.6 + gap]
    for (lab, w, k), xx in zip(top, xs):
        block(s, xx, y, w, h, lab, k, size=13)
    for (lab, w, k), xx in zip(bot, xs):
        block(s, xx, y + 1.75, w, h, lab, k, size=13)
    arrow(s, xs[0] + 2.04, y + h / 2, xs[1] - 0.04, y + h / 2)
    arrow(s, xs[1] + 2.64, y + h / 2, xs[2] - 0.04, y + h / 2)
    arrow(s, xs[2] - 0.04, y + 1.75 + h / 2, xs[1] + 2.64, y + 1.75 + h / 2)
    arrow(s, xs[1] - 0.04, y + 1.75 + h / 2, xs[0] + 2.04, y + 1.75 + h / 2)
    mx = xs[2] + 1.6
    arrow(s, mx, y + h + 0.04, mx, y + 1.71)
    text(s, mx + 0.12, y + h + 0.1, 4.3, 0.85, [d.t("送る：骨格は ELiC で可逆に", "Sent: skeleton losslessly by ELiC,"),
                                                d.t("潜在表現は確率モデルで", "latent with an entropy model")], size=12, color=GREY_D, space=1)


def warm_protocol(s, d, x, y):
    block(s, x, y + 0.55, 2.6, 0.8, d.t("学習済みのモデル\n（GFA なし）", "Trained model\n(no GFA)"), size=13)
    block(s, x + 3.4, y, 3.4, 0.7, d.t("GFA なしのまま学習を続ける\n（比較の相手）", "Continue without GFA\n(reference)"), size=13)
    block(s, x + 3.4, y + 1.2, 3.4, 0.7, d.t("GFA-3D を足して\n学習を続ける", "Add GFA-3D and\ncontinue training"), "soft", size=13)
    block(s, x + 7.6, y + 0.55, 2.4, 0.8, d.t("検証の損失を\n比べる", "Compare the\nvalidation loss"), size=13)
    arrow(s, x + 2.64, y + 0.8, x + 3.36, y + 0.35)
    arrow(s, x + 2.64, y + 1.1, x + 3.36, y + 1.55)
    arrow(s, x + 6.84, y + 0.35, x + 7.56, y + 0.8)
    arrow(s, x + 6.84, y + 1.55, x + 7.56, y + 1.1)


def d1d2_figure(s, d, x, y):
    px, py = x + 1.6, y + 2.2
    line(s, x, py, x + 4.2, py, color=EDGE, w=1.5)
    text(s, x, py + 0.1, 2.6, 0.3, [d.t("元の点と、その接平面", "original point and its tangent plane")], size=12, color=BLUE)
    qx, qy = px + 1.0, py - 1.45
    line(s, px, py, qx, qy, color=BLUE, w=1.75)
    line(s, qx, qy, qx, py, color=RED, w=1.75, dash=True)
    oval(s, px, py, 0.07, fill=BLUE)
    oval(s, qx, qy, 0.07, fill=RED)
    text(s, qx - 0.3, qy - 0.42, 1.6, 0.3, [d.t("復元した点", "decoded point")], size=12, color=RED)
    text(s, px - 0.05, py - 1.1, 0.8, 0.3, ["D1"], size=15, bold=True, color=BLUE)
    text(s, qx + 0.1, py - 0.85, 0.8, 0.3, ["D2"], size=15, bold=True, color=RED)


# =========================================================================================== slides
def s_title(d):
    d.title_slide("Progress Report", [
        (d.t("（氏名）", "(Name)"), 20, GREY, False),
        (d.t("（学年）　Katto Lab", "(Year) master course student at Katto Lab"), 20, GREY, False)],
        d.t("本日は、疎な LiDAR 点群のジオメトリ圧縮に、画像圧縮の GLIC の考え方を持ち込む研究の進捗を報告します。",
            "Today I will report my progress on bringing ideas from GLIC, a learned image codec, to geometry compression "
            "of sparse LiDAR point clouds."))


def s_topic(d):
    s = d.blank(d.t("テーマはこちらです。点群圧縮の基本と関連研究を説明したあと、GLIC の考え方と提案手法、3 つの実験の結果、今後の予定を話します。",
                    "This is the topic. I will cover the basics of point cloud coding and related work, then GLIC and our method, "
                    "the results of three experiments, and the next steps."))
    text(s, 0.75, 2.55, 11.8, 1.6, [d.t("疎な LiDAR 点群のジオメトリ圧縮への", "Adaptive Graph Aggregation (GLIC) for"),
                                    d.t("GLIC 型の適応的グラフ集約の導入", "Sparse LiDAR Geometry Compression")], size=30, space=2)
    text(s, 0.78, 4.3, 11.8, 0.5, [d.t("走査構造に合わせたグラフ集約と、3 か所での検証", "Scan-aware graph aggregation, tested at three places in the codec")],
         size=20, color=GREY)


def s_overview(d):
    s = d.content(d.t("研究の問いと、ここまでの結果", "Question and Findings So Far"),
                  d.t("最初に全体像です。問いは、固定の窓の外にある点を、圧縮の手がかりとして使えるか、です。\n"
                      "グラフ集約を 3 か所に入れて試しました。予測側では、可逆のまま ELiC よりビットが 9.72% 減りました。今の最良で、学習 1 回の結果です。復号後の補正では、ビットを変えずに D1 の BD-rate で 15% 改善しました。GLIC 本来の使い方の変換側では、学習済みのモデルに足すと損失が 2〜3% 下がりました。\n"
                      "3 つは指標が違うので、数値どうしは比べないでください。ここから、基本の説明、関連研究、提案手法、結果の順に話します。",
                      "First, the big picture. The question is whether points outside the fixed window can serve as context for "
                      "compression.\n"
                      "We inserted graph aggregation at three places. On the prediction side, still lossless, bits drop by 9.72% "
                      "against ELiC; this is our best so far, from one training run. In post-decoding refinement, D1 BD-rate improves "
                      "by 15% at the same bits. On the transform side, GLIC's own usage, adding it to a trained model lowers the loss "
                      "by 2 to 3%.\n"
                      "The three use different metrics, so please do not compare the numbers with each other. Next: the basics, "
                      "related work, our method and the results."),
                  ["**" + d.t("窓の外にある点を、圧縮の手がかりとして使えるか？", "Can points outside a local window help compression?") + "**"],
                  box=(0.62, 1.25, 12.1, 0.8), sizes=d.t((24, 20), (24, 20)))
    rows = [[d.t("入れた場所", "Place"), d.t("何を良くするか", "What improves"), d.t("結果", "Result")],
            [d.t("① 予測側（可逆）", "1. Prediction side (lossless)"), d.t("同じ点群を、より少ないビットで送る", "the same points with fewer bits"),
             d.t("ビット −9.72%（ELiC 比）", "bits −9.72% (vs. ELiC)")],
            [d.t("② 復号後の補正", "2. Post-decoding refinement"), d.t("ビットはそのまま、位置を良くする", "same bits, better point positions"),
             "D1 BD-rate −15.13%"],
            [d.t("③ 変換側（GLIC 本来）", "3. Transform side (GLIC's use)"), d.t("点群を潜在表現に変えて送る", "points sent through a latent"),
             d.t("損失 −2.0〜−2.9%", "loss −2.0 to −2.9%")]]
    booktabs(s, 0.9, 2.25, 11.55, rows, [3.6, 4.6, 3.35], size=18, row_h=0.62, shade_rows=(1,))
    bullets(s, 0.62, 5.05, 12.1, 1.2, [d.t("効いたのは、LiDAR の走査に合わせて作り直したグラフ", "What worked: a graph redesigned for the LiDAR scan")],
            size=d.t(20, 22))


def s_task(d, R):
    s = d.content(d.t("タスク：LiDAR 点群のジオメトリ圧縮", "Task: LiDAR Point Cloud Geometry Compression"),
                  d.t("タスクの確認です。点群は、物体の表面を 3 次元の点の集合で表したものです。自動運転では LiDAR がフレームごとに点群を出すので、データ量が大きく、圧縮が必要になります。\n"
                      "今回扱うのはジオメトリ、つまり点の位置 x, y, z の圧縮です。色や反射強度は扱いません。左の図は KITTI のスキャンの例で、色は高さを表しているだけです。\n"
                      "送る側で点群をビット列に変え、受け取る側で点群に戻します。少ないビットで、位置をなるべく正確に戻すのが目標です。",
                      "First, the task. A point cloud represents surfaces as a set of 3-D points. In autonomous driving a LiDAR "
                      "produces one per frame, so the data volume is large and compression is needed.\n"
                      "We compress geometry: the positions x, y, z. Colour and reflectance are not coded. The figure is a KITTI scan; "
                      "colour only shows height.\n"
                      "The encoder turns the point cloud into a bitstream and the decoder turns it back. The goal is few bits with "
                      "accurate positions."),
                  [d.t("点群 = 物体の表面の **3 次元の点の集合**", "Point cloud: surfaces as a **set of 3-D points**"),
                   (d.t("LiDAR はフレームごとに大量の点を出す", "A LiDAR outputs many points every frame"), 1),
                   d.t("今回は点の**位置 (x, y, z)** を圧縮する", "We compress the **positions (x, y, z)**"),
                   (d.t("色や反射強度は扱わない（ジオメトリ圧縮）", "No colour or reflectance (geometry compression)"), 1),
                   d.t("**少ないビット**で、**位置を正確に**戻したい", "Goal: **few bits**, **accurate positions**")],
                  box=(6.55, 1.3, 6.2, 3.0), sizes=d.t((22, 18), (22, 18)))
    p = os.path.join(R, "lidar_scene.png")
    if os.path.exists(p):
        pic = fit(s, p, 0.5, 1.3, 5.9, 4.0)
        caption(s, 0.5, (pic.top + pic.height) / 914400 + 0.05, 5.9, d.t("KITTI のスキャンの例（色は高さ）", "A KITTI scan (colour shows height)"),
                align=PP_ALIGN.CENTER)
    fy = 4.6
    flow(s, 7.0, fy, [d.t("点群", "Points"), d.t("ビット列", "Bitstream"), d.t("点群", "Points")], [1.45, 1.65, 1.45],
         ["plain", "soft", "plain"], h=0.72, gap=0.66, size=16)
    text(s, 7.0 + 1.45, fy - 0.34, 0.66, 0.3, [d.t("圧縮", "encode")], size=12, color=GREY_D, align=PP_ALIGN.CENTER)
    text(s, 7.0 + 1.45 + 0.66 + 1.65, fy - 0.34, 0.66, 0.3, [d.t("復元", "decode")], size=12, color=GREY_D, align=PP_ALIGN.CENTER)


def s_quant(d, R):
    s = d.content(d.t("量子化と可逆圧縮", "Quantization and Lossless Coding"),
                  d.t("次に、可逆という言葉の意味です。座標はまず決まった間隔の格子に丸めます。これが量子化です。そのあと、格子点の集合を可逆に送ります。\n"
                      "なので、位置の誤差は量子化で決まり、同じ格子で比べるなら、どのコーデックでも復元される点群は同じです。予測側の実験では、この同じ格子の上でビットだけを比べます。\n"
                      "下は実際のスキャンの地面の一部です。4 mm の格子では元とほとんど変わりませんが、64 mm では点が格子にまとまります。格子が細かいほど元に近いぶん、ビットは増えます。",
                      "Next, what 'lossless' means here. Coordinates are first rounded to a grid with a fixed spacing; that is "
                      "quantization. The set of grid points is then sent losslessly.\n"
                      "So the position error is set by quantization: on the same grid, every codec reconstructs the same points. On "
                      "the prediction side we compare only bits on the same grid.\n"
                      "Below is a patch of ground from a real scan. A 4 mm grid hardly changes it; with 64 mm the points snap to the "
                      "grid. Finer grids stay closer to the original but cost more bits."),
                  [d.t("座標を格子に丸めて（**量子化**）、格子点の集合を**可逆に**送る", "Round coordinates to a grid (**quantization**), then send the grid points **losslessly**"),
                   (d.t("位置の誤差は量子化で決まる → 同じ格子なら、復元される点群は同じ", "The error comes from quantization → on the same grid, the decoded points are identical"), 1),
                   (d.t("格子が細かいほど元に近いが、ビットは増える", "Finer grids are closer to the original but need more bits"), 1)],
                  box=(0.62, 1.2, 12.1, 1.75), sizes=d.t((20, 18), (21, 18)))
    labels = [d.t("量子化前", "Original"), d.t("格子 4 mm", "4 mm grid"), d.t("格子 64 mm", "64 mm grid")]
    for k, (name, lab) in enumerate(zip(("quantization_input.png", "quantization_q004.png", "quantization_q064.png"), labels)):
        x = 1.15 + k * 4.0
        p = os.path.join(R, name)
        text(s, x, 3.05, 2.85, 0.35, [lab], size=16, bold=True, align=PP_ALIGN.CENTER)
        if os.path.exists(p):
            pic = picture(s, p, x, 3.45, w=2.85, h=2.85)
            pic.line.color.rgb = RING
            pic.line.width = Inches(0.01)
        if k < 2:
            arrow(s, x + 3.0, 4.88, x + 3.85, 4.88)
    caption(s, 0.62, 6.38, 12.1, d.t("実際のスキャンの地面の一部を真上から見た図（色は高さ）", "A patch of ground from a real scan, seen from above (colour shows height)"),
            align=PP_ALIGN.CENTER)


def s_octree(d):
    s = d.content(d.t("八分木による占有の符号化", "Octree Occupancy Coding"),
                  d.t("では、格子点の集合をどう送るかです。主流は八分木で、右上の図のように、点のあるマスだけを 8 つに分けていきます。\n"
                      "各ノードでは、8 つの子のどれに点があるかを 8 ビットの占有コードで表します。左下の例では 5 番の子だけに点があります。粗いレベルから細かいレベルへ順に送り、受け取る側も同じ順で占有コードから座標を作ります。\n"
                      "このコードを文脈モデルで予測し、その確率で算術符号をかけます。",
                      "How do we send the grid points? The mainstream is the octree: as in the top-right figure, only occupied "
                      "cells are split into eight.\n"
                      "For each node, an 8-bit occupancy code says which children are occupied; in the bottom-left example only child "
                      "5 is. Levels are sent from coarse to fine, and the decoder rebuilds the coordinates from the codes in the same "
                      "order.\n"
                      "A context model predicts these codes and an arithmetic coder uses those probabilities."),
                  [d.t("点のあるマスだけを 8 つに分け、**どの子に点があるか**を送る", "Split only occupied cells into 8 and send **which children are occupied**"),
                   (d.t("8 つの子の有無 = 8 bit の占有コード", "8 children = an 8-bit occupancy code"), 1),
                   d.t("粗いレベルから細かいレベルへ、順に送る", "Levels are sent from coarse to fine"),
                   (d.t("受け取る側も同じ順で、占有コードから座標を作る", "The decoder rebuilds coordinates in the same order"), 1)],
                  box=(0.62, 1.2, 6.3, 3.2), sizes=d.t((20, 17), (21, 18)))
    children_example(s, d, 0.95, 4.6)
    octree_figure(s, d, 7.35, 1.55)
    flow(s, 7.0, 3.95, [d.t("占有コード\n（8 bit）", "Occupancy code\n(8 bit)"), d.t("文脈モデル\n（確率を予測）", "Context model\n(probabilities)"),
                        d.t("算術符号", "Arithmetic\ncoder")], [1.75, 1.75, 1.4], ["plain", "soft", "plain"], gap=0.38, size=13)


def s_entropy(d):
    s = d.content(d.t("確率をうまく予測できるとビットが減る", "Better Prediction, Fewer Bits"),
                  d.t("圧縮の性能は、占有コードの確率をどれだけうまく予測できるかで決まります。算術符号では、確率 p と予測したコードを、およそ マイナス log2 p ビットで送れます。\n"
                      "下の例のように、正解に 0.125 の確率しか付けられなければ 3 ビットかかりますが、0.8 を付けられれば 0.3 ビットほどで済みます。数値は説明用の例です。\n"
                      "なので、確率モデルにどんな手がかりを渡すかが大事です。今回の主線は、ここに窓の外の近傍の情報を渡すことです。",
                      "Compression performance comes down to how well the occupancy codes are predicted. An arithmetic coder spends "
                      "about minus log2 p bits on a code predicted with probability p.\n"
                      "In the example, a probability of 0.125 for the right code costs 3 bits, while 0.8 costs only about 0.3 bits. "
                      "These numbers are illustrative.\n"
                      "So what matters is which context the probability model gets. Our main line is to give it information from "
                      "neighbours outside the window."),
                  [d.t("文脈モデルが、すでに復号した情報から**占有コードの確率**を予測する", "A context model predicts the **probability of each occupancy code** from decoded data"),
                   d.t("確率 p と予測したコードは、およそ **−log₂ p ビット**で送れる", "A code predicted with probability p costs about **−log₂ p bits**"),
                   (d.t("正解に高い確率を付けられるほど、ビットが減る", "The higher the probability of the right code, the fewer bits"), 1)],
                  box=(0.62, 1.2, 12.1, 2.0), sizes=d.t((20, 18), (21, 18)))
    centred_flow(s, 3.3, [d.t("すでに復号した文脈", "Decoded context"), d.t("確率モデル", "Probability model"), d.t("算術符号", "Arithmetic coder")],
                 [2.6, 2.3, 2.1], ["plain", "soft", "plain"], h=0.7, gap=0.55, size=15)
    rows = [[d.t("予測", "Prediction"), d.t("正解の確率 p", "probability p"), d.t("ビット（−log₂ p）", "bits (−log₂ p)")],
            [d.t("文脈が少ない", "little context"), "0.125", "3.00 bit"],
            [d.t("役立つ文脈がある", "useful context"), "0.800", "0.32 bit"]]
    booktabs(s, 2.4, 4.35, 8.5, rows, [3.6, 2.4, 2.5], size=17, row_h=0.5, align=["l", "r", "r"], shade_rows=(2,))
    caption(s, 2.4, 5.9, 8.5, d.t("数値は説明用の例", "Illustrative numbers"))


def s_families(d):
    s = d.content(d.t("関連研究：2 つの系統", "Related Work: Two Families"),
                  d.t("関連研究は、何を送るかで 2 つの系統に分けられます。\n"
                      "1 つ目は占有を直接送る系統で、さきほどの八分木の占有コードを確率モデルで予測して送ります。RENO や ELiC がこれで、可逆です。\n"
                      "2 つ目は潜在表現を送る変換型で、点群をネットワークで潜在表現に変えて送り、受け取る側で形を戻します。PCGC や PCGCv2 がこれで、画像圧縮の GLIC もこの系統の考え方です。\n"
                      "今回は 1 つ目を主線にしつつ、GLIC 本来の使い方である 2 つ目と、復号後の補正も試しました。",
                      "Related work falls into two families by what is transmitted.\n"
                      "The first sends occupancy directly: the octree's occupancy codes are predicted by a probability model, as in "
                      "RENO and ELiC. This is lossless.\n"
                      "The second is transform coding: a network turns the point cloud into a latent, which is sent and decoded back "
                      "into a shape. PCGC and PCGCv2 work this way, and GLIC in image compression follows the same idea.\n"
                      "Our main line is the first family, and we also tried the second, GLIC's own usage, as well as post-decoding "
                      "refinement."),
                  [d.t("今回は ① を主線にしつつ、② と復号後の補正も試す", "Our main line is 1; we also try 2 and post-decoding refinement")],
                  box=(0.62, 4.85, 12.1, 0.9), sizes=d.t((20, 18), (21, 18)))
    text(s, 0.75, 1.3, 11.9, 0.45, [d.t("① 占有を直接送る（八分木 ＋ 確率モデル）：RENO、ELiC など", "1. Send occupancy directly (octree + entropy model): RENO, ELiC")],
         size=19, bold=True, color=MAROON)
    flow(s, 1.1, 1.9, [d.t("八分木の占有", "Octree occupancy"), d.t("確率を予測", "Predict probabilities"), d.t("占有のビット列", "Occupancy bitstream")],
         [2.9, 2.9, 2.9], ["plain", "soft", "plain"], h=0.72, gap=0.6, size=15)
    text(s, 0.75, 3.05, 11.9, 0.45, [d.t("② 潜在表現を送る（変換型）：PCGC、PCGCv2 など（画像では GLIC）", "2. Send a latent (transform coding): PCGC, PCGCv2 (GLIC for images)")],
         size=19, bold=True, color=MAROON)
    flow(s, 1.1, 3.65, [d.t("点群", "Points"), d.t("変換", "Transform"), d.t("粗い座標 ＋ 潜在表現", "Coarse coordinates + latent"), d.t("復元", "Decode")],
         [1.7, 1.7, 3.9, 1.7], ["plain", "soft", "plain", "plain"], h=0.72, gap=0.55, size=15)


def s_related1(d):
    s = d.content(d.t("関連研究①：八分木 ＋ 確率モデル（可逆）", "Related Work 1: Octree + Entropy Model (Lossless)"),
                  d.t("1 つ目の系統の主な手法です。OctAttention は八分木の広い範囲に注意をかけて性能を上げましたが、復号がとても遅いです。EHEM はそれを速くしましたが、論文でも G-PCC 程度の速さです。\n"
                      "RENO、ELiC、ELiCv2 は実時間で動き、文脈は 3×3×3 の疎な畳み込みで取ります。ELiC は粗いレベルの特徴も引き継ぎます。TopNet や AnyPcc は広い文脈を使って性能は高いのですが、そのぶん遅く、特に TopNet は復号にとても時間がかかります。\n"
                      "つまり、速いものは狭く見て、広く見るものは遅い、という状況です。そこで、実時間のまま窓の外まで適応的に見ることを目標にしました。次に RENO と、今回のベースの ELiC を少し詳しく見ます。",
                      "Main methods of the first family. OctAttention applies attention over a large octree context and compresses "
                      "well, but decodes very slowly; EHEM speeds this up to about G-PCC's latency.\n"
                      "RENO, ELiC and ELiCv2 run in real time, with context from 3×3×3 sparse convolutions; ELiC also carries "
                      "features up from coarser levels. TopNet and AnyPcc use wider context and compress better, but are slower; "
                      "TopNet's decoding in particular is very slow.\n"
                      "So fast methods look narrowly and wide-context ones are slow. Our goal is adaptive, wider context at "
                      "real-time cost. Next, RENO and our base ELiC in a bit more detail."),
                  [d.t("速いものは**局所の窓**で予測する。広く見るものは遅い", "Fast codecs predict from a **local window**; wide-context ones are slow"),
                   d.t("**目標**：実時間のまま、窓の外まで適応的に見る", "**Goal**: adaptive, wider context at real-time cost")],
                  box=(0.62, 5.3, 12.1, 1.25), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("手法", "Method"), d.t("発表", "Venue"), d.t("文脈の取り方", "Context"), d.t("速さ", "Speed")],
            ["G-PCC", d.t("MPEG 標準", "MPEG standard"), d.t("人が設計した規則", "hand-crafted rules"), d.t("中程度（CPU）", "moderate (CPU)")],
            ["OctAttention", "AAAI 2022", d.t("八分木の広い範囲に注意", "attention over a large octree context"), d.t("復号が非常に遅い", "very slow decoding")],
            ["EHEM", "CVPR 2023", d.t("階層的な注意 ＋ グループ化した文脈", "hierarchical attention + grouped context"), d.t("G-PCC 程度（論文）", "≈ G-PCC (reported)")],
            ["RENO", "CVPR 2025", d.t("3×3×3 の疎な畳み込み", "3×3×3 sparse convolution"), d.t("実時間", "real-time")],
            [d.t("ELiC（ベース）", "ELiC (our base)"), "CVPR 2026", d.t("疎な畳み込み ＋ 粗いレベルの特徴", "sparse convolution + coarser-level features"), d.t("実時間", "real-time")],
            ["ELiCv2", "arXiv 2026", d.t("疎な畳み込み ＋ 前のフレーム", "sparse convolution + previous frame"), d.t("実時間", "real-time")],
            ["AnyPcc", "CVPR 2026", d.t("市松模様・チャネルの文脈", "checkerboard / channel context"), d.t("ELiC より遅い", "slower than ELiC")],
            ["TopNet", "CVPR 2025", d.t("スライド窓の注意", "sliding-window attention"), d.t("復号がとても遅い", "very slow decoding")]]
    booktabs(s, 0.9, 1.3, 11.5, rows, [2.3, 1.9, 4.9, 2.4], size=d.t(16, 17), row_h=0.42, shade_rows=(5,))


def s_reno(d, R):
    s = d.content(d.t("RENO：占有コードをまとめて予測", "RENO: Occupancy Codes in One Shot"),
                  d.t("RENO は、実時間で動く学習型の LiDAR コーデックです。図は RENO の論文からで、上の段は、疎テンソルを何段も広げていく方式と、八分木を 1 レベルずつ作る方式で、どちらも遅いとされています。\n"
                      "下の段が RENO で、同じ深さの点を占有コードにまとめて、一度に予測します。文脈は 3×3×3 の疎な畳み込みで取ります。\n"
                      "ELiC はこの RENO を土台にしていて、今回のベースです。",
                      "RENO is a real-time learned LiDAR codec. The figure is from the RENO paper: the top row shows multi-stage "
                      "sparse-tensor upsampling and level-by-level octree generation, both described as slow.\n"
                      "The bottom row is RENO: the points at one depth are converted to occupancy codes and predicted in one shot, "
                      "with context from 3×3×3 sparse convolutions.\n"
                      "ELiC builds on RENO, and ELiC is our base."),
                  [d.t("同じ深さの**占有コードをまとめて**予測する（実時間）", "Predicts the **occupancy codes of one depth together** (real-time)"),
                   d.t("文脈は 3×3×3 の疎な畳み込み。ELiC はこれを土台にしている", "Context from 3×3×3 sparse convolution; ELiC builds on it")],
                  box=(0.62, 1.2, 12.1, 1.25), sizes=d.t((20, 18), (21, 18)))
    p = os.path.join(R, "reno_fig2.png")
    if os.path.exists(p):
        fit(s, p, 0.9, 2.55, 11.5, 3.8)
    caption(s, 0.62, 6.42, 12.1, d.t("出典：RENO（CVPR 2025）Fig. 2", "Source: RENO (CVPR 2025), Fig. 2"))


def s_elic(d):
    s = d.content(d.t("ELiC（今回のベース）", "ELiC (Our Base)"),
                  d.t("今回のベースの ELiC です。ポイントは 3 つです。1 つ目に、粗いレベルで作った特徴を細かいレベルへ渡し、レベルをまたいで文脈を引き継ぎます。点がまばらな細かいレベルでも、粗いレベルの情報を使えます。\n"
                      "2 つ目に、レベルごとの占有の分布に合わせて、いくつかのネットワークから 1 つを選びます。3 つ目に、Morton 順の並びを全レベルで保ち、並べ替えを省いています。\n"
                      "今回はこれをそのまま使い、下の図のように、細かいレベルで占有の確率を出す直前に GFA-3D を足します。",
                      "Our base, ELiC, has three key points. First, features computed at coarser levels are passed on to finer "
                      "levels, so context carries across levels and even sparse fine levels can use coarse information.\n"
                      "Second, for each level it picks one of several networks according to the occupancy distribution. Third, it "
                      "keeps the Morton order across all levels to avoid re-sorting.\n"
                      "We keep all of this and, as in the diagram, add GFA-3D right before the occupancy probabilities at the fine "
                      "levels."),
                  [d.t("粗いレベルの特徴を**細かいレベルへ渡す**（レベルをまたいで文脈を引き継ぐ）", "**Passes features from coarser to finer levels** (context carries across levels)"),
                   d.t("占有の分布に合わせて、複数のネットワークから選ぶ（Bag-of-Encoders）", "Picks one of several networks from the occupancy distribution (Bag-of-Encoders)"),
                   d.t("Morton 順を全レベルで保ち、並べ替えを省く", "Keeps the Morton order across levels (no re-sorting)"),
                   d.t("→ 今回は、細かいレベルで占有の確率を出す直前に **GFA-3D** を足す", "→ We add **GFA-3D** right before the occupancy probabilities at fine levels")],
                  box=(0.62, 1.2, 12.1, 2.55), sizes=d.t((20, 18), (21, 18)))
    elic_diagram(s, d, 0.9, 4.0)
    caption(s, 0.62, 6.42, 12.1, d.t("ELiC（CVPR 2026）をもとに簡略化して作図", "Simplified from ELiC (CVPR 2026)"))


def s_related2(d):
    s = d.content(d.t("関連研究②：変換型・マルチスケール符号化", "Related Work 2: Transform and Multiscale Coding"),
                  d.t("2 つ目の系統は、南京大学のグループの PCGC 系です。PCGC と PCGCv2 は、点群をオートエンコーダで潜在表現に変えて送る変換型で、主に密な点群向けに作られています。PCGCv2 は疎な畳み込みで多段に縮小・拡大します。\n"
                      "SparsePCGC は疎なテンソルのマルチスケール符号化で、可逆と非可逆の両方に対応し、復号後に点の位置を補正するネットワークも持っています。Unicorn はその後継です。\n"
                      "今回は、PCGCv2 を変換側の実験のベースに、SparsePCGC の補正ネットを補正の実験のベースに使っています。そして GLIC がグラフを入れているのも、この「変換」の部分です。次に GLIC を紹介します。",
                      "The second family is the PCGC line from Nanjing University. PCGC and PCGCv2 are transform codecs: an "
                      "autoencoder turns the point cloud into a latent, mainly designed for dense point clouds. PCGCv2 down- and "
                      "up-samples in several stages with sparse convolutions.\n"
                      "SparsePCGC codes multiscale sparse tensors, supports both lossless and lossy coding, and has a network that "
                      "refines point positions after decoding. Unicorn is its successor.\n"
                      "We use PCGCv2 as the base of the transform-side experiment and SparsePCGC's refinement network as the base of "
                      "the refinement experiment. GLIC, too, puts its graph inside such transforms; that is next."),
                  [d.t("変換型（PCGC、PCGCv2）：点群を潜在表現に変えて送る。主に密な点群向け", "Transform codecs (PCGC, PCGCv2): send a latent of the point cloud; mainly for dense clouds"),
                   d.t("SparsePCGC：可逆・非可逆の両方。復号後に点の位置を補正するネットも持つ", "SparsePCGC: lossless and lossy, plus a network that refines points after decoding"),
                   d.t("→ GLIC がグラフを入れているのも、この「変換」の部分", "→ GLIC also puts its graph inside such transforms")],
                  box=(0.62, 4.45, 12.1, 2.1), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("手法", "Method"), d.t("発表", "Venue"), d.t("方式", "Approach"), d.t("本研究での使い方", "Use in this work")],
            ["PCGC", "TCSVT 2021", d.t("3 次元畳み込みのオートエンコーダ（非可逆）", "3-D convolutional autoencoder (lossy)"), "—"],
            ["PCGCv2", "DCC 2021", d.t("疎な畳み込みで多段に縮小・拡大（非可逆）", "multiscale sparse-conv autoencoder (lossy)"), d.t("変換側のベース（実験③）", "transform-side base (Exp. 3)")],
            ["SparsePCGC", "TPAMI 2022", d.t("疎なテンソルのマルチスケール符号化（可逆・非可逆）", "multiscale sparse tensors (lossless / lossy)"), d.t("補正のベース（実験②）", "refinement base (Exp. 2)")],
            ["Unicorn", "TPAMI 2024", d.t("SparsePCGC の後継。静的・動的に対応", "successor of SparsePCGC; static and dynamic"), "—"]]
    booktabs(s, 0.75, 1.35, 11.85, rows, [1.75, 1.6, 5.65, 2.85], size=16, row_h=0.5, shade_rows=(2, 3))


def s_problem(d, F):
    s = d.content(d.t("課題：細かいレベルでは近傍が空", "Problem: Empty Neighbourhood at Fine Levels"),
                  d.t("ここが課題です。LiDAR の点は疎で、細かいレベルほど 3×3×3 の窓の中に他の点がありません。左下の図のように、粗いレベルでは周りに点がありますが、細かいレベルでは窓の中が空です。右のグラフのとおり、一番細かいレベルでは 9 割近くのノードで窓が空でした。\n"
                      "しかも細かいレベルがビットの大半を占めていて、窓が空のノードだけで全体のビットの約 4 割を使っています。ELiC は粗いレベルの特徴を渡してくれますが、細かい位置の手がかりになる近くの点は、窓の外にあります。\n"
                      "なので、窓を広げるのではなく、どこを見るか自体を変える必要があると考えました。",
                      "This is the problem. LiDAR points are sparse, so the finer the level, the emptier the 3×3×3 window. As the "
                      "sketch shows, a coarse node has neighbours while a fine node has none; at the finest level almost 90% of nodes "
                      "have an empty window.\n"
                      "The fine levels take most of the bits, and nodes with an empty window alone use about 40% of all bits. ELiC "
                      "passes down coarse features, but the nearby points that would pin down fine positions lie outside the "
                      "window.\n"
                      "So rather than enlarging the window, we need to change where we look."),
                  [d.t("細かいレベルでは、ほとんどのノードで 3×3×3 の窓に**他の点がない**", "At fine levels, most nodes have **no other point** in the 3×3×3 window"),
                   d.t("細かいレベルがビットの大半を占める", "The fine levels take most of the bits"),
                   (d.t("窓が空のノードだけで、ビットの約 4 割", "Nodes with an empty window alone use about 40% of the bits"), 1),
                   d.t("粗いレベルの特徴は届くが、**近くの点は窓の外**にある", "Coarse features arrive, but **nearby points lie outside the window**")],
                  box=(0.62, 1.2, 6.2, 3.4), sizes=d.t((20, 18), (21, 18)))
    neigh_grids(s, d, 1.35, 4.75)
    picture(s, F["isolated"], 7.0, 1.45, w=5.7)
    caption(s, 7.0, 5.25, 5.7, d.t("公式の ELiC、KITTI、16 bit", "Official ELiC, KITTI, 16-bit"), align=PP_ALIGN.CENTER)


def s_rings(d, R):
    s = d.content(d.t("LiDAR の走査構造", "LiDAR Scan Structure"),
                  d.t("では、手がかりはどこにあるかです。左の図は、実際のスキャンの地面を真上から見たものです。LiDAR はレーザーを回転させて測るので、点はレーザーごとのリングに沿って並びます。\n"
                      "同じリングの上では点が密に並びますが、隣のリングとの間は大きく空いています。細かい格子の 3×3×3 の窓は、このすき間に比べてずっと小さいので、窓の中が空になります。\n"
                      "一方で、同じリングや隣のリングには、近くの点がちゃんとあります。手がかりは、窓の外の、走査に沿った場所にあります。",
                      "So where is the useful context? The figure shows the ground of a real scan from above. A LiDAR spins its "
                      "lasers, so points lie along one ring per laser.\n"
                      "Points are dense along a ring, but the gap to the next ring is large. At fine grids the 3×3×3 window is much "
                      "smaller than this gap, so it is empty.\n"
                      "Yet there are nearby points on the same ring and on the neighbouring rings. The context lies outside the "
                      "window, along the scan."),
                  [d.t("点はレーザーごとの**リング**に沿って並ぶ", "Points lie along **rings**, one per laser"),
                   d.t("リングの上は密だが、**リングの間は大きく空く**", "Dense along a ring, but **large gaps between rings**"),
                   (d.t("細かい格子の 3×3×3 の窓は、すき間よりずっと小さい", "A fine-grid 3×3×3 window is much smaller than these gaps"), 1),
                   d.t("→ 手がかりは**走査に沿って**、窓の外にある", "→ The context lies **along the scan**")],
                  box=(6.05, 1.3, 6.7, 2.9), sizes=d.t((20, 17), (21, 18)))
    gap_sketch(s, d, 6.35, 4.35, 6.2)
    p = os.path.join(R, "lidar_scan_rings.png")
    if os.path.exists(p):
        pic = fit(s, p, 0.75, 1.3, 5.0, 4.75)
        pic.line.color.rgb = RING
        pic.line.width = Inches(0.01)
    caption(s, 0.75, 6.12, 5.0, d.t("実際のスキャンの地面を真上から見た図", "Ground of a real scan, seen from above"), align=PP_ALIGN.CENTER)


def s_glic(d, A):
    s = d.content("GLIC (CVPR 2026)",
                  d.t("着想の元は、CVPR 2026 の画像圧縮 GLIC です。図のとおり、普通の畳み込みや窓の注意は決まった範囲しか見ません。GLIC はグラフを使い、近くと画像全体から候補を取って、特徴が似ているものを選んでつなぎます。さらに、複雑な場所ほど多くつなぎます。\n"
                      "つまり、どこを見るか、何点見るかを、内容に合わせて変えます。この考え方を LiDAR に持ち込むのが今回の研究です。",
                      "Our idea comes from GLIC, an image codec at CVPR 2026. As in the figure, convolution and window attention "
                      "look at a fixed region. GLIC builds a graph instead: it takes candidates from nearby and across the image, "
                      "connects the ones with similar features, and gives complex regions more connections.\n"
                      "In other words, it adapts where and how many to look at to the content. We bring this idea to LiDAR."),
                  [d.t("学習型画像圧縮に、グラフで特徴を集めるブロック（GFA）を導入", "Graph-based feature aggregation (GFA) for learned image compression"),
                   d.t("**どこを見るか**：近く＋画像全体の候補から、特徴が似ているものを選ぶ", "**Where to look**: candidates nearby and across the image, chosen by feature similarity"),
                   d.t("**何点見るか**：複雑な場所ほど多くつなぐ", "**How many**: more connections for complex regions")],
                  box=(0.62, 1.15, 12.1, 2.0), sizes=d.t((20, 18), (22, 18)))
    fig = os.path.join(A, "glic_fig1a.png")
    if os.path.exists(fig):
        picture(s, fig, 2.65, 3.15, w=8.0)
    caption(s, 0.62, 6.42, 12.1, d.t("出典：GLIC（CVPR 2026）Fig. 1(a)", "Source: GLIC (CVPR 2026), Fig. 1(a)"))


def s_glic_arch(d, A):
    s = d.content(d.t("GLIC：グラフ集約は変換の中にある", "GLIC: Graph Aggregation Inside the Transforms"),
                  d.t("GLIC がグラフ集約をどこに入れているかです。図は GLIC の全体の構成で、画像を潜在表現に変える符号化側の変換と、潜在表現から画像に戻す復号側の変換の両方に、GFA ブロックが入っています。\n"
                      "つまり GLIC は、確率モデルではなく、変換そのものを良くしています。\n"
                      "点群でも、同じように変換の中に入れる形を、実験③で試しました。ただ、今回の主線は、LiDAR で主流の占有の予測、つまり確率モデルの側です。",
                      "Where does GLIC put its graph aggregation? The figure shows GLIC's architecture: GFA blocks sit in both the "
                      "analysis transform, from image to latent, and the synthesis transform, from latent back to image.\n"
                      "So GLIC improves the transforms themselves, not the probability model.\n"
                      "We tried the same placement for point clouds in Experiment 3, but our main line is occupancy prediction, the "
                      "probability model that dominates LiDAR coding."),
                  [d.t("GFA は**符号化側と復号側の変換**の中に入る", "GFA blocks sit **inside the analysis and synthesis transforms**"),
                   (d.t("画像 → 潜在表現、潜在表現 → 画像の両方", "image → latent and latent → image"), 1),
                   d.t("確率モデルではなく、**変換**を良くしている", "It improves **the transforms**, not the probability model"),
                   d.t("→ 点群でも、変換の中に入れて試す（実験③）", "→ We try this placement too (Exp. 3)"),
                   d.t("ただし今回の主線は、**占有の予測**の側", "Our main line, though, is **occupancy prediction**")],
                  box=(5.75, 1.3, 7.0, 4.9), sizes=d.t((20, 18), (21, 18)))
    fig = os.path.join(A, "glic_fig2a.png")
    if os.path.exists(fig):
        fit(s, fig, 0.7, 1.25, 4.8, 5.05)
    caption(s, 0.62, 6.42, 12.1, d.t("出典：GLIC（CVPR 2026）Fig. 2(a)", "Source: GLIC (CVPR 2026), Fig. 2(a)"))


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
                  d.t("提案モジュールの GFA-3D です。上が処理の流れで、点の並びの窓から候補を取り、上位 k 個を選んで、相対位置つきの注意で集めます。\n"
                      "下の表が GLIC との違いです。候補は、ELiC がもともと持っている Morton 順の並びの窓に、方位角の順の窓を足して、隣のリングの点も入るようにしました。選び方は、距離、特徴の類似度、学習したスコアを比べています。位置は 3 次元の相対位置で、センサから見た距離・方位・仰角の差も使います。\n"
                      "グラフは、受け取る側にもある座標と特徴だけから作るので、受け取る側でも同じグラフを作り直せます。追加で送る情報はなく、可逆の符号化にも使えます。",
                      "This is our module, GFA-3D. The top row is the flow: take candidates from windows over the point order, pick "
                      "the top k, and aggregate them with attention that uses relative geometry.\n"
                      "The table shows how it differs from GLIC. Candidates come from windows over ELiC's Morton order plus an "
                      "azimuth order that reaches the adjacent rings. Selection is by distance, feature similarity or a learned score. "
                      "Position is 3-D, including range, azimuth and elevation differences seen from the sensor.\n"
                      "The graph is built only from coordinates and features the decoder also has, so the decoder rebuilds the same "
                      "graph; nothing extra is sent, and it works for lossless coding."),
                  [d.t("グラフは受け取る側にもある情報だけで作る → 追加で送るものはなく、可逆にも使える",
                       "The graph uses only data the decoder also has → nothing extra is sent; usable for lossless coding")],
                  box=(0.62, 5.75, 12.1, 0.8), sizes=d.t((20, 18), (21, 18)))
    labels = [d.t("ボクセルの特徴", "Voxel features"), d.t("候補\n（並びの窓）", "Candidates\n(order windows)"),
              d.t("上位 k 個を選ぶ", "Top-k selection"), d.t("注意\n＋ 相対位置", "Attention\n+ rel. geometry"), d.t("出力の特徴", "Output features")]
    ws, gap, y = [1.9, 2.1, 1.9, 2.2, 1.9], 0.42, 1.72
    x0 = (13.333 - (sum(ws) + gap * 4)) / 2
    xs = [x0 + sum(ws[:i]) + gap * i for i in range(5)]
    box(s, xs[1] - 0.18, y - 0.42, xs[3] + ws[3] - xs[1] + 0.36, 0.75 + 0.6, fill=None, line=RED, lw=1.25, dash=True)
    text(s, xs[1] - 0.15, y - 0.4, 2.0, 0.3, ["GFA-3D"], size=13, bold=True, color=RED)
    flow(s, x0, y, labels, ws, ["plain", "soft", "soft", "soft", "plain"], gap=gap, size=14)
    rows = [["", d.t("GLIC（画像）", "GLIC (images)"), d.t("GFA-3D（LiDAR、提案）", "GFA-3D (LiDAR, ours)")],
            [d.t("候補", "Candidates"), d.t("近くの範囲 ＋ 画像全体の格子点", "nearby region + image-wide grid"),
             d.t("点の並びの窓（Morton 順 ＋ 方位角の順）", "windows over the point order (Morton + azimuth)")],
            [d.t("選び方", "Selection"), d.t("特徴の類似度", "feature similarity"), d.t("距離 / 特徴の類似度 / 学習したスコア", "distance / feature similarity / learned score")],
            [d.t("近傍の数", "How many"), d.t("場所の複雑さで変える", "by local complexity"), d.t("固定（適応的な数も試した）", "fixed (adaptive also tried)")],
            [d.t("位置の情報", "Position"), d.t("2 次元の相対位置", "2-D relative position"), d.t("3 次元の相対位置（距離・方位・仰角も）", "3-D relative position (incl. range, azimuth, elevation)")]]
    booktabs(s, 0.9, 2.95, 11.55, rows, [2.2, 4.1, 5.25], size=16, row_h=0.48, bold_cells=((1, 0), (2, 0), (3, 0), (4, 0)))


def s_candidates(d):
    s = d.content(d.t("GFA-3D：候補の作り方", "GFA-3D: Building Candidates"),
                  d.t("候補の作り方をもう少し詳しく見ます。左の固定の窓では、リングの間の点に届きません。真ん中の、直交座標で近い順に選ぶ kNN では、同じリングの点ばかりになりやすいです。リングの上では点が密なので、近い点はたいてい同じリングにあるからです。\n"
                      "そこで右のように、点の並びの窓から候補を取りました。Morton 順の窓に加えて方位角の順の窓を使うと、リングの番号を使わなくても、隣のリングの点が候補に入ります。\n"
                      "どれも点の並びを使うので、全部の点どうしを比べる必要はありません。",
                      "Let us look at the candidates more closely. The fixed window on the left cannot reach points between rings. "
                      "Cartesian kNN in the middle tends to pick points on the same ring only, because points along a ring are dense, "
                      "so the nearest ones are usually on the same ring.\n"
                      "So, as on the right, we take candidates from windows over the point order. Adding an azimuth-order window to "
                      "the Morton-order windows brings in points on the adjacent rings without any ring index.\n"
                      "All of this uses the point order, so we never compare all pairs of points."),
                  [d.t("固定の窓では、リングの間の点に届かない", "A fixed window cannot reach points between rings"),
                   d.t("直交座標の kNN は、**同じリングの点に偏りやすい**", "Cartesian kNN **tends to stay on the same ring**"),
                   d.t("点の並び（Morton 順 ＋ **方位角の順**）の窓から取ると、**隣のリングの点も**候補に入る",
                       "Windows over the point order (Morton + **azimuth**) also bring in **points on the adjacent rings**")],
                  box=(0.62, 1.2, 12.1, 1.9), sizes=d.t((20, 18), (21, 18)))
    labels = [d.t("固定の 3×3×3 の窓", "Fixed 3×3×3 window"), d.t("直交座標の kNN", "Cartesian kNN"), d.t("走査に沿った候補（提案）", "Scan-aware candidates (ours)")]
    for k, (mode, lab) in enumerate(zip(("window", "knn", "scan"), labels)):
        x = 0.75 + k * 4.05
        ring_panel(s, x, 3.15, 3.75, 2.55, mode)
        text(s, x, 5.78, 3.75, 0.35, [lab], size=16, bold=k == 2, color=RED if k == 2 else INK, align=PP_ALIGN.CENTER)
    caption(s, 0.62, 6.3, 12.1, d.t("模式図。赤：選ばれる近傍", "Schematic; red: chosen neighbours"), align=PP_ALIGN.CENTER)


def s_places(d):
    s = d.content(d.t("GFA-3D を入れる場所", "Where to Insert GFA-3D"),
                  d.t("GFA-3D は 3 か所に入れて試しました。1 つ目は予測側で、ELiC の占有の予測の直前です。ビットを直接減らせて可逆なので、今の主線です。\n"
                      "2 つ目は復号後の補正で、格子点の位置を少し動かすネットワークの中です。ビットはそのままで、位置の誤差を減らします。\n"
                      "3 つ目は変換側で、GLIC 本来の使い方です。点群を潜在表現に変えて送ります。順に結果を見ていきます。",
                      "We tried GFA-3D in three places. First, the prediction side, right before ELiC's occupancy prediction; it "
                      "cuts bits directly and stays lossless, so it is our main line.\n"
                      "Second, the refinement network that moves points after decoding: the bits stay the same and the position "
                      "error goes down.\n"
                      "Third, the transform side, which is how GLIC itself uses it: points are turned into a latent and sent. Let's "
                      "go through the results in order."))
    rows = [(d.t("① 予測側\n（可逆）", "1. Prediction side\n(lossless)"),
             [d.t("八分木の\nレベル", "Octree\nlevel"), d.t("特徴", "Features"), "GFA-3D", d.t("占有の確率", "Occupancy\nprobability"), d.t("算術符号", "Arithmetic\ncoder")],
             [1.55, 1.45, 1.45, 1.75, 1.55], ["plain", "plain", "gfa", "plain", "plain"],
             d.t("ビットを直接減らす。可逆のままなので、今の主線", "Cuts bits directly and stays lossless: our main line")),
            (d.t("② 補正\n（復号後）", "2. Refinement\n(after decoding)"),
             [d.t("ELiC で復号", "ELiC\ndecoding"), d.t("格子点", "Grid points"), d.t("補正ネット\n＋ GFA-3D", "Offset net\n+ GFA-3D"), d.t("補正した点", "Refined\npoints")],
             [1.75, 1.6, 2.1, 1.75], ["plain", "plain", "gfa", "plain"],
             d.t("ビットはそのまま、点の位置の誤差を減らす（非可逆）", "Same bits, smaller position error (lossy)")),
            (d.t("③ 変換側\n（GLIC 本来）", "3. Transform side\n(GLIC's use)"),
             [d.t("点群", "Points"), d.t("符号化側\n＋ GFA-3D", "Encoder\n+ GFA-3D"), d.t("潜在表現", "Latent"), d.t("復号側\n＋ GFA-3D", "Decoder\n+ GFA-3D"), d.t("点群", "Points")],
             [1.2, 1.9, 1.5, 1.9, 1.2], ["plain", "gfa", "plain", "gfa", "plain"],
             d.t("GLIC と同じ使い方。点群を潜在表現に変えて送る（非可逆）", "Same use as GLIC: points are sent through a latent (lossy)"))]
    y = 1.45
    for lab, labels, ws, kinds, note in rows:
        text(s, 0.62, y - 0.02, 2.6, 0.85, lab.split("\n"), size=17, bold=True, color=INK)
        flow(s, 3.4, y, labels, ws, kinds, h=0.8, gap=0.42, size=14)
        text(s, 3.4, y + 0.88, 9.2, 0.35, [note], size=14, color=GREY_D)
        y += 1.68


def s_exp1(d):
    s = d.content(d.t("実験①：予測側", "Experiment 1: Prediction Side"),
                  d.t("まず予測側の実験です。ベースは自前で再実装した ELiC で、論文の性能を再現できています。GFA-3D は細かいレベルで、占有の予測の直前に入れます。\n"
                      "データは SemanticKITTI で、学習と評価には別のシーケンスを使います。比較を公平にするため、どの構成もゼロから同じ設定で学習しました。\n"
                      "評価は ELiC と比べたビットの変化です。可逆なので、同じ格子なら復元される点群は同じで、ビットだけで比べられます。16、14、12 bit の 3 つの精度で比べて平均します。マイナスほどビットが少ない、つまり良いという意味です。ビットは交差エントロピーから求めた推定値です。細かい条件は補足にまとめました。",
                      "First, the prediction side. The base is our re-implementation of ELiC, which reproduces the paper. GFA-3D goes "
                      "right before the occupancy prediction at the fine levels.\n"
                      "We use SemanticKITTI with separate sequences for training and evaluation, and to keep the comparison fair, every "
                      "variant is trained from scratch with the same setting.\n"
                      "The metric is the change in bits against ELiC. The coding is lossless, so on the same grid the decoded points are "
                      "identical and only bits matter. We compare at 16, 14 and 12 bit and average; negative means fewer bits, i.e. "
                      "better. Bits are estimated from the cross-entropy. Details are in the appendix."),
                  [d.t("ベース：ELiC（再実装し、論文の性能を再現）", "Base: ELiC (our re-implementation reproduces the paper)"),
                   d.t("細かいレベルで、占有の予測の直前に GFA-3D を入れる", "GFA-3D right before the occupancy prediction at fine levels"),
                   d.t("データ：SemanticKITTI。どの構成も**ゼロから同じ設定で**学習", "SemanticKITTI; every variant trained **from scratch with the same setting**"),
                   d.t("評価：ELiC と比べた**ビットの変化**（16 / 14 / 12 bit の平均）", "Metric: **change in bits vs. ELiC** (mean over 16 / 14 / 12 bit)"),
                   (d.t("可逆なので、同じ格子なら復元される点群は同じ → ビットだけで比べる", "Lossless: same grid, same decoded points → compare bits only"), 1),
                   (d.t("マイナスほどビットが少ない（良い）。ビットは推定値", "Negative = fewer bits (better); bits are estimated"), 1)],
                  box=(0.62, 1.2, 12.1, 3.4))
    flow(s, 1.55, 4.95, [d.t("八分木の\nレベル", "Octree\nlevel"), d.t("特徴", "Features"), "GFA-3D", d.t("占有の確率", "Occupancy\nprobability"),
                         d.t("算術符号", "Arithmetic\ncoder")], [1.7, 1.5, 1.6, 1.9, 1.7], ["plain", "plain", "gfa", "plain", "plain"],
         h=0.8, gap=0.42, size=15)


def s_res_select(d, F):
    yb = 1.3 + img_h(F["select"], 10.6)
    s = d.content(d.t("結果①：近傍の選び方", "Results 1: How to Choose Neighbours"),
                  d.t("近傍の選び方の比較です。棒が長いほどビットが少ない、つまり良い結果です。\n"
                      "まず、直交座標の kNN に球面座標の相対位置を足すだけで、よくなりました。同じ走査候補で比べると、GLIC どおり特徴の類似度で選ぶより、距離で選ぶ方が良い結果でした。一番良かったのは、学習したスコアで選ぶ形です。\n"
                      "占有の予測に必要なのは、特徴が似ているかより、近くの点がどこにあるかだと考えています。一方で、GLIC の「内容で選ぶ」という考え方も、学習させる形なら効きました。",
                      "Comparing how neighbours are chosen; longer bars mean fewer bits, i.e. better.\n"
                      "Adding spherical relative geometry to Cartesian kNN already helps. With the same scan-aware candidates, "
                      "choosing by distance beats choosing by feature similarity as GLIC does, and a learned score is the best.\n"
                      "Our reading: occupancy prediction needs where the nearby points are more than how similar they look; still, "
                      "GLIC's 'choose by content' works when the choice is learned."),
                  [d.t("同じ候補なら **距離 > 特徴の類似度**。**学習したスコア**が最良", "Same candidates: **distance > feature similarity**; the **learned score** is best"),
                   d.t("→ 占有の予測には、似ているかより「**どこにあるか**」が効く", "→ Occupancy needs **where** the neighbours are, more than how similar they look")],
                  box=(0.62, yb + 0.55, 12.1, 1.35), sizes=d.t((21, 18), (22, 18)))
    pic = picture(s, F["select"], 1.2, 1.3, w=10.6)
    caption(s, 1.2, (pic.top + pic.height) / 914400 + 0.03, 10.6, d.t("ELiC 比のビットの変化。2 回の学習の平均（下の 2 つは 1 回）。走査候補：Morton 順と方位角の順の窓から取った候補",
                                    "Change in bits vs. ELiC. Mean of 2 runs (bottom two: 1 run). Scan-aware: candidates from Morton- and azimuth-order windows"),
            align=PP_ALIGN.CENTER)


def s_checker(d):
    s = d.content(d.t("市松模様の符号化順（ELiCv2）", "Checkerboard Coding Order (ELiCv2)"),
                  d.t("次の結果の前に、組み合わせた工夫を 1 つ説明します。ELiCv2 の市松模様の符号化順です。\n"
                      "1 つのノードの子を市松模様で 2 組に分け、まず 1 組目を送ります。2 組目は、もう送った 1 組目の占有を見て予測します。変えるのは送る順番だけなので、量子化された点の位置は変わりません。\n"
                      "同じ親の中の手がかりが増えるので、子が多い粗いレベルで効くはずです。GFA-3D は窓の外の手がかりを足すので、両方を組み合わせました。",
                      "Before the next result, one more technique we combined with: the checkerboard coding order from ELiCv2.\n"
                      "The children of a node are split into two groups like a checkerboard. Group 1 is sent first, and group 2 is "
                      "predicted from the occupancy of group 1. Only the order changes, so the quantized positions stay the same.\n"
                      "It adds context within the same parent, so it should help at coarse levels with many children. GFA-3D adds "
                      "context from outside the window, so we combined the two."),
                  [d.t("子を 2 組に分け、**1 組目の占有を見て 2 組目を予測**する", "Split the children into two groups; **predict group 2 from group 1**"),
                   (d.t("変えるのは送る順番だけ。量子化された点の位置は変わらない", "Only the order changes; the quantized positions stay the same"), 1),
                   d.t("同じ親の中の手がかり（市松模様）と、窓の外の手がかり（GFA-3D）を組み合わせる",
                       "Combine context within the parent (checkerboard) and beyond the window (GFA-3D)")],
                  box=(0.62, 1.2, 12.1, 2.0), sizes=d.t((20, 18), (21, 18)))
    checker_steps(s, d, 1.85, 3.85)
    caption(s, 0.62, 6.3, 12.1, d.t("2 次元の模式図", "2-D schematic"), align=PP_ALIGN.CENTER)


def s_res_combo(d, F):
    yb = 1.25 + img_h(F["combo"], 10.6)
    s = d.content(d.t("結果①：組み合わせ", "Results 1: Combination"),
                  d.t("組み合わせの結果です。灰色は GFA なし、青と赤は GFA-3D ありです。\n"
                      "GFA-3D を 2 層にすると伸び、市松模様と組み合わせると −8.44% になりました。さらに、GLIC とは別の改良として、畳み込みを 3×3×3 から 5×5×5 に広げたものも足すと、−9.72% になりました。今の最良で、学習 1 回の結果です。\n"
                      "大事なのは、GFA なしでも市松模様と 5×5×5 で −5.12% まで下がる強い土台があり、そこに GFA-3D を足してもさらに −4.86% 減ったことです。GFA の効きは、ほかの改良に吸収されずに残っています。",
                      "Combination results; grey bars are without GFA, blue and red with GFA-3D.\n"
                      "Two GFA-3D layers help further, and with the checkerboard order we reach −8.44%. Adding one more change "
                      "independent of GLIC, widening the convolutions from 3×3×3 to 5×5×5, gives −9.72%, our best so far from one "
                      "training run.\n"
                      "The key point: without GFA, checkerboard plus 5×5×5 already gives a strong base at −5.12%, and adding GFA-3D on "
                      "top still cuts bits by a further 4.86%. The GFA gain is not absorbed by the other improvements."),
                  [d.t("GFA-3D × 2 ＋ 市松模様 ＋ 5×5×5 で **−9.72%**（今の最良、学習 1 回）", "GFA-3D × 2 + checkerboard + 5×5×5: **−9.72%** (best so far, 1 run)"),
                   d.t("GFA なしの強い土台（−5.12%）に足しても **−4.86%** → 効きは吸収されない",
                       "On the strong no-GFA base (−5.12%), GFA-3D still gives **−4.86%** → not absorbed")],
                  box=(0.62, yb + 0.55, 12.1, 1.3), sizes=d.t((21, 18), (22, 18)))
    pic = picture(s, F["combo"], 1.2, 1.25, w=10.6)
    caption(s, 1.2, (pic.top + pic.height) / 914400 + 0.03, 10.6, d.t("ELiC 比のビットの変化。5×5×5：畳み込みの窓を広げる（GLIC とは別の改良）", "Change in bits vs. ELiC. 5×5×5: wider convolution kernels (independent of GLIC)"),
            align=PP_ALIGN.CENTER)


def s_res_levels(d, F):
    s = d.content(d.t("結果①：レベルごとの効き方", "Results 1: Gains per Level"),
                  d.t("なぜ足し合わさるのかを、レベルごとのビットの削減で見ます。横軸は箱の大きさで、右ほど細かいレベルです。\n"
                      "GFA-3D（赤）は細かいレベルほど大きく効き、一番細かいレベルで約 19% 減らします。窓が空のレベルで、窓の外の手がかりが効いています。\n"
                      "市松模様（青）は逆に粗いレベルで効き、細かいレベルではほとんど効きません。粗いレベルでは子が多く、同じ親の中で先に送った子が手がかりになるからです。効く場所が違うので、両方を合わせると（灰）、どちらのレベルでも減っています。",
                      "Why do they add up? Look at the bit reduction per level; the x axis is box size, finer to the right.\n"
                      "GFA-3D (red) helps more at finer levels, about 19% at the finest, where windows are empty and context from "
                      "outside the window matters.\n"
                      "The checkerboard order (blue) helps at coarse levels and hardly at fine ones: coarse nodes have many children, "
                      "and the ones sent first give context for the rest. They act at different levels, so the combination (grey) "
                      "gains at both ends."),
                  [d.t("**GFA-3D**：細かいレベルほど効く", "**GFA-3D**: more gain at finer levels"),
                   (d.t("窓が空のレベルで、外の手がかりが効く", "Context from outside helps where windows are empty"), 1),
                   d.t("**市松模様**：粗いレベルで効く", "**Checkerboard**: gains at coarse levels"),
                   (d.t("子が多く、同じ親の中に手がかりがある", "Many children; cues within the same parent"), 1),
                   d.t("→ 効く場所が違うので、**補い合う**", "→ Different levels, so they **complement each other**")],
                  box=(7.15, 1.4, 5.6, 4.9), sizes=d.t((21, 18), (22, 19)))
    pic = picture(s, F["levels"], 0.6, 1.3, w=6.35)
    caption(s, 0.6, (pic.top + pic.height) / 914400 + 0.03, 6.35, d.t("16 bit、ELiC 比", "16-bit, vs. ELiC"), align=PP_ALIGN.CENTER)


def s_res_general(d, F):
    s = d.content(d.t("結果①：他の条件でも", "Results 1: Other Settings"),
                  d.t("条件を変えても効くかを確かめました。左のグラフは、それぞれのベースと比べたビットの変化です。長く学習しても効果は残り、むしろ大きくなりました。別のベースの RENO や、大きい ELiC-Large でも効くので、ELiC 専用の工夫ではありません。\n"
                      "また、レーザーの本数が少ない nuScenes の方が効きが大きいので、疎なデータほど効くのではないかと考えています。これは仮説です。",
                      "We also checked other settings; the chart shows the change in bits against each base. The gain stays with "
                      "longer training and even grows, and it also works on RENO and the larger ELiC-Large, so it is not specific "
                      "to ELiC.\n"
                      "The gain is larger on nuScenes, which has fewer lasers, so sparser data may benefit more. That is a hypothesis."),
                  [d.t("長く学習すると、効果はむしろ増える", "Longer training: the gain grows"),
                   d.t("別のベース（RENO など）でも効く", "Works on other bases too"),
                   (d.t("→ ELiC 専用の工夫ではない", "→ not specific to ELiC"), 1),
                   d.t("32 本の nuScenes で効きが大きい", "Larger gain on 32-laser nuScenes"),
                   (d.t("→ 疎なデータほど効くのでは（仮説）", "→ sparser data may benefit more (hypothesis)"), 1)],
                  box=(7.15, 1.4, 5.6, 4.9), sizes=d.t((21, 18), (22, 19)))
    pic = picture(s, F["settings"], 0.6, 1.4, w=6.3)
    caption(s, 0.65, (pic.top + pic.height) / 914400 + 0.08, 6.2,
            d.t("GFA-3D（走査候補 ＋ 距離で選ぶ）、それぞれのベース比", "GFA-3D (scan-aware + distance), vs. each base"), align=PP_ALIGN.CENTER)


def s_res_glic(d):
    s = d.content(d.t("結果①：GLIC の部品をそのまま使うと", "Results 1: GLIC Components As-Is"),
                  d.t("一方で、GLIC の部品をそのまま持ってきたものは効きませんでした。複雑さに応じて近傍の数を変えても固定の数と差がなく、遠くの候補を足すとむしろ悪くなりました。遠くの似た点は、位置の手がかりにならないためだと考えています。GLIC に忠実な構造は大きく下回りましたが、違いが重なっているので、原因はまだ分けていません。\n"
                      "効いたのは、リングに合わせて作り直した部分です。ただし方向は閉じず、表の右の列のように、形を変えて試していきます。",
                      "On the other hand, GLIC's components moved over as-is did not help. An adaptive number of neighbours was no "
                      "better than a fixed one, and far candidates made things worse, probably because far similar points give no cue "
                      "about position. The GLIC-faithful structure was much worse, but several differences overlap there, so the cause "
                      "is not isolated yet.\n"
                      "What worked were the parts redesigned for the rings. These directions stay open; the right column lists the "
                      "next attempts."),
                  [d.t("GLIC の部品をそのまま使っても、この条件では**効かなかった**", "GLIC's components as-is did **not** help in this setting"),
                   d.t("効いたのは、走査に沿った候補 ＋ 幾何や学習による選び方", "What worked: scan-aware candidates + geometric / learned selection"),
                   d.t("方向は閉じず、形を変えて試す", "These directions stay open and will be retried in other forms")],
                  box=(0.62, 4.45, 12.1, 2.1), sizes=d.t((20, 18), (22, 18)))
    rows = [[d.t("試したこと", "Tried"), d.t("ELiC 比", "vs. ELiC"), d.t("考えられる理由", "Possible reason"), d.t("次に試すこと", "Next")],
            [d.t("近傍の数を適応的に変える（3 通り）", "Adaptive number of neighbours (3 variants)"), d.t("固定と差なし", "no gain"),
             d.t("12 点の範囲では差が出にくい", "with 12 neighbours, allocation barely matters"), d.t("予測の不確かさで配る", "allocate by uncertainty")],
            [d.t("遠くの候補を足す（3 通り）", "Far candidates (3 variants)"), d.t("−2.85〜−3.37%", "−2.85 to −3.37%"),
             d.t("遠くの似た点は、位置の手がかりにならない", "far similar points give no positional cue"), d.t("選び方・位置を変える", "change selection / geometry")],
            [d.t("GLIC に忠実な構造", "GLIC-faithful structure"), "−0.83%", d.t("違いが重なり、原因は未分離", "several differences overlap"),
             d.t("違いを切り分ける", "isolate the differences")],
            [d.t("提案：走査候補 ＋ 距離で選ぶ", "Ours: scan-aware + distance"), "−4.05%", d.t("（比較用）", "(reference)"), "—"]]
    booktabs(s, 0.75, 1.35, 11.85, rows, [3.75, 1.8, 3.9, 2.4], size=d.t(15, 14), row_h=0.56, align=["l", "c", "l", "l"], shade_rows=(4,))


def s_cost(d, F):
    s = d.content(d.t("計算量", "Complexity"),
                  d.t("計算量です。候補を窓で絞ってから選ぶので、計算量は点の数に比例します。全部の点どうしを比べる必要はありません。\n"
                      "今の実装ではネットワーク部分が ELiC の 3〜5 倍かかります。下のグラフは 1 フレームの時間の内訳で、増えた分の多くは集約、つまり近傍の特徴をメモリから集める処理なので、専用のカーネルで縮められると見ています。TopNet のような広い文脈の手法よりは大幅に速いです。最良の組み合わせの時間は、まだ測っていません。",
                      "Complexity. Because candidates are limited by windows, the cost is linear in the number of points; we never "
                      "compare all pairs.\n"
                      "The current network takes about 3–5× ELiC. The chart breaks down one frame: most of the extra time is "
                      "aggregation, i.e. gathering neighbour features from memory, which fused kernels should cut. It is still far "
                      "faster than wide-context methods like TopNet. The best combination has not been timed yet."),
                  [d.t("計算量は点の数に**比例**（候補を窓で絞るので、全点どうしは比べない）", "Cost is **linear** in the number of points (windows limit the candidates)"),
                   d.t("今の実装のネットワーク部分は ELiC の約 3〜5 倍（未最適化）", "Current network: about 3–5× ELiC (not optimised yet)"),
                   d.t("増えた時間の多くは近傍の特徴を集める処理 → 専用カーネルで縮める", "Most extra time is gathering neighbour features → fused kernels"),
                   d.t("TopNet のような広い文脈の手法よりは大幅に速い", "Much faster than wide-context methods such as TopNet")],
                  box=(0.62, 1.2, 12.1, 2.8), sizes=d.t((20, 18), (22, 18)))
    picture(s, F["time"], 1.95, 3.6, w=9.4)


def s_refine(d):
    s = d.content(d.t("実験②：復号後の補正", "Experiment 2: Post-Decoding Refinement"),
                  d.t("2 つ目の場所は、復号後の補正です。可逆のコーデックで復号した点は、格子点の上にあります。本来の位置とは、量子化の分だけずれています。\n"
                      "そこで、下の図のように、復号した点群の近傍から、このずれをネットワークで予測して点を動かします。ずれは受け取る側で予測するので、ビットは増えません。\n"
                      "ベースは SparsePCGC の補正ネットワークです。畳み込みだけだと、細かい格子では窓が空になり、ほとんど効きません。ここに GFA-3D を入れて、窓の外の近傍を使えるようにしました。",
                      "The second place is post-decoding refinement. Points decoded by a lossless codec sit on grid points, off "
                      "their true positions by the quantization error.\n"
                      "As in the figure, a network predicts this offset from the neighbourhood of the decoded points and moves them. "
                      "The decoder predicts the offset itself, so no extra bits are needed.\n"
                      "The base is SparsePCGC's refinement network. With convolution alone, windows are empty on fine grids and it "
                      "barely helps, so we added GFA-3D to use neighbours beyond the window."),
                  [d.t("復号した点は格子点の上にあり、本来の位置からずれている", "Decoded points sit on grid points, off their true positions"),
                   d.t("ずれを**近傍から予測**して点を動かす（**ビットは増えない**）", "**Predict the offset from neighbours** and move the points (**no extra bits**)"),
                   d.t("ベース：SparsePCGC の補正ネット。畳み込みだけだと細かい格子でほぼ効かない",
                       "Base: SparsePCGC's refinement net; convolution alone does little on fine grids"),
                   (d.t("→ GFA-3D を入れて、窓の外の近傍を使う", "→ add GFA-3D to use neighbours beyond the window"), 1)],
                  box=(0.62, 1.2, 12.1, 2.55), sizes=d.t((20, 18), (21, 18)))
    flow(s, 0.95, 4.05, [d.t("ELiC で復号", "ELiC decoding"), d.t("格子点", "Grid points"), d.t("補正ネット ＋ GFA-3D", "Offset net + GFA-3D"),
                         d.t("補正した点", "Refined points")], [2.0, 1.7, 2.9, 2.0], ["plain", "plain", "gfa", "plain"], h=0.72, gap=0.5, size=15)
    offset_example(s, d, 1.0, 5.05)
    text(s, 6.4, 5.2, 6.2, 0.9, [d.t("ビットは ELiC と同じ。点の位置が変わるので非可逆", "Same bits as ELiC; positions change, so it is lossy")],
         size=15, color=GREY_D)


def s_res_refine(d, F):
    s = d.content(d.t("結果②：補正", "Results 2: Refinement"),
                  d.t("補正の結果です。左は格子の間隔ごとの D1 PSNR の改善で、補正なしの格子点が基準です。GFA なしの補正は細かい格子ではほとんど効きませんが、GFA-3D を入れると細かい格子でも大きく改善しました。\n"
                      "右の表は D1 と D2 の BD-rate で、こちらも補正なしが基準です。GFA-3D を 2 か所に入れると D1 で −15.13% でした。同じ品質に必要なビットに換算すると、約 15% 少なくて済むという意味です。送るビットそのものは、ELiC と同じです。\n"
                      "注意点として、これは非可逆で、補正ネット自体はまだ重く、実時間ではありません。",
                      "Refinement results. On the left, the D1 PSNR gain per grid spacing, relative to the unrefined grid points. "
                      "Without GFA the refinement barely helps on fine grids; with GFA-3D the gain is large there too.\n"
                      "The table gives D1 and D2 BD-rate, also relative to no refinement. With GFA-3D at two places, D1 BD-rate is "
                      "−15.13%: at equal quality, about 15% fewer bits would be needed. The bits actually sent are the same as ELiC's.\n"
                      "Caveats: this is lossy, and the refinement network itself is still heavy, not real-time."),
                  [d.t("細かい格子でも、GFA-3D で大きく改善", "Large gains with GFA-3D, also on fine grids"),
                   d.t("D1 BD-rate **−15.13%**：同じ品質なら約 15% 少ないビットで済む", "D1 BD-rate **−15.13%**: about 15% fewer bits at equal quality"),
                   (d.t("送るビットは ELiC と同じ。補正なしが基準", "Bits sent are unchanged; baseline is no refinement"), 1),
                   d.t("非可逆。補正ネットはまだ重い", "Lossy; the network is still heavy")],
                  box=(6.95, 3.75, 5.8, 2.8), sizes=d.t((19, 17), (20, 17)))
    picture(s, F["refine"], 0.65, 1.35, w=6.0)
    caption(s, 0.65, 5.15, 6.0, d.t("KITTI テスト 110 フレーム。補正なしの格子点が基準", "110 KITTI test frames; relative to the unrefined grid points"), align=PP_ALIGN.CENTER)
    rows = [[d.t("補正", "Refinement"), "D1 BD-rate", "D2 BD-rate"],
            [d.t("SparsePCGC（公式）", "SparsePCGC (official)"), "−5.55%", "−7.90%"],
            [d.t("自前、GFA なし", "Ours, no GFA"), "−7.03%", "−9.73%"],
            ["+ GFA-3D × 1", "−12.64%", "−18.96%"],
            ["+ GFA-3D × 2", "−15.13%", "−21.53%"]]
    booktabs(s, 7.1, 1.4, 5.55, rows, [2.55, 1.5, 1.5], size=15, row_h=0.42, align=["l", "r", "r"], shade_rows=(4,), bold_rows=(4,))


def s_transform(d):
    s = d.content(d.t("実験③：変換側（GLIC 本来の使い方）", "Experiment 3: Transform Side (GLIC's Use)"),
                  d.t("3 つ目は変換側で、GLIC 本来の使い方です。PCGCv2 を再実装して、符号化側と復号側の変換に GFA-3D を入れました。図のように、点群を粗い骨格と潜在表現に変えて送り、受け取る側で点群に戻します。粗い骨格は ELiC で可逆に送ります。\n"
                      "損失は、ビットと、復元の誤りに重み α をかけたものの和です。最初に PCGCv2 の既定の α で学習すると、疎な LiDAR では復元の誤りが小さく見えて、何も送らないのが得になり、潜在表現が潰れました。そこで α を大きくしています。",
                      "The third place is the transform side, GLIC's own usage. We re-implemented PCGCv2 and put GFA-3D into its "
                      "analysis and synthesis transforms. As in the figure, the point cloud becomes a coarse skeleton plus a latent, "
                      "which are sent and decoded back; the skeleton is sent losslessly by ELiC.\n"
                      "The loss is bits plus α times the reconstruction error. With PCGCv2's default α, the error looked small on "
                      "sparse LiDAR, so sending nothing paid off and the latent collapsed; we therefore use a larger α."),
                  [d.t("PCGCv2（再実装）の**符号化側と復号側の変換**に GFA-3D を入れる", "GFA-3D inside the **analysis and synthesis transforms** of PCGCv2 (re-implemented)"),
                   d.t("損失 = ビット ＋ α × 復元の誤り", "Loss = bits + α × reconstruction error"),
                   (d.t("既定の α では、何も送らないのが得になり潜在表現が潰れた → α を大きくした",
                        "With the default α, sending nothing paid off and the latent collapsed → larger α"), 1)],
                  box=(0.62, 1.2, 12.1, 1.95), sizes=d.t((20, 17), (21, 18)))
    transform_flow(s, d, 0.95, 3.35)


def s_res_tr_scratch(d, F):
    s = d.content(d.t("結果③：ゼロから学習すると", "Results 3: Training from Scratch"),
                  d.t("まず、ゼロから学習した結果です。GLIC と同じく両側に GFA を入れると、GFA なしより 7.64% 悪くなりました。片側ずつに分けると、復号側だけはほぼ同じ、符号化側だけはむしろ良くなりました。両側を同時に入れたときだけ大きく負けます。\n"
                      "右のグラフが原因の手がかりです。両側に入れると、学習の初めに正しく復元できる点の割合が低い状態が続き、潜在表現もあまり使われていませんでした。復号側の GFA が近傍の文脈だけで当てにいき、潜在表現を使い始めるのが遅れたように見えます。VAE の posterior collapse に似た現象だと考えています。",
                      "First, training from scratch. GFA on both sides, as in GLIC, is 7.64% worse than no GFA. Split by side, "
                      "decoder-only is about equal and encoder-only is even better; only both sides together lose badly.\n"
                      "The plot gives a hint: with GFA on both sides, the share of correctly recovered points stays low early in "
                      "training, and the latent is barely used. The decoder-side GFA seems to guess from neighbour context and starts "
                      "using the latent late, much like posterior collapse in VAEs."),
                  [d.t("両側に GFA を入れたときだけ、大きく悪化する", "Only GFA on both sides is much worse"),
                   d.t("学習の初めに潜在表現を使い始めるのが遅れる（posterior collapse に似る）",
                       "Early in training the latent is used late (like posterior collapse)")],
                  box=(0.62, 5.2, 12.1, 1.35), sizes=d.t((20, 18), (21, 18)))
    rows = [[d.t("GFA-3D を入れた場所", "Where GFA-3D goes"), d.t("損失の変化", "Δ loss")],
            [d.t("符号化側だけ", "encoder only"), "−1.13%"],
            [d.t("復号側だけ", "decoder only"), "+0.66%"],
            [d.t("両側（GLIC と同じ）", "both sides (as GLIC)"), "+7.64%"]]
    booktabs(s, 0.75, 1.5, 6.1, rows, [4.1, 2.0], size=17, row_h=0.52, align=["l", "r"], shade_rows=(3,), bold_rows=(3,))
    caption(s, 0.75, 3.65, 6.1, d.t("GFA なし（同じ学習量）と比べた検証の損失。小さいほど良い", "Validation loss vs. no GFA (same training); lower is better"))
    picture(s, F["recovery"], 7.3, 1.3, w=5.3)


def s_res_tr_warm(d):
    s = d.content(d.t("結果③：学習済みのモデルに足すと", "Results 3: Added to a Trained Model"),
                  d.t("そこで、学習の初めの問題を避けるために、学習済みの GFA なしのモデルに GFA-3D を足して、学習を続けました。比べる相手は、同じ学習済みモデルを GFA なしのまま同じだけ学習したものです。\n"
                      "結果は表のとおりで、距離で選ぶ形も、学習で選ぶ形も、2 回の学習のどちらでも改善しました。学習で選ぶ形が一番良く、−2.92% と −2.63% でした。比べる相手どうしの差は 0.07% なので、差ははっきりしています。\n"
                      "潜在表現を使う形が先にできていれば、GFA は文脈の補助として効く、と解釈しています。",
                      "So, to avoid the early-training problem, we added GFA-3D to a trained no-GFA model and continued training. The "
                      "reference is the same trained model continued for the same steps without GFA.\n"
                      "As the table shows, both distance selection and learned selection improve in both runs; the learned score is "
                      "best at −2.92% and −2.63%. The references differ by only 0.07%, so the gap is clear.\n"
                      "Our reading: once the model already relies on the latent, GFA helps as extra context."),
                  [d.t("学習済みのモデルに足すと、2 種類 × 2 回のすべてで改善", "Added to a trained model: improves in all 2 variants × 2 runs"),
                   d.t("→ 潜在表現を使う形が先にできていれば、GFA は文脈の補助として効く（考察）",
                       "→ Once the latent is in use, GFA helps as extra context (interpretation)")],
                  box=(0.62, 5.3, 12.1, 1.25), sizes=d.t((20, 18), (21, 18)))
    warm_protocol(s, d, 1.6, 1.3)
    rows = [[d.t("足した GFA-3D", "GFA-3D added"), d.t("1 回目", "run 1"), d.t("2 回目", "run 2")],
            [d.t("距離で選ぶ", "distance selection"), "−2.13%", "−2.00%"],
            [d.t("学習したスコアで選ぶ", "learned score"), "−2.92%", "−2.63%"]]
    booktabs(s, 2.9, 3.4, 7.5, rows, [3.9, 1.8, 1.8], size=17, row_h=0.44, align=["l", "r", "r"], shade_rows=(2,), bold_rows=(2,))
    caption(s, 2.9, 4.78, 7.5, d.t("比べる相手と比べた検証の損失の変化（α = 32）", "Change of validation loss vs. the reference (α = 32)"))


def s_discuss(d, F):
    s = d.content(d.t("考察：変換型の土台", "Discussion: Transform Base"),
                  d.t("ただ、変換型の土台にはまだ大きな課題があります。左のグラフのとおり、ELiC より 1 点あたりのビットが多く、しかも非可逆です。GFA の改善は、この差に比べると小さいです。\n"
                      "原因は、潜在表現の確率モデルが、受け取る側がすでに持っている粗い骨格を使っていないことだと考えています。次のスライドで、その対策を説明します。",
                      "But the transform base itself is still weak: as the chart shows, it needs more bits per point than ELiC and "
                      "is lossy, and GFA's gain is small compared with this gap.\n"
                      "We think the latent's probability model ignores the coarse skeleton the decoder already has. The next slide "
                      "shows the fix we implemented."),
                  [d.t("変換型はまだ ELiC より**ビットが多く**、しかも非可逆", "The transform codec still needs **more bits** than ELiC, and is lossy"),
                   d.t("GFA の改善は、この差に比べて小さい", "GFA's gain is small compared with this gap"),
                   d.t("原因：潜在表現の確率モデルが、骨格を使っていない（仮説）",
                       "Cause: the latent prior ignores the coarse skeleton the decoder has (hypothesis)"),
                   (d.t("骨格は受け取る側にもう届いている", "the decoder already has the skeleton"), 1),
                   d.t("→ 対策：骨格で条件づけた確率モデル", "→ fix: a skeleton-conditioned prior")],
                  box=(7.1, 1.3, 5.6, 5.0), sizes=d.t((20, 18), (21, 18)))
    pic = picture(s, F["bits"], 0.6, 1.45, w=6.3)
    caption(s, 0.6, (pic.top + pic.height) / 914400 + 0.05, 6.3, d.t("検証、16 bit。GFA は学習済みに足したもの", "Validation, 16-bit; GFA added to a trained model"), align=PP_ALIGN.CENTER)


def s_prior(d):
    s = d.content(d.t("骨格で条件づけた確率モデル", "Skeleton-Conditioned Prior"),
                  d.t("その対策として、粗い骨格で条件づけた確率モデルを実装しました。骨格はもう受け取る側にあるので、そこから潜在表現の平均と幅を予測すれば、追加のビットなしで潜在表現を安く送れるはずです。画像圧縮のハイパー事前分布と同じ考え方です。さらに、潜在表現を市松模様の 2 段に分ける形も入れました。\n"
                      "短い試しの学習で、条件づけた確率モデルは学習の初めに潜在表現を潰しやすいと分かったので、ビットの重みを 0 から少しずつ上げるようにしました。VAE の KL annealing と同じ工夫です。どこまで差が縮むかは、これから確かめます。",
                      "As a fix, we implemented a probability model conditioned on the coarse skeleton. The decoder already has the "
                      "skeleton, so predicting the latent's mean and scale from it should make the latent cheaper without extra "
                      "bits, the same idea as a hyperprior in image compression. We also added a two-pass checkerboard split of the "
                      "latent.\n"
                      "Short trial runs showed that the conditioned prior tends to collapse the latent early in training, so we ramp "
                      "the bit weight up from zero, like KL annealing in VAEs. How much of the gap it closes is still to be measured."),
                  [d.t("骨格はもう受け取る側にある → 潜在表現の**平均と幅を骨格から予測**する", "The decoder already has the skeleton → **predict the latent's mean and scale from it**"),
                   (d.t("追加のビットなしで、潜在表現を安く送れるはず（ハイパー事前分布と同じ考え方）", "Cheaper latent with no extra bits (like a hyperprior)"), 1),
                   d.t("学習の初めの潰れは、ビットの重みを 0 から上げて防ぐ", "Early collapse avoided by ramping the bit weight up from zero"),
                   d.t("実装済み。**効果はこれから確かめる**", "Implemented; **the effect is still to be measured**")],
                  box=(0.62, 1.2, 12.1, 2.9), sizes=d.t((20, 18), (21, 18)))
    centred_flow(s, 4.55, [d.t("受け取った\n粗い骨格", "Decoded coarse\nskeleton"), d.t("疎な畳み込み", "Sparse convolution"),
                           d.t("潜在表現の\n平均と幅", "Latent mean\nand scale"), d.t("潜在表現を\n符号化", "Code the\nlatent")],
                 [2.2, 2.2, 2.2, 2.0], ["plain", "soft", "soft", "plain"], h=0.85, gap=0.5, size=15)


def s_summary(d):
    s = d.content(d.t("まとめ", "Summary"),
                  d.t("まとめです。GLIC の適応的なグラフ集約を、走査に沿って探す形に作り直して LiDAR に持ち込みました。GLIC の部品をそのまま使うだけでは効かず、作り直した部分が効きました。また、市松模様や 5×5×5 の畳み込みのような別の改良と組み合わせても、GFA-3D の効きは残りました。\n"
                      "結果と残る課題は表のとおりです。予測側では ELiC よりビットが 9.72% 減り、補正では D1 で約 15% 改善しました。変換側は学習済みのモデルに足すと効きますが、土台の改良が先です。\n"
                      "一言でいうと、グラフを付けるだけではなく、LiDAR の走査と幾何に合わせることが大事でした。",
                      "To summarise: we brought GLIC's adaptive graph aggregation to LiDAR, redesigned to search along the rings; "
                      "GLIC's parts as-is did not help, the redesigned parts did. Combined with other improvements such as the "
                      "checkerboard order and 5×5×5 convolution, the GFA-3D gain remained.\n"
                      "The table lists the results and open issues: bits −9.72% vs. ELiC on the prediction side, about 15% D1 gain in "
                      "refinement, and on the transform side a gain when added to a trained model, though the base needs work first.\n"
                      "In one line: attaching a graph is not enough; it has to match the LiDAR scan and geometry."),
                  [d.t("GLIC の適応的なグラフ集約を、走査に合わせて作り直して LiDAR に導入", "Brought GLIC's adaptive graph aggregation to LiDAR, redesigned for the scan"),
                   d.t("GLIC の部品をそのまま使うだけでは効かず、作り直した部分が効いた", "GLIC's parts as-is did not help; the redesigned parts did"),
                   d.t("ほかの改良（市松模様、5×5×5）と組み合わせても、効きは残る", "The gain remains when combined with other changes (checkerboard, 5×5×5)")],
                  box=(0.62, 1.2, 12.1, 1.9), sizes=d.t((20, 18), (21, 18)))
    rows = [[d.t("入れた場所", "Place"), d.t("結果", "Result"), d.t("残る課題", "Open issue")],
            [d.t("① 予測側（可逆）", "1. Prediction (lossless)"), d.t("ビット −9.72%（ELiC 比、今の最良）", "bits −9.72% vs. ELiC (best so far)"),
             d.t("再現性の確認、実際のビット列と速度", "re-train to confirm; real bitstreams, speed")],
            [d.t("② 補正（復号後）", "2. Refinement"), d.t("D1 BD-rate −15.13%（ビットは同じ）", "D1 BD-rate −15.13% (same bits)"),
             d.t("非可逆。補正ネットが重い", "lossy; the network is heavy")],
            [d.t("③ 変換側（GLIC 本来）", "3. Transform (GLIC's use)"), d.t("損失 −2.0〜−2.9%（学習済みに追加）", "loss −2.0 to −2.9% (added to trained)"),
             d.t("土台のビットを減らす（骨格の確率モデル）", "cut the base's bits (skeleton prior)")]]
    booktabs(s, 0.75, 3.25, 11.85, rows, [2.95, 4.2, 4.7], size=16, row_h=0.56)
    text(s, 0.75, 5.75, 11.85, 0.5, [d.t("グラフを付けるだけでなく、LiDAR の走査と幾何に合わせることが大事", "Attaching a graph is not enough: it has to match the LiDAR scan and geometry")],
         size=20, bold=True, color=MAROON)


def s_todo(d):
    d.content(d.t("今後の予定", "TODOs"),
              d.t("今後の予定です。まず結果を固めます。最良の形を学習し直して再現するか確かめ、推定のビットが実際のビット列でも出るか、符号化・復号の時間とあわせて測ります。\n"
                  "次に、変換側と補正を良くします。骨格の確率モデルの効果を確かめて GFA-3D を足し、補正ネットは軽くします。\n"
                  "GLIC の考え方も、まだ伸ばせると考えています。学習で選ぶ形を GLIC 並みの近傍数で試すことや、予測の不確かさに合わせて近傍の数を配ることです。最後に、テストセットで SOTA の手法と比べます。以上です。",
                  "Next steps. First, firm up the results: re-train the best model to see whether it reproduces, and check that the "
                  "estimated bits hold for real bitstreams, together with encoding and decoding time.\n"
                  "Second, improve the transform side and refinement: evaluate the skeleton prior and add GFA-3D to it, and make the "
                  "refinement network lighter.\n"
                  "GLIC's ideas can still go further: learned selection with as many neighbours as GLIC, and allocating neighbours by "
                  "prediction uncertainty. Finally, compare with state-of-the-art methods on the test set. That is all, thank you."),
              [d.t("結果を固める", "Firm up the results"),
               (d.t("最良の形を学習し直して確認する", "Re-train the best model to confirm it"), 1),
               (d.t("実際のビット列と、符号化・復号の時間を測る", "Measure real bitstreams and encoding / decoding time"), 1),
               d.t("変換側と補正を良くする", "Improve the transform side and refinement"),
               (d.t("骨格の確率モデルを評価し、GFA-3D を足す", "Evaluate the skeleton prior, then add GFA-3D"), 1),
               (d.t("補正ネットを軽くする", "Make the refinement network lighter"), 1),
               d.t("GLIC の考え方をさらに生かす", "Push GLIC's ideas further"),
               (d.t("学習で選ぶ形を、GLIC 並みの近傍数で試す", "Learned selection with as many neighbours as GLIC"), 1),
               (d.t("予測の不確かさに合わせて近傍の数を配る", "Allocate neighbours by prediction uncertainty"), 1),
               d.t("最終評価：テストセットで SOTA の手法と比べる", "Final evaluation: compare with SOTA on the test set")],
              sizes=d.t((21, 18), (22, 19)))


# ------------------------------------------------------------------------------------------- appendix
def s_app_setup(d):
    s = d.content(d.t("補足：実験①の条件", "Appendix: Setup of Experiment 1"),
                  d.t("質問用の補足です。予測側の実験の条件をまとめています。",
                      "Backup for questions: the setup of the prediction-side experiment."))
    rows = [[d.t("項目", "Item"), d.t("内容", "Setting")],
            [d.t("データ", "Data"), d.t("SemanticKITTI。学習 00–07, 09, 10 / 評価 08 を 10 フレームおきに 200 枚",
                                       "SemanticKITTI; train 00–07, 09, 10 / evaluate on every 10th frame of 08 (200 frames)")],
            [d.t("学習", "Training"), d.t("どの構成もゼロから 40k ステップ。初期値とデータの順番をそろえる", "every variant from scratch for 40k steps, same init and data order")],
            [d.t("精度", "Precision"), d.t("16 / 14 / 12 bit（格子 4 / 16 / 64 mm）", "16 / 14 / 12 bit (grids of 4 / 16 / 64 mm)")],
            [d.t("ビット", "Bits"), d.t("交差エントロピーから求めた推定値（bpp）", "estimated from the cross-entropy (bpp)")],
            [d.t("指標", "Metric"), d.t("ELiC との bpp の比を 3 つの精度で幾何平均（次のスライド）", "geometric mean of bpp ratios to ELiC over the 3 precisions (next slide)")],
            [d.t("ばらつき", "Spread"), d.t("学習をやり直したときの差は 0.5 ポイント以内", "re-training changes results by less than 0.5 points")]]
    booktabs(s, 0.75, 1.4, 11.85, rows, [2.2, 9.65], size=16, row_h=0.6, bold_cells=tuple((i, 0) for i in range(1, 7)))


def s_app_metric(d):
    s = d.content(d.t("補足：ビットの変化の求め方", "Appendix: How the Bit Change Is Computed"),
                  d.t("予測側の数値の求め方です。各精度で、ELiC に対する bpp の比をとり、3 つの精度で幾何平均して 1 を引きます。可逆なので同じ精度なら復元される点群は同じで、ビットだけを比べれば十分です。RD 曲線から求める通常の BD-rate とは計算が違うので、言葉を分けています。補正の結果は通常の D1、D2 の BD-rate です。",
                      "How the prediction-side numbers are computed: at each precision take the bpp ratio to ELiC, take the geometric "
                      "mean over the three precisions, and subtract one. The coding is lossless, so at the same precision the decoded "
                      "points are identical and comparing bits is enough. This differs from the usual BD-rate computed from RD curves, "
                      "so we use a different name; the refinement results are the usual D1 and D2 BD-rates."),
                  [d.t("同じ精度なら復元される点群は同じ（可逆）→ ビットだけを比べればよい", "Same precision → identical decoded points (lossless) → compare bits only"),
                   d.t("RD 曲線から求める通常の BD-rate とは計算が違う", "Not the usual BD-rate computed from RD curves"),
                   (d.t("補正の結果は、通常の D1 / D2 BD-rate", "Refinement results use the usual D1 / D2 BD-rate"), 1)],
                  box=(0.62, 4.3, 12.1, 2.2), sizes=d.t((20, 18), (21, 18)))
    text(s, 1.2, 1.45, 11.0, 2.6, [
        {"t": d.t("bpp = 総ビット ÷ 点の数", "bpp = total bits ÷ number of points"), "size": 20},
        {"t": d.t("r_b = 提案の bpp ÷ ELiC の bpp　（b = 16, 14, 12 bit）", "r_b = bpp of the model ÷ bpp of ELiC   (b = 16, 14, 12 bit)"), "size": 20},
        {"t": d.t("ビットの変化 = (r₁₆ × r₁₄ × r₁₂)^(1/3) − 1", "change in bits = (r₁₆ × r₁₄ × r₁₂)^(1/3) − 1"), "size": 22, "bold": True, "color": MAROON}],
         size=20, space=14)


def s_app_results(d):
    s = d.content(d.t("補足：予測側の全結果", "Appendix: All Prediction-Side Results"),
                  d.t("質問用の補足です。予測側の主な構成の結果をまとめています。左の列は ELiC 比のビットの変化で、2 回学習したものは平均です。各精度の列は 1 回目の学習での bpp の変化です。",
                      "Backup for questions: results of the main prediction-side variants. The first column is the change in bits vs. "
                      "ELiC, averaged where there are two runs; the per-precision columns give the bpp change in the first run."))
    R = [(d.t("ELiC（基準、bpp）", "ELiC (reference, bpp)"), "±0", "12.043", "7.145", "2.927"),
         (d.t("kNN（直交座標）", "kNN, Cartesian"), "−2.25%", "−4.61%", "−1.99%", "−0.12%"),
         (d.t("kNN ＋ 球面座標", "kNN + spherical"), "−3.88%", "−7.75%", "−3.35%", "−0.61%"),
         (d.t("走査候補、類似度で選ぶ（GLIC）", "Scan-aware, similarity (GLIC)"), "−3.39%", "−6.76%", "−3.07%", "−0.55%"),
         (d.t("走査候補、距離で選ぶ", "Scan-aware, distance"), "−4.05%", "−8.62%", "−3.46%", "−0.54%"),
         (d.t("走査候補、全候補へ重み", "Scan-aware, soft weights"), "−4.93%", "−9.46%", "−4.24%", "−0.89%"),
         (d.t("走査候補、学習したスコア", "Scan-aware, learned score"), "−5.02%", "−9.84%", "−4.29%", "−0.69%"),
         (d.t("距離で選ぶ、近傍 24 点", "Distance, 24 neighbours"), "−4.78%", "−9.07%", "−4.23%", "−0.87%"),
         (d.t("距離で選ぶ × 2 層", "Distance × 2 layers"), "−6.01%", "−11.78%", "−5.01%", "−0.92%"),
         (d.t("ELiC ＋ 市松模様", "ELiC + checkerboard"), "−2.30%", "−1.28%", "−2.39%", "−3.22%"),
         (d.t("ELiC ＋ 市松模様 ＋ 5×5×5（GFA なし）", "ELiC + checkerboard + 5×5×5 (no GFA)"), "−5.12%", "−6.25%", "−5.20%", "−3.88%"),
         (d.t("距離で選ぶ ＋ 市松模様", "Distance + checkerboard"), "−7.11%", "−10.20%", "−6.48%", "−4.26%"),
         (d.t("距離で選ぶ × 2 ＋ 市松模様", "Distance × 2 + checkerboard"), "−8.44%", "−12.89%", "−7.75%", "−4.50%"),
         (d.t("距離で選ぶ × 2 ＋ 市松模様 ＋ 5×5×5（最良）", "Distance × 2 + checkerboard + 5×5×5 (best)"), "−9.72%", "−14.52%", "−9.16%", "−5.25%")]
    rows = [[d.t("構成", "Model"), d.t("ビットの変化", "Change"), "16 bit", "14 bit", "12 bit"]] + [list(r) for r in R]
    booktabs(s, 0.9, 1.25, 11.5, rows, [5.4, 1.6, 1.5, 1.5, 1.5], size=13, row_h=0.335,
             align=["l", "r", "r", "r", "r"], shade_rows=(14,), bold_rows=(14,))


def s_app_gfa(d):
    s = d.content(d.t("補足：GFA-3D の詳細", "Appendix: GFA-3D in Detail"),
                  d.t("質問用の補足で、GFA-3D の各段階と集約の式です。注意の重みは、特徴のコサイン類似度に、辺の幾何から作るバイアスを足して決めます。値にも相対位置を足すのが GLIC との違いで、近傍がどこにあるかそのものを伝えます。出力の層は 0 で始めるので、学習前は元のモデルと同じです。",
                      "Backup: the stages of GFA-3D and the aggregation formula. Attention weights combine the cosine similarity of "
                      "features with a bias computed from edge geometry. Unlike GLIC we also add relative position to the values, so the "
                      "message carries where the neighbour is. The output layer starts at zero, so before training the model equals the "
                      "original."))
    rows = [[d.t("段階", "Stage"), d.t("内容", "What it does")],
            [d.t("候補", "Candidates"), d.t("Morton 順の窓と方位角の順の窓。座標だけから作る", "Morton-order and azimuth-order windows, from coordinates only")],
            [d.t("近傍の数", "Budget"), d.t("基本は 12 点。24 点や、全候補への重みも試した", "12 by default; 24 and soft weights over all candidates also tried")],
            [d.t("選別", "Selection"), d.t("距離 / 特徴の類似度 / 学習したスコア", "distance / feature similarity / learned score")],
            [d.t("辺の幾何", "Edge geometry"), d.t("Δx, Δy, Δz と、距離・方位・仰角の差", "Δx, Δy, Δz and differences in range, azimuth, elevation")],
            [d.t("受け取る側", "Decoder"), d.t("その時点で受け取る側にある座標と特徴だけを使う。追加で送る情報はない", "only coordinates and features the decoder has at that point; nothing extra is sent")]]
    booktabs(s, 0.75, 1.35, 11.85, rows, [2.4, 9.45], size=15, row_h=0.5, bold_cells=tuple((i, 0) for i in range(1, 6)))
    text(s, 1.0, 4.65, 11.4, 1.6, [
        {"t": "aᵢⱼ = softmaxⱼ( τ · cos(qᵢ, kⱼ) + b(gᵢⱼ) )", "size": 20},
        {"t": d.t("mᵢ = Σⱼ aᵢⱼ ( vⱼ + W gᵢⱼ ),　　xᵢ ← xᵢ + Wₒ mᵢ　（Wₒ = 0 で開始）",
                  "mᵢ = Σⱼ aᵢⱼ ( vⱼ + W gᵢⱼ ),   xᵢ ← xᵢ + Wₒ mᵢ   (Wₒ = 0 at start)"), "size": 20},
        {"t": d.t("gᵢⱼ：辺の幾何、b：gᵢⱼ から作るバイアス、q / k / v：特徴から作るベクトル", "gᵢⱼ: edge geometry, b: bias from gᵢⱼ, q / k / v: vectors from features"),
         "size": 14, "color": GREY_D}], size=20, space=8)


def s_app_d1d2(d):
    s = d.content(d.t("補足：D1 と D2", "Appendix: D1 and D2"),
                  d.t("補足として、非可逆の品質の指標の D1 と D2 です。D1 は元の点と復元した点の距離、D2 はそのずれを元の点の法線方向に測ったものです。どちらも PSNR にして、大きいほど誤差が小さいことを表します。BD-rate は、同じ品質に必要なビットの増減です。",
                      "Backup: the lossy quality metrics D1 and D2. D1 is the distance between an original and a decoded point; D2 "
                      "measures that offset along the normal of the original point. Both are turned into PSNR, where higher means "
                      "smaller error. BD-rate is the change in bits needed for the same quality."),
                  [d.t("**D1**：元の点と復元した点の距離（点と点）", "**D1**: distance between original and decoded points (point-to-point)"),
                   d.t("**D2**：ずれを法線方向に測る（点と面）", "**D2**: the offset along the normal (point-to-plane)"),
                   d.t("PSNR で比べる。大きいほど誤差が小さい", "Compared as PSNR; higher means smaller error"),
                   d.t("**BD-rate**：同じ品質に必要なビットの増減", "**BD-rate**: change in bits needed for the same quality")],
                  box=(6.6, 1.5, 6.1, 4.2), sizes=d.t((20, 18), (21, 18)))
    d1d2_figure(s, d, 1.0, 1.9)


def s_app_refine(d):
    s = d.content(d.t("補足：補正の比較条件", "Appendix: Refinement Comparison"),
                  d.t("補正の比較の条件です。どれも同じ ELiC のビット列を使い、補正なしの格子点を基準にしています。SparsePCGC の公式の重みは学習の条件が違うので参考値です。自前の 3 つは同じ学習量で比べています。",
                      "The refinement comparison: all rows use the same ELiC bitstream and are relative to the unrefined grid points. "
                      "SparsePCGC's official weights were trained differently and are a reference only; our three rows share the same "
                      "training budget."))
    rows = [[d.t("補正", "Refinement"), d.t("学習の条件", "Training"), "D1 BD-rate", "D2 BD-rate"],
            [d.t("補正なし（格子点のまま）", "none (grid points)"), d.t("基準", "baseline"), "0", "0"],
            [d.t("SparsePCGC（公式の重み）", "SparsePCGC (official weights)"), d.t("条件が違う参考値", "different setup (reference)"), "−5.55%", "−7.90%"],
            [d.t("自前、GFA なし", "ours, no GFA"), d.t("同じ学習量", "same budget"), "−7.03%", "−9.73%"],
            ["+ GFA-3D × 1", d.t("同じ学習量", "same budget"), "−12.64%", "−18.96%"],
            ["+ GFA-3D × 2", d.t("同じ学習量", "same budget"), "−15.13%", "−21.53%"]]
    booktabs(s, 0.9, 1.45, 11.5, rows, [4.2, 3.4, 1.95, 1.95], size=17, row_h=0.56, align=["l", "l", "r", "r"], shade_rows=(5,), bold_rows=(5,))
    caption(s, 0.9, 4.95, 11.5, d.t("KITTI テスト 110 フレーム。ビット列はどれも ELiC と同じ", "110 KITTI test frames; every row uses ELiC's bitstream"))


def s_app_refs(d):
    s = d.content(d.t("補足：参考文献", "Appendix: References"),
                  d.t("参考文献です。図は GLIC の Fig. 1(a) と Fig. 2(a)、RENO の Fig. 2 を使いました。点群の図は KITTI のスキャンから作りました。",
                      "References. Figures: GLIC Fig. 1(a) and Fig. 2(a), RENO Fig. 2; the point cloud pictures were made from a KITTI scan."))
    refs = ["GLIC: Adaptive Learned Image Compression with Graph Neural Networks. CVPR 2026 (arXiv:2603.25316)",
            "RENO: Real-Time Neural Compression for 3D LiDAR Point Clouds. CVPR 2025",
            "ELiC: Efficient LiDAR Geometry Compression via Cross-Bit-depth Feature Propagation and Bag-of-Encoders. CVPR 2026 (arXiv:2511.14070)",
            "ELiCv2: Learned LiDAR Geometry Compression under Real-Time Embedded Constraints. arXiv:2611.04174, 2026",
            "TopNet: Transformer-Efficient Occupancy Prediction Network for Octree-Structured Point Cloud Geometry Compression. CVPR 2025",
            "AnyPcc: Compressing Any Point Cloud with a Single Universal Model. CVPR 2026 (arXiv:2510.20331)",
            "OctAttention: Octree-Based Large-Scale Contexts Model for Point Cloud Compression. AAAI 2022",
            "EHEM: Efficient Hierarchical Entropy Model for Learned Point Cloud Compression. CVPR 2023",
            "PCGC: Lossy Point Cloud Geometry Compression via End-to-End Learning. IEEE TCSVT 2021",
            "PCGCv2: Multiscale Point Cloud Geometry Compression. DCC 2021 (arXiv:2011.03799)",
            "SparsePCGC: Sparse Tensor-based Multiscale Representation for Point Cloud Geometry Compression. IEEE TPAMI 2022 (arXiv:2111.10633)",
            "Unicorn: Versatile Point Cloud Compression Using Universal Multiscale Conditional Coding. IEEE TPAMI 2024"]
    text(s, 0.75, 1.3, 11.9, 5.2, [{"t": f"[{i + 1}]  {r}", "size": 13} for i, r in enumerate(refs)], size=13, space=7)


def build(lang, template, out_dir):
    d = Deck(template, lang, date="2026/12/2", footer="Katto Lab. Waseda University")
    F = make_figs(d, out_dir)
    A = os.path.join(out_dir, "assets")
    R = os.path.join(A, "revised")
    s_title(d)
    s_topic(d)
    s_overview(d)
    s_task(d, R)
    s_quant(d, R)
    s_octree(d)
    s_entropy(d)
    s_families(d)
    s_related1(d)
    s_reno(d, R)
    s_elic(d)
    s_related2(d)
    s_problem(d, F)
    s_rings(d, R)
    s_glic(d, A)
    s_glic_arch(d, A)
    s_idea(d)
    s_gfa3d(d)
    s_candidates(d)
    s_places(d)
    s_exp1(d)
    s_res_select(d, F)
    s_checker(d)
    s_res_combo(d, F)
    s_res_levels(d, F)
    s_res_general(d, F)
    s_res_glic(d)
    s_cost(d, F)
    s_refine(d)
    s_res_refine(d, F)
    s_transform(d)
    s_res_tr_scratch(d, F)
    s_res_tr_warm(d)
    s_discuss(d, F)
    s_prior(d)
    s_summary(d)
    s_todo(d)
    s_app_setup(d)
    s_app_metric(d)
    s_app_results(d)
    s_app_gfa(d)
    s_app_d1d2(d)
    s_app_refine(d)
    s_app_refs(d)
    out = os.path.join(out_dir, f"progress_2026-12-02_{lang}.pptx")
    d.save(out)
    print("wrote", out, len(d.prs.slides), "slides")


if __name__ == "__main__":
    template, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for lang in ("ja", "en"):
        build(lang, template, out_dir)
