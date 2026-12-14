#!/usr/bin/env python3
"""Figure 1 (v2): study flow (A) and three outputs per model (B).
Drawn at 6.5 in (printed width ~6.3 in) with box titles 9.5 pt and body 8.5 pt, so text stays legible on the page.
Usage: python make_fig1_v2.py [ja|en]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
OUT = Path(__file__).resolve().parents[1] / "paper/figures"
plt.rcParams["font.family"] = (["Noto Sans CJK JP", "DejaVu Sans"] if LANG == "ja"
                               else ["Arial", "Liberation Sans", "DejaVu Sans"])

INK, SUB, LINE = "#1F2328", "#4A535C", "#6E7781"
FLOW = ("#F3F6F9", "#6E7781")
MAIN = ("#E3ECF6", "#3B5B7E")
EXCL = ("#FFFFFF", "#A5AEB8")
OUTC = [("#FBF0E0", "#B7791F"), ("#F7E6EE", "#A2466B"), ("#E2F1EE", "#2C7A6B")]
TS, BS, PS = 9.5, 8.5, 11  # title, body, panel label (pt)

T = {
    "en": dict(
        A="A", B="B",
        all=("CQ500 head CT", "491 examinations"),
        ex1=("Excluded (n = 1)", "incomplete scan"),
        prim=("CQ500 analysis", "490 examinations\n205 hemorrhage\n285 no hemorrhage"),
        rall=("RSNA ICH", "21 744 examinations"),
        rex=("Excluded (n = 997)", "irregular series;\nthen random sample"),
        rprim=("RSNA analysis", "500 examinations\n200 hemorrhage\n300 no hemorrhage"),
        ct="Same head CT series",
        m1=("NeuroVFM-LLM", "3D volume"),
        m2=("MedGemma 2", "26B, E4B; slices"),
        o=[("Free-text\nreport", "hemorrhage\nnot asked"),
           ("Direct\nanswer", "“Intracranial\nhemorrhage?”\nin text"),
           ("Binary\nscore", "same question;\nP(Yes) vs\nP(No)")],
        r1="Text classified\n(positive, denial,\nnot mentioned, uncertain)",
        r2="Threshold\napplied",
    ),
    "ja": dict(
        A="A", B="B",
        all=("CQ500 頭部 CT", "491 検査"),
        ex1=("除外（1 検査）", "撮像範囲が不完全"),
        prim=("CQ500 の解析", "490 検査\n出血 205\n出血なし 285"),
        rall=("RSNA ICH", "21 744 検査"),
        rex=("除外（997 検査）", "不規則なシリーズ；\nその後無作為抽出"),
        rprim=("RSNA の解析", "500 検査\n出血 200\n出血なし 300"),
        ct="同じ頭部 CT シリーズ",
        m1=("NeuroVFM-LLM", "3 次元画像"),
        m2=("MedGemma 2", "26B・E4B、スライス"),
        o=[("自由記載\nレポート", "出血は\n尋ねない"),
           ("直接質問\nへの回答", "「頭蓋内出血は\nありますか」\nに文章で回答"),
           ("二択\nスコア", "同じ質問で\nYes と No の\n確率を比較")],
        r1="生成文を分類\n（陽性・否定・\n言及なし・不確実）",
        r2="閾値を\n適用",
    ),
}[LANG]

W, H = 6.5, 4.6
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 65)
ax.set_ylim(0, 46)
ax.axis("off")
PT = 72 / 10  # points per data unit (1 unit = 0.1 in)


def box(x, y, w, h, title, body="", c=FLOW, lw=0.9, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7",
                                fc=c[0], ec=c[1], lw=lw, zorder=2))
    if not body:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=TS if bold else BS,
                fontweight="bold" if bold else "normal", color=INK, linespacing=1.2, zorder=3)
        return
    nt, nb = title.count("\n") + 1, body.count("\n") + 1
    th, bh = nt * TS * 1.2 / PT, nb * BS * 1.2 / PT  # text heights in data units
    gap = 0.6
    top = y + h / 2 + (th + gap + bh) / 2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=TS, fontweight="bold", color=INK,
            linespacing=1.2, zorder=3)
    ax.text(x + w / 2, top - th - gap, body, ha="center", va="top", fontsize=BS, color=SUB,
            linespacing=1.2, zorder=3)


def seg(*pts, head=False):
    xs, ys = zip(*pts)
    if head:
        ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1] + 0.9 if ys[-1] < ys[-2] else ys[-1],), color=LINE,
                lw=0.9, zorder=1, solid_capstyle="butt")
        ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-1], ys[-1] + 1.0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", color=LINE, lw=0.9,
                                    shrinkA=0, shrinkB=0), zorder=1)
    else:
        ax.plot(xs, ys, color=LINE, lw=0.9, zorder=1, solid_capstyle="butt")


# ---------------- Panel A ----------------
ax.text(0.3, 44.8, T["A"], fontsize=PS, fontweight="bold", color=INK, va="center")
RSNA = "rsna" in sys.argv
cols = [(1.0, T["all"], T["ex1"], T["prim"])] + ([(17.0, T["rall"], T["rex"], T["rprim"])] if RSNA else [])
mw = 15.0 if RSNA else 22.0
if not RSNA:
    cols = [(4.5, T["all"], T["ex1"], T["prim"])]
for x0, a1, e1, p1 in cols:
    cc = x0 + mw / 2
    box(x0, 36.0, mw, 7.0, *a1)
    seg((cc, 36.0), (cc, 33.2), head=True)
    box(x0 + 1.0, 26.2, mw - 2.0, 7.0, *e1, c=EXCL)
    seg((cc, 26.2), (cc, 21.0), head=True)
    box(x0, 9.0, mw, 12.0, *p1, c=MAIN, lw=1.2)
ax.plot([33.0, 33.0], [1.0, 45.0], color="#D0D7DE", lw=0.6)

# ---------------- Panel B ----------------
bx = 34.5
ax.text(bx, 44.8, T["B"], fontsize=PS, fontweight="bold", color=INK, va="center")
L, R = bx + 1.0, 64.5
box(L, 39.0, R - L, 4.2, T["ct"], c=MAIN, lw=1.2)
mw2 = (R - L - 1.0) / 2
m1c, m2c = L + mw2 / 2, L + mw2 + 1.0 + mw2 / 2
seg((m1c, 39.0), (m1c, 36.2), head=True)
seg((m2c, 39.0), (m2c, 36.2), head=True)
box(L, 30.6, mw2, 5.6, *T["m1"])
box(L + mw2 + 1.0, 30.6, mw2, 5.6, *T["m2"])
ow, og = (R - L - 2 * 0.8) / 3, 0.8
oc = [L + i * (ow + og) + ow / 2 for i in range(3)]
seg((m1c, 30.6), (m1c, 28.6))
seg((m2c, 30.6), (m2c, 28.6))
seg((oc[0], 28.6), (oc[2], 28.6))
for x in oc:
    seg((x, 28.6), (x, 26.0), head=True)
for i, (t, b) in enumerate(T["o"]):
    box(L + i * (ow + og), 13.0, ow, 13.0, t, b, c=OUTC[i], lw=1.3)
seg((oc[0], 13.0), (oc[0], 10.8))
seg((oc[1], 13.0), (oc[1], 10.8))
seg((oc[0], 10.8), (oc[1], 10.8))
mid = (oc[0] + oc[1]) / 2
seg((mid, 10.8), (mid, 8.3), head=True)
seg((oc[2], 13.0), (oc[2], 8.3), head=True)
box(L, 0.8, 2 * ow + og, 7.5, T["r1"], c=EXCL, bold=False)
box(L + 2 * (ow + og), 0.8, ow, 7.5, T["r2"], c=EXCL, bold=False)

stem = ("fig1_study_workflow_v3_rsna" if RSNA else "fig1_study_workflow_v2") + ("_ja" if LANG == "ja" else "")
fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
print(OUT / f"{stem}.png")
