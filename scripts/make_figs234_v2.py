#!/usr/bin/env python3
"""Figures 2-4 (v2): drawn at print width (6.5 in), reader-facing terms, English or Japanese.
Model colors validated with the dataviz palette checker (#2E6FB0, #D97B29, #8E6BB8; CVD dE >= 22).
Usage: python make_figs234_v2.py [en|ja]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pydicom
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cq500_dicom import select_best_ncct_series  # noqa: E402
from run_paper_stats import load_cohort  # noqa: E402

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "paper/figures"
SUF = "_ja" if LANG == "ja" else ""
J = LANG == "ja"

plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "DejaVu Sans"] if J else ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#57606A", "axes.linewidth": 0.7, "xtick.color": "#57606A", "ytick.color": "#57606A",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.labelcolor": "#1F2328", "text.color": "#1F2328",
    "legend.frameon": False, "pdf.fonttype": 42,
})
INK, SUB, GRID = "#1F2328", "#57606A", "#E6E9ED"
C_NV, C_26, C_E4 = "#2E6FB0", "#D97B29", "#8E6BB8"
G_FREE, G_QA = "#C4CAD1", "#7D8691"
C_NEG = "#A9B1BA"

L = {
    "en": dict(nv="NeuroVFM-LLM", m26="MedGemma 2 26B", e4="MedGemma 2 E4B",
               free="Free-text report", qa="Direct answer", s90="Binary score (spec. 90% target)",
               s80="Binary score (spec. 80% target)", fpr="1 − Specificity", sens="Sensitivity",
               ppv="Positive predictive value", prev="Prevalence",
               score="Binary score (log odds of Yes vs No)", dens="Density",
               hem="Hemorrhage", nohem="No hemorrhage", p05="Probability 0.5",
               thr="Threshold, spec. 90% target",
               resc_x="Additional false-positive results\nper 100 examinations without hemorrhage",
               resc_y="Unreported hemorrhages recovered (%)", curve="Binary score",
               sens_pct="Sensitivity (%)",
               sub=["Intraventricular", "Midline shift", "Mass effect", "Epidural", "Subarachnoid",
                    "Intraparenchymal", "Subdural", "Chronic"],
               s90s="Binary score, spec. 90%", s80s="Binary score, spec. 80%", misses="misses"),
    "ja": dict(nv="NeuroVFM-LLM", m26="MedGemma 2 26B", e4="MedGemma 2 E4B",
               free="自由記載レポート", qa="直接質問への回答", s90="二択スコア（特異度 90% 目標）",
               s80="二択スコア（特異度 80% 目標）", fpr="1 − 特異度", sens="感度",
               ppv="陽性的中率", prev="有病率",
               score="二択スコア（Yes と No の対数オッズ）", dens="密度",
               hem="出血", nohem="出血なし", p05="確率 0.5",
               thr="閾値（特異度 90% 目標）",
               resc_x="出血なし 100 検査あたりの追加偽陽性",
               resc_y="報告されなかった出血の追加検出（%）", curve="二択スコア",
               sens_pct="感度（%）",
               sub=["脳室内出血", "正中偏位", "腫瘤効果", "硬膜外血腫", "くも膜下出血", "脳実質内出血", "硬膜下血腫", "慢性出血"],
               s90s="二択スコア 特異度 90%", s80s="二択スコア 特異度 80%", misses="見逃し"),
}[LANG]


def panel(ax, letter, title=""):
    ax.set_title(f"{letter}  {title}" if title else letter, loc="left", fontweight="bold", fontsize=9, pad=6)


def save(fig, stem):
    fig.savefig(OUT / f"{stem}{SUF}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}{SUF}.pdf", facecolor="white")
    plt.close(fig)
    print(OUT / f"{stem}{SUF}.png")


RS = "rsna" in sys.argv
DSUF = "_rsna" if RS else ""
stats = (json.loads((BASE / "paper/tables/stats_rsna.json").read_text())["rsna500"] if RS
         else json.loads((BASE / "paper/tables/stats_all.json").read_text())["all490"])
S = {k: stats[k] for k in ["neurovfm_llm", "medgemma2_26b", "medgemma2_e4b"]}
# any-hemorrhage question runs ("Is there intracranial hemorrhage on this head CT?")
RFILE = {"neurovfm_llm": "neurovfm_llm_cq500_all491_anyich", "medgemma2_26b": "medgemma2_26b_cq500_all491_anyich",
         "medgemma2_e4b": "medgemma2_e4b_cq500_all491_anyich"}
if RS:
    RFILE = {k: f"{k}_rsna500v2_anyich" for k in RFILE}
R = {k: load_cohort(BASE / f"results/{RFILE[k]}.jsonl", exclude_chronic=False) for k in S}
y = np.array([r["ground_truth"]["maj_ICH"] for r in R["medgemma2_26b"]], dtype=int)
D = {k: np.array([r["_logit_diff"] for r in R[k]], dtype=float) for k in S}
MODELS = [("neurovfm_llm", L["nv"], C_NV, "-"), ("medgemma2_26b", L["m26"], C_26, "-"),
          ("medgemma2_e4b", L["e4"], C_E4, (0, (4, 2)))]


# ---------------------------------------------------------------- Figure 2
def fig2():
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.6))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.10, wspace=0.30, hspace=0.66)
    axA, axB, axC, axD = axs.ravel()
    for k, name, col, ls in MODELS:
        f, t, _ = roc_curve(y, D[k])
        axA.plot(f, t, color=col, lw=1.4, ls=ls, label=f"{name} ({S[k]['scores']['auroc']:.3f})")
        p, r, _ = precision_recall_curve(y, D[k])
        axB.plot(r, p, color=col, lw=1.4, ls=ls, label=f"{name} ({S[k]['scores']['auprc']:.3f})")
    axA.plot([0, 1], [0, 1], color="#C9CED4", lw=0.7, ls=":")
    axB.axhline(y.mean(), color="#C9CED4", lw=0.7, ls=":")
    axB.text(0.99, y.mean() - 0.035, f"{L['prev']} {y.mean():.2f}", fontsize=6.5, color=SUB, ha="right")
    # operating points for the two main models
    mk = [("free_report", "s", "white"), ("direct_qa", "D", "white"), ("spec_0.90", "o", None), ("spec_0.80", "^", None)]
    for k, name, col, _ in MODELS[:2]:
        sd = S[k]
        for key, m, fc in mk:
            d = sd[key] if key in ("free_report", "direct_qa") else sd["oof_overall"][key]
            for ax, xv, yv in [(axA, 1 - d["spec"], d["sens"]), (axB, d["sens"], d["ppv"])]:
                ax.scatter([xv], [yv], marker=m, s=30, facecolor=fc or col, edgecolor=col, linewidth=1.1, zorder=5)
    h_models = axA.get_legend_handles_labels()
    axA.legend(*h_models, loc="lower right", title="AUC", title_fontsize=7, handlelength=2.0)
    axB.legend(loc="lower left", bbox_to_anchor=(0.0, 0.06), title="AUPRC", title_fontsize=7, handlelength=2.0)
    pts = [Line2D([], [], marker="s", ls="", mfc="white", mec=INK, ms=4.5, label=L["free"]),
           Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=4, label=L["qa"]),
           Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=4.5, label=L["s90"]),
           Line2D([], [], marker="^", ls="", mfc=INK, mec=INK, ms=4.5, label=L["s80"])]
    fig.legend(handles=pts, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.475), fontsize=6.8,
               handletextpad=0.3, columnspacing=1.2)
    for ax in (axA, axB):
        ax.set_xlim(-0.01, 1.01)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axA.set_ylim(-0.01, 1.01)
    axB.set_ylim(0.3, 1.02)
    axA.set_xlabel(L["fpr"]); axA.set_ylabel(L["sens"])
    axB.set_xlabel(L["sens"]); axB.set_ylabel(L["ppv"])
    panel(axA, "A"); panel(axB, "B")
    for ax, k, name, col, bins, letter in [(axC, "neurovfm_llm", L["nv"], C_NV, np.linspace(-12, 12, 33), "C"),
                                           (axD, "medgemma2_26b", L["m26"], C_26, np.linspace(-18, 20, 39), "D")]:
        ax.hist(D[k][y == 0], bins=bins, density=True, color=C_NEG, alpha=0.75, edgecolor="white", lw=0.4,
                label=L["nohem"])
        ax.hist(D[k][y == 1], bins=bins, density=True, color=col, alpha=0.75, edgecolor="white", lw=0.4,
                label=L["hem"])
        t90 = S[k]["oof_overall"]["spec_0.90"]["median_thr_logit"]
        ax.axvline(0, ymax=0.66, color=INK, lw=0.8, ls="--", label=L["p05"])
        ax.axvline(t90, ymax=0.66, color=INK, lw=0.8, ls=":", label=f"{L['thr']} ({t90:+.1f})")
        ax.set_xlabel(L["score"]); ax.set_ylabel(L["dens"])
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.legend(loc="upper left", fontsize=6.3, handlelength=1.6)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
        panel(ax, letter, name)
    save(fig, "fig2_roc_calibration_v2" + DSUF)


# ---------------------------------------------------------------- Figure 3
def fig3():
    fig = plt.figure(figsize=(6.5, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], left=0.20, right=0.98, top=0.95, bottom=0.135,
                          wspace=0.08, hspace=0.42)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0]); axC = fig.add_subplot(gs[1, 1])
    # A: recovery curve
    for k, name, col, ls in MODELS:
        miss = np.array([r["_logit_diff"] for r in R[k] if r["ground_truth"]["maj_ICH"] == 1 and r["_free_pos"] == 0])
        neg = np.array([r["_logit_diff"] for r in R[k] if r["ground_truth"]["maj_ICH"] == 0 and r["_free_pos"] == 0])
        th = np.sort(np.unique(np.r_[miss, neg]))[::-1]
        xs = np.r_[0, [(neg >= t).mean() * 100 for t in th]]
        ys = np.r_[0, [(miss >= t).mean() * 100 for t in th]]
        axA.step(xs, ys, where="post", color=col, lw=1.4, ls=ls, label=f"{name} ({len(miss)} {L['misses']})")
        rr = S[k]["oof_rescue"]
        qa = rr["direct_qa"]
        axA.scatter([qa["extra_alerts_per_100"]], [qa["rescue_rate"] * 100], marker="D", s=26, facecolor="white",
                    edgecolor=col, linewidth=1.1, zorder=5)
        for key, m in [("oof_spec_0.95", "o"), ("oof_spec_0.90", "^")]:
            d = rr[key]
            axA.scatter([d["extra_alerts_per_100"]], [d["rescue_rate"] * 100], marker=m, s=30, color=col, zorder=6)
    for v in (5, 10):
        axA.axvline(v, color="#C9CED4", lw=0.7, ls=":")
    axA.set_xlim(0, 30); axA.set_ylim(0, 80)
    axA.set_xlabel(L["resc_x"]); axA.set_ylabel(L["resc_y"])
    axA.grid(color=GRID, lw=0.5); axA.set_axisbelow(True)
    h, _ = axA.get_legend_handles_labels()
    extra = [Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=4, label=L["qa"]),
             Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=4.5,
                    label="≤5 / 100" + ("（交差検証）" if J else " (cross-validated)")),
             Line2D([], [], marker="^", ls="", mfc=INK, mec=INK, ms=4.5,
                    label="≤10 / 100" + ("（交差検証）" if J else " (cross-validated)"))]
    axA.legend(handles=h + extra, loc="lower right", fontsize=6.6, ncol=2)
    panel(axA, "A")
    # B, C: subtype bars
    order = ["IVH", "MidlineShift", "MassEffect", "EDH", "SAH", "IPH", "SDH", "ChronicBleed"]
    for ax, k, name, col, letter in [(axB, "neurovfm_llm", L["nv"], C_NV, "B"), (axC, "medgemma2_26b", L["m26"], C_26, "C")]:
        sub = S[k]["subtypes"]
        lab = dict(zip(["IVH", "MidlineShift", "MassEffect", "EDH", "SAH", "IPH", "SDH", "ChronicBleed"], L["sub"]))
        order = [s_ for s_ in ["IVH", "MidlineShift", "MassEffect", "EDH", "SAH", "IPH", "SDH", "ChronicBleed"] if s_ in sub]
        vals = [[sub[s][key][1] * 100 for s in order] for key in ("free", "qa", "oof_spec90", "oof_spec80")]
        cols = [G_FREE, G_QA, col, col]
        alphas = [1, 1, 0.45, 1]
        yp = np.arange(len(order)); hh = 0.19
        for i, (v, c, a) in enumerate(zip(vals, cols, alphas)):
            ax.barh(yp + (i - 1.5) * hh, v, height=hh * 0.88, color=c, alpha=a, lw=0)
        for j in range(len(order)):
            ax.text(vals[3][j] + 1.5, yp[j] + 1.5 * hh, f"{vals[3][j]:.0f}", va="center", fontsize=6.3, color=INK)
            ax.text(vals[0][j] + 1.5, yp[j] - 1.5 * hh, f"{vals[0][j]:.0f}", va="center", fontsize=6.3, color=SUB)
        ax.set_yticks(yp)
        ax.set_yticklabels([f"{lab[s]} ({sub[s]['n']})" for s in order] if letter == "B" else [])
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel(L["sens_pct"]); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        panel(ax, letter, name)
    leg = [Patch(color=G_FREE, label=L["free"]), Patch(color=G_QA, label=L["qa"]),
           Patch(color="#9AA3AD", alpha=0.6, label=L["s90s"]), Patch(color="#3D4650", label=L["s80s"])]
    fig.legend(handles=leg, loc="lower center", ncol=4, bbox_to_anchor=(0.59, 0.0), fontsize=6.6,
               handlelength=1.2, columnspacing=1.0)
    fig.text(0.585, 0.035, "", fontsize=6)
    save(fig, "fig3_rescue_and_subtypes_v2" + DSUF)


# ---------------------------------------------------------------- Figure 4
def slice_img(case, idx1):
    best = select_best_ncct_series(BASE / "data/cq500/dicom" / case)
    recs = []
    for p in best.path.glob("*.dcm"):
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        ipp = getattr(ds, "ImagePositionPatient", None)
        recs.append((float(ipp[2]) if ipp is not None else float(getattr(ds, "InstanceNumber", 0)), p))
    recs.sort(key=lambda x: x[0])
    ds = pydicom.dcmread(recs[min(max(idx1 - 1, 0), len(recs) - 1)][1])
    hu = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1) or 1) + float(
        getattr(ds, "RescaleIntercept", 0) or 0)
    return np.clip(hu / 80.0, 0, 1)


# Cases from scripts/select_fig4_cases.py (pre-specified rule); slice = level showing the hemorrhage best (1-based,
# inferior to superior). Reports are quoted verbatim, one sentence per line; "[...]" marks omitted sentences unrelated
# to hemorrhage (the 26B report of case 114 also invented a patient history, omitted here and stated in the legend).
F4 = json.loads((BASE / "paper/tables/fig4_cases.json").read_text())
SLICE = {"CQ500-CT-274": 21, "CQ500-CT-461": 17, "CQ500-CT-264": 33, "CQ500-CT-297": 22, "CQ500-CT-86": 21,
         "CQ500-CT-227": 20}
SUBN = {"en": dict(IPH="intraparenchymal", IVH="intraventricular", SDH="subdural", EDH="epidural", SAH="subarachnoid", ChronicBleed="chronic"),
        "ja": dict(IPH="脳実質内", IVH="脳室内", SDH="硬膜下", EDH="硬膜外", SAH="くも膜下", ChronicBleed="慢性")}[LANG]
DENY = ("no acute intracranial hemorrhage", "no intracranial hemorrhage", "no evidence of hemorrhage",
        "no evidence of acute intracranial hemorrhage", "no evidence of intracranial hemorrhage")


WRAP = 40
TS4 = 6.5          # report text (pt)
LH = 0.110         # line height (in)


def _wrap(t, bold):
    import textwrap
    return [(w, bold) for w in textwrap.wrap(t, WRAP, subsequent_indent="   ")]


def report_lines(rec, model):
    """[(text, style)] for Findings and Impression (MedGemma) or the findings list (NeuroVFM-LLM).
    style: True = bold (sentence denying hemorrhage or section head), False = plain, "note" = italic gray."""
    import re
    txt = rec["free_report"].replace("**", "")
    out = []
    if model == "neurovfm_llm":
        out.append(("Findings:", True))
        for ln in txt.split("Findings:")[-1].strip().splitlines():
            if ln.strip():
                out += _wrap(ln.strip(), False)
        return out
    part = re.split(r"(?i)impression:", re.split(r"(?i)findings:", txt)[-1])[0]
    out.append(("Findings:", True))
    if True:
        sents = re.split(r"(?<=[a-z\)][.])\s+", " ".join(part.split()))
        skipped = False
        for st in sents:
            if not st:
                continue
            if st.startswith("The patient is") or "year-old" in st:
                if not skipped:
                    out.append(("__RUN__[...]", False)); skipped = True
                continue
            out.append(("__RUN__" + st, any(d in st.lower() for d in DENY)))
    return out


def draw_report(fig, items, x, y, width, FW, FH):
    """Draw report items; consecutive '__RUN__' sentences flow as one paragraph (words placed one by one so that
    bold denial sentences can sit inline). Returns the number of lines used."""
    r = fig.canvas.get_renderer()
    sp_w = {}

    def wpx(w, bold):
        t = fig.text(0, 0, w, fontsize=TS4, fontweight="bold" if bold else "normal")
        bb = t.get_window_extent(renderer=r); t.remove()
        return bb.width / fig.dpi

    line, cx = 0, 0.0
    sp = 0.7 * (wpx("a a", False) - 2 * wpx("a", False))
    prev_run = False
    for t, b in items:
        if t.startswith("__RUN__"):
            if not prev_run:
                cx = 0.0
            for w in t[7:].split():
                ww = wpx(w, b)
                if cx > 0 and cx + ww > width:
                    line += 1; cx = 0.0
                fig.text((x + cx) / FW, (y - line * LH) / FH, w, fontsize=TS4, va="top",
                         fontweight="bold" if b else "normal", color=INK)
                cx += ww + sp
            prev_run = True
            continue
        if prev_run:
            line += 1
        prev_run = False
        fig.text(x / FW, (y - line * LH) / FH, t, fontsize=TS4, va="top",
                 fontweight="bold" if b is True else "normal", color=INK)
        line += 1
    return line + (1 if prev_run else 0)


def qa_lines(rec):
    """Direct answer: the sentence that states the hemorrhage judgment (else the first sentence)."""
    import re
    q = " ".join(rec["direct_qa"].replace("**", "").split())
    sents = re.split(r"(?<=[.])\s+", q)
    pick = next((x for x in sents if "hemorrhage" in x.lower()), sents[0])
    if len(pick) > 120:
        pick = pick[:118] + "\u2026"
    lab = "Direct answer: " if not J else "直接質問への回答："
    return [(lab, True)] + _wrap("\u201c" + pick + "\u201d", any(d in pick.lower() for d in DENY))


def fig4():
    FW = 6.5
    rows = {"neurovfm_llm": 2.78, "medgemma2_26b": 2.92, "medgemma2_e4b": 2.68}  # row heights (in)
    FH = 0.1 + sum(rows.values()) + 0.30
    fig = plt.figure(figsize=(FW, FH))
    cw, im = 3.22, 1.30
    LBL = {"neurovfm_llm": (L["nv"], C_NV), "medgemma2_26b": (L["m26"], C_26), "medgemma2_e4b": (L["e4"], C_E4)}
    n, top0 = 0, FH - 0.06
    for k in ["neurovfm_llm", "medgemma2_26b", "medgemma2_e4b"]:
        name, col = LBL[k]
        recs = {r["name"]: r for r in R[k]}
        neg = D[k][y == 0]
        for c, cs in enumerate(F4[k]):
            rec = recs[cs["name"]]
            x0, top = 0.06 + c * (cw + 0.02), top0
            num = cs["name"].split("-")[-1]
            typ = ("omission type" if k == "neurovfm_llm" else "denial type") if not J else ("省略型" if k == "neurovfm_llm" else "否定型")
            head = f"{'ABCDEF'[n]}  {name} \u00b7 {typ}" if not J else f"{'ABCDEF'[n]}  {name}・{typ}"
            fig.text(x0 / FW, top / FH, head, fontsize=8, fontweight="bold", va="top", color=INK)
            subs = " + ".join(SUBN[s] for s in cs["subtypes"])
            ms = cs["midline"] == 1
            ref = (f"Reference: {subs} hemorrhage" + ("; midline shift" if ms else "") + " (3 of 3 readers)" if not J
                   else f"正解：{subs}出血" + ("、正中偏位" if ms else "") + "（読影医 3 人中 3 人）")
            import textwrap
            rl = textwrap.wrap(ref, 70 if not J else 34)
            for i, t in enumerate(rl):
                fig.text(x0 / FW, (top - 0.17 - i * 0.11) / FH, t, fontsize=6.3, color=SUB, va="top")
            ytop = top - 0.22 - len(rl) * 0.11
            ib = ytop - im
            ax = fig.add_axes([x0 / FW, ib / FH, im / FW, im / FH])
            ax.imshow(slice_img(cs["name"], SLICE[cs["name"]]), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            # left column under the image: probability, rank, score strip
            pv = cs["p_yes"]
            pvs = ">0.999" if pv > 0.9995 else f"{pv:.3f}"
            pct = cs["pct_above_neg"]
            l1 = f"P(Yes) = {pvs}" if not J else f"P(Yes) = {pvs}"
            allx = pct >= 99.95
            l2 = ((f"higher than all 285 exams" if allx else f"higher than {int(pct)}% of 285 exams") if not J else
                  ("出血なし 285 検査のすべてより高い" if allx else f"出血なし 285 検査の {int(pct)}% より高い"))
            l3 = "without hemorrhage" if not J else ""
            fig.text(x0 / FW, (ib - 0.06) / FH, l1, fontsize=6.6, fontweight="bold", va="top", color=INK)
            fig.text(x0 / FW, (ib - 0.18) / FH, l2, fontsize=6.0, va="top", color=INK)
            if l3:
                fig.text(x0 / FW, (ib - 0.285) / FH, l3, fontsize=6.0, va="top", color=INK)
            sx = fig.add_axes([(x0 + 0.02) / FW, (ib - 0.80) / FH, (im - 0.02) / FW, 0.30 / FH])
            lo, hi = min(neg.min(), cs["score"]), max(neg.max(), cs["score"])
            sx.hist(neg, bins=np.linspace(lo - 0.3, hi + 0.3, 30), color=C_NEG, lw=0)
            sx.axvline(cs["thr"], color=SUB, lw=0.8, ls=(0, (3, 2)))
            sx.plot([cs["score"]], [sx.get_ylim()[1] * 0.6], marker="v", ms=6, color=col, mec="white", mew=0.5, zorder=5)
            sx.set_yticks([]); sx.spines["left"].set_visible(False)
            sx.locator_params(axis="x", nbins=4)
            sx.tick_params(axis="x", labelsize=5.6, length=2, pad=1)
            sx.set_xlabel("Log odds (Yes vs No)" if not J else "対数オッズ（Yes 対 No）", fontsize=5.6, labelpad=1)
            # right column: report, then direct answer
            tx = x0 + im + 0.09
            nl = draw_report(fig, report_lines(rec, k), tx, ytop, x0 + cw - tx - 0.04, FW, FH)
            bottom_text = ytop - nl * LH
            assert bottom_text > top - rows[k] + 0.02, (cs["name"], bottom_text, top - rows[k])
            n += 1
        top0 -= rows[k]
    leg = [Patch(color=C_NEG, label="Examinations without hemorrhage" if not J else "出血なしの検査"),
           Line2D([], [], color=SUB, lw=0.8, ls=(0, (3, 2)),
                  label="Threshold, \u226410 additional false positives per 100" if not J
                  else "閾値（追加偽陽性 100 検査あたり 10 件以下）"),
           Line2D([], [], marker="v", ls="", color=INK, ms=5, label="This examination" if not J else "この検査")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, 0.0), handlelength=1.6)
    save(fig, "fig4_discordant_cases_v5")


if "4only" not in sys.argv: fig2()
if RS: fig3(); sys.exit(0)
if "4only" not in sys.argv: fig3()
fig4()
