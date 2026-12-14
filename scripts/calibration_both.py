#!/usr/bin/env python3
"""Calibration of the binary score P(Yes)/[P(Yes)+P(No)] in CQ500 (490 exams, any-hemorrhage question).
Calibration intercept (calibration-in-the-large, slope fixed at 1) and slope by logistic recalibration on the
log odds; Brier score; expected calibration error (10 equal-count bins); bootstrap 95% CIs (2000, stratified).
Also draws Figure S1 (reliability diagram). Usage: python calibration_both.py [en|ja]  (two panels: CQ500, RSNA)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_paper_stats as S
B = Path(__file__).resolve().parents[1]
LANG = sys.argv[1] if len(sys.argv) > 1 else "en"; J = LANG == "ja"
if J:
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
RF = {"neurovfm_llm": ("neurovfm_llm_cq500_all491_anyich", "NeuroVFM-LLM", "#2E6FB0"),
      "medgemma2_26b": ("medgemma2_26b_cq500_all491_anyich", "MedGemma 2 26B", "#D97B29"),
      "medgemma2_e4b": ("medgemma2_e4b_cq500_all491_anyich", "MedGemma 2 E4B", "#8E6BB8")}
# Marker and line style carry identity without color (same colors as Figs 2-4)
STY = {"neurovfm_llm": dict(marker="o", ls="-", mfc="white"), "medgemma2_26b": dict(marker="s", ls="-", mfc=None),
       "medgemma2_e4b": dict(marker="^", ls=(0, (4, 2)), mfc="white")}


def calib(y, lo):
    p = 1 / (1 + np.exp(-lo))
    nll = lambda z: np.sum(np.logaddexp(0, z) - y * z)
    a0 = minimize_scalar(lambda a: nll(a + lo), bounds=(-30, 30), method="bounded").x
    ab = minimize(lambda v: nll(v[0] + v[1] * lo), [0.0, 1.0], method="BFGS").x
    bins = np.array_split(np.argsort(p), 10)
    ece = sum(len(b) / len(y) * abs(y[b].mean() - p[b].mean()) for b in bins)
    return dict(intercept=float(a0), slope=float(ab[1]), brier=float(np.mean((p - y) ** 2)),
                ece=float(ece), mean_p=float(p.mean()), prev=float(y.mean()))


DS = {"cq500": {"neurovfm_llm": "neurovfm_llm_cq500_all491_anyich", "medgemma2_26b": "medgemma2_26b_cq500_all491_anyich",
                "medgemma2_e4b": "medgemma2_e4b_cq500_all491_anyich"},
      "rsna": {k: f"{k}_rsna500v2_anyich" for k in RF}}
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3))
for (dsn, files), ax, let, title in zip(DS.items(), axes, "AB", ["CQ500", "RSNA"]):
    out = {}
    ax.plot([0, 1], [0, 1], color="#C9CED4", lw=0.8, ls=":")
    for k, (_, name, col) in RF.items():
        rs = S.load_cohort(B / f"results/{files[k]}.jsonl", exclude_chronic=False)
        y = np.array([r["ground_truth"]["maj_ICH"] for r in rs], float)
        lo = np.clip(np.array([r["_logit_diff"] for r in rs], float), -30, 30)
        est = calib(y, lo)
        rng = np.random.default_rng(42); pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]; bs = []
        for _ in range(2000):
            idx = np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))]
            bs.append(calib(y[idx], lo[idx]))
        est["ci"] = {m: [float(np.percentile([b[m] for b in bs], 2.5)), float(np.percentile([b[m] for b in bs], 97.5))]
                     for m in ["intercept", "slope", "brier", "ece"]}
        out[k] = est
        p = 1 / (1 + np.exp(-lo)); bins = np.array_split(np.argsort(p), 10)
        st = STY[k]
        ax.plot([p[b].mean() for b in bins], [y[b].mean() for b in bins], marker=st["marker"], ms=4.5, lw=1.2, ls=st["ls"], color=col,
                mfc=st["mfc"] or col, mec=col, mew=1.0, label=name, clip_on=False, zorder=3)
        print(dsn, name, {m: round(v, 3) for m, v in est.items() if m != "ci"}, {m: [round(a, 3) for a in v] for m, v in est["ci"].items()})
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"{let}  {title}", loc="left", fontsize=9, fontweight="bold")
    ax.set_xlabel("Mean P(Yes) in bin" if not J else "ビン内の P(Yes) の平均", fontsize=8)
    ax.set_ylabel("Observed proportion with hemorrhage" if not J else "出血ありの実際の割合", fontsize=8)
    ax.tick_params(labelsize=7)
    if let == "B": ax.legend(fontsize=6.5, loc="lower right", frameon=False, handlelength=3)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    if not J:
        (B / f"paper/tables/calibration_{dsn}.json").write_text(json.dumps(out, indent=1))
fig.tight_layout()
stem = "figS1_calibration_v3" + ("_ja" if J else "")
fig.savefig(B / f"paper/figures/{stem}.png", dpi=600, facecolor="white"); fig.savefig(B / f"paper/figures/{stem}.pdf")
