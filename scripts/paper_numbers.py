#!/usr/bin/env python3
"""Dump every number used in the manuscript (any-hemorrhage question runs) to paper/tables/paper_numbers.md."""
import json, math, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_paper_stats as S

B = Path(__file__).resolve().parents[1]
RSNA = len(sys.argv) > 1 and sys.argv[1] == "rsna"
ST = json.loads((B / ("paper/tables/stats_rsna.json" if RSNA else "paper/tables/stats_all.json")).read_text())
COHS = ["rsna500"] if RSNA else ["acute471", "all490"]
RF = {"neurovfm_llm": "neurovfm_llm_cq500_all491_anyich", "medgemma2_26b": "medgemma2_26b_cq500_all491_anyich",
      "medgemma2_e4b": "medgemma2_e4b_cq500_all491_anyich"}
if RSNA:
    RF = {k: f"{k}_rsna500v2_anyich" for k in RF}
NM = {"neurovfm_llm": "NeuroVFM-LLM", "medgemma2_26b": "MedGemma 2 26B", "medgemma2_e4b": "MedGemma 2 E4B"}
o = []
p = lambda *a: o.append(" ".join(str(x) for x in a))
pc = lambda x: f"{x*100:.1f}"
ci = lambda c: f"[{c[0]*100:.1f}, {c[1]*100:.1f}]"
prob = lambda l: 1 / (1 + math.exp(-l))


def boot_auc(y, s, n=2000, seed=42):
    rng = np.random.default_rng(seed); pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]; v = []
    for _ in range(n):
        idx = np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))]; v.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(v, [2.5, 97.5])


for coh in COHS:
    p(f"\n# {coh}")
    for k in RF:
        d = ST[coh][k]; p(f"\n## {NM[k]}  AUC {d['scores']['auroc']:.3f} [{d['scores']['auroc_ci'][0]:.3f}, {d['scores']['auroc_ci'][1]:.3f}]"
                          f"  AUPRC {d['scores']['auprc']:.3f}  B1 AUC {d['scores_b1'].get('auroc', float('nan')):.3f}  min mass {d['min_yn_mass']:.4f}")
        p("free classes pos", d["free_4class_pos"], "neg", d["free_4class_neg"])
        p("qa classes pos", d["qa_class_pos"], "neg", d["qa_class_neg"])
        rows = [("Free-text report", d["free_report"], None), ("Direct answer", d["direct_qa"], None),
                ("Binary score, default", d["direct_yn_050"], 0.5)]
        for m, lab in [("spec_0.95", "95"), ("spec_0.90", "90"), ("spec_0.80", "80")]:
            mm = d["oof_overall"][m]; rows.append((f"Binary score, specificity {lab}% target", mm, mm["median_thr_prob"]))
        for lab, m, thr in rows:
            f1 = m.get("f1"); f1c = m.get("f1_ci")
            if f1 is None:
                tp, fp, fn = m["tp"], m["fp"], m["fn"]; f1 = 2 * tp / (2 * tp + fp + fn)
            thr_s = "—" if thr is None else (f"{thr:.3f}" if thr >= 0.01 else f"{thr:.2g}")
            p(f"| {lab} | {thr_s} | {pc(m['sens'])} ({m['tp']}/{m['tp']+m['fn']}) {ci(m['sens_ci'])} | {pc(m['spec'])} ({m['tn']}/{m['tn']+m['fp']}) {ci(m['spec_ci'])} | {pc(m['ppv'])} | {pc(m['npv'])} | {f1:.3f}" + (f" [{f1c[0]:.3f}, {f1c[1]:.3f}] |" if f1c else " |"))
        for m in ["spec_0.90", "spec_0.80"]:
            p(m, "median thr logit", d["oof_overall"][m]["median_thr_logit"], "prob", d["oof_overall"][m]["median_thr_prob"])
        r = d["oof_rescue"]
        for key, lab in [("direct_qa", "Direct answer"), ("oof_spec_0.95", "≤5"), ("oof_spec_0.90", "≤10"), ("yn_050", "p0.5")]:
            x = r[key]; c = x.get("rescue_rate_ci")
            p(f"rescue {lab}: {x['rescued_tp']}/{x['n_missed']} ({pc(x['rescue_rate'])})" + (f" {ci(c)}" if c else "") +
              f" also-not-in-QA {x.get('rescued_logit_only')} extra {x['extra_alerts_per_100']:.1f} ({x['extra_fp']}/{x['n_neg_nonpos']})")
        p("discordance", json.dumps(d["discordance"]))
        for t, v in d["paired_tests"].items():
            s_, sp, f = v["sens_mcnemar"], v["spec_mcnemar"], v["delta_f1"]
            p(f"pair {t}: sens a0b1 {s_['a0_b1']} a1b0 {s_['a1_b0']} p={s_['p_value']:.3g} | spec a0b1 {sp['a0_b1']} a1b0 {sp['a1_b0']} | dF1 {f['delta_f1']:+.3f} [{f['ci'][0]:+.3f}, {f['ci'][1]:+.3f}] p={f['p_value']:.3g}")
        if True:
            for s, v in d["subtypes"].items():
                p(f"sub {s} n={v['n']}: free {pc(v['free'][1])} ({v['free'][0]}) qa {pc(v['qa'][1])} ({v['qa'][0]}) s90 {pc(v['oof_spec90'][1])} ({v['oof_spec90'][0]}) s80 {pc(v['oof_spec80'][1])} ({v['oof_spec80'][0]})")
            b = d["b2_to_b1"]
            if b:
                p(f"B1: n {b['n_b1']} pos {b['n_b1_pos']}; B2 n {b['n_b2']} pos {b['n_b2_pos']}; B1 free sens {pc(b['b1_free']['sens'])} spec {pc(b['b1_free']['spec'])} f1 {b['b1_free'].get('f1', float('nan')):.3f}")
                for t, v in b["transfers"].items():
                    m = v["b1_metrics"]
                    p(f"transfer {t}: sens {pc(m['sens'])} spec {pc(m['spec'])} f1 {m['f1']:.3f} rescue {v['b1_rescued_tp']}/{v['b1_n_missed']} ({pc(v['b1_rescue_rate'])}) extra {v['b1_extra_alerts_per_100']:.1f} ({v['b1_extra_fp']}/{v['b1_n_neg_nonpos']})")
    if True:
        dl = ST[coh]
        for t in ["delong_nv_vs_26b", "delong_nv_vs_e4b", "delong_26b_vs_e4b"]:
            p(t, f"p={dl[t]['p_value']:.3g}")

for EXC in ([False] if RSNA else [False, True]):
  p(f"\n# extra analyses ({'acute471' if EXC else 'all490'})")
  for k, f in RF.items():
    rs = S.load_cohort(B / f"results/{f}.jsonl", exclude_chronic=EXC)
    y = np.array([r["ground_truth"]["maj_ICH"] for r in rs]); d = np.array([r["_logit_diff"] for r in rs])
    fp = np.array([r["_free_pos"] for r in rs]); qp = np.array([r["_qa_pos"] for r in rs]); pr = np.array([r["_prob"] for r in rs])
    m = (fp == 0) & (qp == 0); a = roc_auc_score(y[m], d[m]); c = boot_auc(y[m], d[m])
    p(f"{NM[k]} both-text-negative AUC {a:.3f} [{c[0]:.3f}, {c[1]:.3f}] ({(y[m]==1).sum()} hem, {(y[m]==0).sum()} no); said Yes (p>=.5) among those hem: {((pr>=.5)&m&(y==1)).sum()}, no-hem: {((pr>=.5)&m&(y==0)).sum()}")
    p(f"   median log odds no-hem {np.median(d[y==0]):.2f}; unreported hem median {np.median(d[(y==1)&(fp==0)]):.2f}; reported hem median {np.median(d[(y==1)&(fp==1)]):.2f}")
    for name, pp in [("free", fp), ("direct", qp)]:
        se, sp = pp[y == 1].mean(), 1 - pp[y == 0].mean()
        t = np.quantile(d[y == 0], sp, method="higher"); ss, ssp = (d[y == 1] > t).mean(), (d[y == 0] <= t).mean()
        p(f"   matched spec {name}: text {pc(se)}/{pc(sp)} -> score {pc(ss)}/{pc(ssp)} ({(ss-se)*100:+.1f})")
(B / ("paper/tables/paper_numbers_rsna.md" if RSNA else "paper/tables/paper_numbers.md")).write_text("\n".join(o))
print("\n".join(o))
