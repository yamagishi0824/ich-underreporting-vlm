#!/usr/bin/env python3
"""Fig 4 cases (v4, n = 490 primary cohort). Illustrative examples of each failure, chosen by hand from the candidates below.
Previous pre-specified rule kept in select_fig4_cases_rule_bak.py. Original docstring:
 (any-hemorrhage question runs, primary cohort n = 471).
Candidates: acute hemorrhage called by all three readers, with midline shift (clinically important, visible on one slice);
free-text report not positive; recovered by the binary score with the cross-validated threshold allowing <=10 additional
false-positive results per 100 (rescue mode spec_0.90, same folds as run_paper_stats).
Order: cases whose direct answer was not positive either (recovered by the score alone) first, then by score.
The first two per model are shown."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_paper_stats as S

B = Path(__file__).resolve().parents[1]
RFILE = {"neurovfm_llm": "neurovfm_llm_cq500_all491_anyich", "medgemma2_26b": "medgemma2_26b_cq500_all491_anyich",
         "medgemma2_e4b": "medgemma2_e4b_cq500_all491_anyich"}
SUBS = ["IPH", "IVH", "SDH", "EDH", "SAH", "ChronicBleed"]
PICK = {"neurovfm_llm": ["CQ500-CT-274", "CQ500-CT-461"], "medgemma2_26b": ["CQ500-CT-264", "CQ500-CT-297"],
        "medgemma2_e4b": ["CQ500-CT-86", "CQ500-CT-227"]}
out = {}
for k, f in RFILE.items():
    rs = S.load_cohort(B / f"results/{f}.jsonl", exclude_chronic=False)
    y = np.array([r["ground_truth"]["maj_ICH"] for r in rs]); d = np.array([r["_logit_diff"] for r in rs])
    fp = np.array([r["_free_pos"] for r in rs]); cats = np.array([r["ground_truth"]["Category"] for r in rs])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(rs)), [f"{a}_{b}" for a, b in zip(y, cats)]))
    rec = np.zeros(len(rs), int); thr = np.zeros(len(rs))
    for tr, te in folds:
        t = S.fit_threshold(y[tr], d[tr], "spec_0.90", mask_tr=fp[tr] == 0); rec[te] = d[te] >= t; thr[te] = t
    neg = d[y == 0]
    qp = np.array([r["_qa_pos"] for r in rs])
    g = lambda i: rs[i]["ground_truth"]
    cand = [i for i in np.argsort(-d) if y[i] == 1 and fp[i] == 0 and rec[i] == 1
            and g(i)["votes_ICH"] == 3]
    cand = [i for i in cand if qp[i] == 0] + [i for i in cand if qp[i] == 1]  # recovered by the score alone first
    def subs(i): return [s for s in SUBS if g(i).get(f"maj_{s}", 0)]
    nm = [rs[i]["name"] for i in range(len(rs))]
    assert all(nm.index(c) in cand for c in PICK[k]), k
    out[k] = []
    for i in [nm.index(c) for c in PICK[k]]:
        r = rs[i]
        out[k].append(dict(name=r["name"], subtypes=subs(i), votes=r["ground_truth"]["votes_ICH"],
                           midline=r["ground_truth"].get("maj_MidlineShift", 0), score=float(d[i]),
                           p_yes=float(r["_prob"]), pct_above_neg=float((neg < d[i]).mean() * 100), thr=float(thr[i]),
                           free_cls=r["_free_cls"], qa_cls=r["_qa_cls"], n_cand=len(cand)))
        print(k, out[k][-1])
json.dump(out, open(B / "paper/tables/fig4_cases.json", "w"), indent=1)
