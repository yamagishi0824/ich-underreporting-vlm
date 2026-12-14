"""Thinking-mode free-text reports (Qwen4 labels): Table 1/2 rows, Fig 3 points, and rescue of no-thinking misses."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from run_paper_stats import load_cohort, wilson_ci, bootstrap_metrics, exact_mcnemar
B = Path(__file__).resolve().parents[1]
MAIN = {"cq500": {"26b": "medgemma2_26b_cq500_all491_anyich", "e4b": "medgemma2_e4b_cq500_all491_anyich"},
        "rsna": {"26b": "medgemma2_26b_rsna500v2_anyich", "e4b": "medgemma2_e4b_rsna500v2_anyich"}}
QJ = {("cq500", "e4b"): "e4b_think", ("cq500", "26b"): "26b_think", ("rsna", "e4b"): "e4b_think_rsna", ("rsna", "26b"): "26b_think_rsna"}
out = {}
for ds in MAIN:
    for m in ("26b", "e4b"):
        R = load_cohort(B / f"results/{MAIN[ds][m]}.jsonl", exclude_chronic=False)
        lab = {j["uid"].split("|")[0]: j["category"] for j in map(json.loads, open(B / f"qwen_judge/{QJ[ds, m]}_qwen4.jsonl")) if j["uid"].endswith("|free")}
        G = {r["name"]: r for r in map(json.loads, open(B / f"results/think/{m}_think_sample_{ds}.jsonl"))}
        assert set(G) == {r["name"] for r in R}, (ds, m)
        y = np.array([r["ground_truth"]["maj_ICH"] for r in R]); nt = np.array([r["_free_pos"] for r in R])
        cls = [lab.get(r["name"], "not_mentioned") for r in R]
        t = np.array([c in ("positive", "uncertain") for c in cls], dtype=int)
        tp, fp = int(((t == 1) & (y == 1)).sum()), int(((t == 1) & (y == 0)).sum())
        fn, tn = int(((t == 0) & (y == 1)).sum()), int(((t == 0) & (y == 0)).sum())
        bm = bootstrap_metrics(y, pred=t)
        miss, negn = (y == 1) & (nt == 0), (y == 0) & (nt == 0)
        out[f"{ds}_{m}"] = dict(
            sens=tp / (tp + fn), sens_ci=wilson_ci(tp, tp + fn)[1:], tp=tp, P=tp + fn,
            spec=tn / (tn + fp), spec_ci=wilson_ci(tn, tn + fp)[1:], tn=tn, N=tn + fp,
            ppv=tp / (tp + fp), npv=tn / (tn + fn), f1=bm["f1"], f1_ci=bm["f1_ci"],
            miss_neg=sum(c == "explicit_negative" for c, yi, ti in zip(cls, y, t) if yi and not ti),
            truncated=sum(G[r["name"]]["free"]["truncated"] for r in R),
            nothink_misses=int(miss.sum()), rescued=int((miss & (t == 1)).sum()),
            extra_fp=int((negn & (t == 1)).sum()), nothink_neg=int(negn.sum()),
            also_not_qa=int((miss & (t == 1) & (np.array([r["_qa_pos"] for r in R]) == 0)).sum()),
            lost=int(((y == 1) & (nt == 1) & (t == 0)).sum()),
            mcnemar_hem=exact_mcnemar(nt[y == 1], t[y == 1]))
        print(ds, m, {k: v for k, v in out[f"{ds}_{m}"].items() if k not in ("mcnemar_hem",)}, out[f"{ds}_{m}"]["mcnemar_hem"])
json.dump(out, open(B / "paper/tables/stats_think.json", "w"), indent=1, default=float)
