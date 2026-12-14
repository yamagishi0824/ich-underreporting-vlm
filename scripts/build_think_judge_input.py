"""Build Qwen judge input from a thinking-run jsonl (final text only; truncated outputs excluded)."""
import json, sys
sys.path.insert(0, "scripts")
from analyze_cq500_full import classify_free_report as cf, classify_direct_qa as cq
src, out, ds, model = sys.argv[1:5]
recs = []
for l in open(src):
    r = json.loads(l)
    for k, fn in [("free", cf), ("qa", cq)]:
        o = r[k]
        if o["truncated"] or not o["final"]: continue
        recs.append({"uid": f"{r['name']}|{k}", "ds": ds, "model": model, "gt": r["maj_ICH"], "rule": fn(o["final"]), "text": o["final"]})
json.dump(recs, open(out, "w"), ensure_ascii=False)
print(out, len(recs))
