#!/usr/bin/env python3
"""RSNA ICH external set (v2): series built from our own DICOM header table (data/rsna_meta).
Quality filter -> one study per patient (earliest study UID order) -> simple random sample of 500 (seed 20261209).
Writes data/rsna_ich_500_v2/{cases.csv,slices.csv,summary.json} and extracts the DICOMs from the local zip."""
import json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
META, OUT = R / "data/rsna_meta", R / "data/rsna_ich_500_v2"
ZIP = R / "data/rsna_ich/rsna-intracranial-hemorrhage-detection.zip"
N, SEED = 500, 20261209
OUT.mkdir(parents=True, exist_ok=True)

se = pd.read_csv(META / "rsna_series_table.csv")
q = (se.gap_flag == 0) & (se.n_dup_pos == 0) & (se.n_iop == 1) & se.z_span.between(100, 250)
pool = se[q].sort_values(["patient_id", "study_uid"]).groupby("patient_id").head(1)
samp = pool.sample(n=N, random_state=SEED).reset_index(drop=True)
mp = {"maj_ICH": "pos_any", "maj_EDH": "pos_epidural", "maj_IPH": "pos_intraparenchymal",
      "maj_IVH": "pos_intraventricular", "maj_SAH": "pos_subarachnoid", "maj_SDH": "pos_subdural"}
cases = pd.DataFrame({"name": [f"RSNA-{i+1:03d}_{s}" for i, s in enumerate(samp.series_uid)],
                      "patient_id": samp.patient_id, "study_uid": samp.study_uid, "series_uid": samp.series_uid,
                      "n_slices": samp.n_slices, "z_span_mm": samp.z_span.round(1), "dz_median": samp.dz_median.round(2),
                      **{k: samp[v] for k, v in mp.items()}, "n_pos_slices_any": samp.n_pos_any,
                      "Category": "RSNA", "selection_stratum": "RSNA_random500_v2"})
cases.to_csv(OUT / "cases.csv", index=False)

sl = pd.read_csv(META / "rsna_slice_headers.csv.gz", usecols=["sop_id", "series_uid", "pos_normal"])
sl = sl[sl.series_uid.isin(set(cases.series_uid))].merge(cases[["name", "series_uid"]], on="series_uid")
sl.sort_values(["name", "pos_normal"]).to_csv(OUT / "slices.csv", index=False)
summ = dict(pool_series=int(q.sum()), pool_patients=len(pool), pool_pos=int(pool.pos_any.sum()), seed=SEED,
            n=N, pos=int(cases.maj_ICH.sum()), slices=len(sl), subtypes={k: int(cases[k].sum()) for k in mp})
json.dump(summ, open(OUT / "summary.json", "w"), indent=1); print(summ, flush=True)

dst = OUT / "dicom"; n = 0
with zipfile.ZipFile(ZIP) as z:
    for r in sl.itertuples():
        p = dst / r.name / f"{r.sop_id}.dcm"
        if p.exists() and p.stat().st_size > 4096: continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(z.read(f"rsna-intracranial-hemorrhage-detection/stage_2_train/{r.sop_id}.dcm")); n += 1
print("extracted", n)
