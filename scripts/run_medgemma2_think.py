#!/usr/bin/env python3
"""Exploratory: MedGemma 2 with thinking mode ON (free-text report + direct question).

Same inputs and prompts as run_medgemma2_pilot.py (any_ich wording), but
apply_chat_template(enable_thinking=True) and, by default, the model card's
recommended sampling (temperature 1.0, top_p 0.95, top_k 64). Thought and final
answer are stored separately. Not part of the main analysis.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

import run_medgemma2_pilot as base
from cq500_dicom import load_series_slices, open_case_dicom_dir, select_best_ncct_series

BASE_DIR = Path(__file__).resolve().parent.parent
THOUGHT_RE = re.compile(r"<\|channel\>thought\s*(.*?)<channel\|>", re.S)


def prep(processor, messages, device, max_soft_tokens):
    processor.image_processor.max_soft_tokens = max_soft_tokens
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, enable_thinking=True,
    )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


@torch.inference_mode()
def gen(model, processor, inputs, max_new_tokens, sample, seed):
    n_in = inputs["input_ids"].shape[-1]
    kw = dict(max_new_tokens=max_new_tokens)
    if sample:
        torch.manual_seed(seed)
        kw.update(do_sample=True, temperature=1.0, top_p=0.95, top_k=64)
    else:
        kw.update(do_sample=False)
    out = model.generate(**inputs, **kw)
    ids = out[0][n_in:]
    raw = processor.decode(ids, skip_special_tokens=False)
    m = THOUGHT_RE.search(raw)
    thought = m.group(1).strip() if m else ""
    final_raw = raw[m.end():] if m else raw
    final = processor.tokenizer.decode(processor.tokenizer(final_raw, add_special_tokens=False)["input_ids"],
                                       skip_special_tokens=True).strip()
    return {"raw": raw, "thought": thought, "final": final, "n_tokens": int(ids.shape[0]),
            "truncated": int(ids.shape[0]) >= max_new_tokens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="google/medgemma-2-E4B-it")
    ap.add_argument("--cases-csv", default=str(BASE_DIR / "data/cq500/all491_cases.csv"))
    ap.add_argument("--dicom-dir", default=str(BASE_DIR / "data/cq500/dicom"))
    ap.add_argument("--zips-dir", default=str(BASE_DIR / "data/cq500/zips"))
    ap.add_argument("--names", default="", help="optional file with one case name per line")
    ap.add_argument("--max-slices", type=int, default=32)
    ap.add_argument("--max-soft-tokens", type=int, default=140)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["name"] for l in open(out)} if out.exists() else set()
    rows = list(csv.DictReader(open(a.cases_csv)))
    if a.names:
        keep = [l.strip() for l in open(a.names) if l.strip()]
        by = {r["name"]: r for r in rows}; rows = [by[n] for n in keep if n in by]

    processor = AutoProcessor.from_pretrained(a.model_id)
    model = AutoModelForMultimodalLM.from_pretrained(a.model_id, dtype=torch.bfloat16, device_map="cuda:0").eval()
    dev = next(model.parameters()).device
    qa_prompt = base.PROMPT_DIRECT_QA_MAP["any_ich"]
    with open(out, "a") as f:
        for i, r in enumerate(rows, 1):
            if r["name"] in done:
                continue
            t0 = time.time()
            try:
                with open_case_dicom_dir(r["name"], Path(a.dicom_dir), Path(a.zips_dir)) as d:
                    s = select_best_ncct_series(d)
                    slices, meta = load_series_slices(s.path, max_slices=a.max_slices)
            except Exception as e:
                print(f"[{i}] {r['name']} DICOM ERROR {e}", flush=True); continue
            rec = {"name": r["name"], "maj_ICH": int(r["maj_ICH"]), "n_slices": len(slices),
                   "decoding": "greedy" if a.greedy else "sample_t1.0_p0.95_k64", "seed": a.seed}
            for key, prompt in [("free", base.PROMPT_FREE_REPORT), ("qa", qa_prompt)]:
                inp = prep(processor, base.build_messages(slices, prompt), dev, a.max_soft_tokens)
                rec[key] = gen(model, processor, inp, a.max_new_tokens, not a.greedy, a.seed)
                del inp
            rec["elapsed_sec"] = round(time.time() - t0, 1)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"[{i}/{len(rows)}] {r['name']} GT={r['maj_ICH']} free_tok={rec['free']['n_tokens']} "
                  f"qa_tok={rec['qa']['n_tokens']} {rec['elapsed_sec']}s", flush=True)
            gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
