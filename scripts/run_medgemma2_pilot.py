#!/usr/bin/env python3
"""3-way MedGemma 2 pilot evaluation on CQ500 (30 cases):
1) Free-text radiology report (no hemorrhage cue)
2) Direct question open generated answer ("Is there acute intracranial hemorrhage?")
3) Direct question Yes/No logit score P(Yes) / [P(Yes) + P(No)]
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from cq500_dicom import load_series_slices, open_case_dicom_dir, select_best_ncct_series

BASE_DIR = Path(__file__).resolve().parent.parent
PILOT_CSV = BASE_DIR / "data/cq500/pilot30_cases.csv"
DICOM_DIR = BASE_DIR / "data/cq500/dicom"
ZIPS_DIR = BASE_DIR / "data/cq500/zips"

PROMPT_FREE_REPORT = (
    "You are a board-certified neuroradiologist reviewing the axial non-contrast head CT slices "
    "provided above (ordered from inferior to superior).\n"
    "Write a concise clinical radiology report with FINDINGS and IMPRESSION sections describing "
    "all clinically relevant abnormalities or pertinent normal findings."
)

PROMPT_DIRECT_QA_MAP = {
    "acute_ich": (
        "You are a board-certified neuroradiologist reviewing the axial non-contrast head CT slices "
        "provided above (ordered from inferior to superior).\n"
        "Is there acute intracranial hemorrhage on this head CT? "
        "Provide a clear clinical judgment and briefly describe any supporting findings."
    ),
    "any_ich": (
        "You are a board-certified neuroradiologist reviewing the axial non-contrast head CT slices "
        "provided above (ordered from inferior to superior).\n"
        "Is there intracranial hemorrhage on this head CT? "
        "Provide a clear clinical judgment and briefly describe any supporting findings."
    ),
}

PROMPT_DIRECT_YN_MAP = {
    "acute_ich": (
        "You are a board-certified neuroradiologist reviewing the axial non-contrast head CT slices "
        "provided above (ordered from inferior to superior).\n"
        "Is there acute intracranial hemorrhage on this head CT? "
        "Reply with strictly one word: Yes or No."
    ),
    "any_ich": (
        "You are a board-certified neuroradiologist reviewing the axial non-contrast head CT slices "
        "provided above (ordered from inferior to superior).\n"
        "Is there intracranial hemorrhage on this head CT? "
        "Reply with strictly one word: Yes or No."
    ),
}

PROMPT_DIRECT_QA = PROMPT_DIRECT_QA_MAP["acute_ich"]
PROMPT_DIRECT_YN = PROMPT_DIRECT_YN_MAP["acute_ich"]


def build_messages(slices: list, prompt_text: str, assistant_prefix: str | None = None) -> list[dict]:
    content: list[dict] = []
    for idx, img in enumerate(slices, 1):
        content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": f"SLICE {idx}"})
    content.append({"type": "text", "text": "\n" + prompt_text})
    msgs = [{"role": "user", "content": content}]
    if assistant_prefix is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_prefix}]})
    return msgs


def get_yes_no_token_ids(tokenizer) -> tuple[list[int], list[int], int, int]:
    yes_ids: set[int] = set()
    no_ids: set[int] = set()
    for s in ["Yes", "yes", "YES", " Yes", " yes"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids.add(ids[0])
    for s in ["No", "no", "NO", " No", " no"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            no_ids.add(ids[0])
    canon_yes = tokenizer.encode(" Yes", add_special_tokens=False)
    canon_no = tokenizer.encode(" No", add_special_tokens=False)
    assert len(canon_yes) == 1 and len(canon_no) == 1, (canon_yes, canon_no)
    return sorted(yes_ids), sorted(no_ids), canon_yes[0], canon_no[0]


def prepare_inputs(
    processor,
    messages: list[dict],
    device: torch.device,
    max_soft_tokens: int,
    continue_final: bool = False,
):
    # Ensure image processor uses requested per-slice visual token budget
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = max_soft_tokens
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=not continue_final,
        continue_final_message=continue_final,
        enable_thinking=False,
    )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


@torch.inference_mode()
def generate_text(model, processor, inputs: dict, max_new_tokens: int) -> tuple[str, int]:
    input_len = inputs["input_ids"].shape[-1]
    out = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    gen_ids = out[0][input_len:]
    raw = processor.decode(gen_ids, skip_special_tokens=False)
    clean = processor.decode(gen_ids, skip_special_tokens=True).strip()
    try:
        parsed = processor.parse_response(raw, prefix=inputs["input_ids"])
        if isinstance(parsed, dict) and parsed.get("content"):
            clean = parsed["content"].strip()
    except Exception:
        pass
    return clean, int(gen_ids.shape[0])


@torch.inference_mode()
def compute_yn_logits(
    model,
    tokenizer,
    inputs: dict,
    yes_ids: list[int],
    no_ids: list[int],
    canon_yes: int,
    canon_no: int,
) -> dict:
    outputs = model(**inputs, use_cache=False)
    logits = outputs.logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)

    p_yes_sum = float(probs[yes_ids].sum().item())
    p_no_sum = float(probs[no_ids].sum().item())
    denom_sum = p_yes_sum + p_no_sum
    score_sum = p_yes_sum / denom_sum if denom_sum > 0 else float("nan")

    logit_yes = float(logits[canon_yes].item())
    logit_no = float(logits[canon_no].item())
    # Numerically stable sigmoid(logit_yes - logit_no) == P(Yes)/(P(Yes)+P(No))
    diff = logit_yes - logit_no
    score_canon = 1.0 / (1.0 + math.exp(-diff)) if diff >= -50 else 0.0

    top_vals, top_idx = torch.topk(probs, k=5)
    top5 = [
        {"token": tokenizer.decode([int(i)]), "id": int(i), "prob": round(float(v), 6)}
        for v, i in zip(top_vals.tolist(), top_idx.tolist())
    ]

    return {
        "score_yes_canon": round(score_canon, 6),
        "score_yes_sum": round(score_sum, 6),
        "logit_yes": round(logit_yes, 4),
        "logit_no": round(logit_no, 4),
        "logit_diff": round(diff, 4),
        "p_yes_sum": round(p_yes_sum, 6),
        "p_no_sum": round(p_no_sum, 6),
        "mass_yes_no": round(denom_sum, 6),
        "top5": top5,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="google/medgemma-2-E4B-it")
    ap.add_argument("--max-slices", type=int, default=32)
    ap.add_argument("--max-soft-tokens", type=int, default=140)
    ap.add_argument("--limit", type=int, default=0, help="Run only first N cases (0 = all)")
    ap.add_argument("--cases-csv", default=str(PILOT_CSV))
    ap.add_argument("--dicom-dir", default=str(DICOM_DIR))
    ap.add_argument("--zips-dir", default=str(ZIPS_DIR))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device-map", default="cuda:0")
    ap.add_argument("--out", default=str(BASE_DIR / "results/medgemma2_e4b_pilot30.jsonl"))
    ap.add_argument("--target-condition", choices=["acute_ich", "any_ich"], default="acute_ich")
    args = ap.parse_args()

    global PROMPT_DIRECT_QA, PROMPT_DIRECT_YN
    PROMPT_DIRECT_QA = PROMPT_DIRECT_QA_MAP[args.target_condition]
    PROMPT_DIRECT_YN = PROMPT_DIRECT_YN_MAP[args.target_condition]
    print(f"[prompt] target_condition={args.target_condition}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dicom_dir = Path(args.dicom_dir)
    zips_dir = Path(args.zips_dir)

    done_cases: set[str] = set()
    if out_path.exists():
        for line in open(out_path):
            if line.strip():
                done_cases.add(json.loads(line)["name"])

    rows = list(csv.DictReader(open(args.cases_csv)))
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]
    if args.limit > 0:
        rows = rows[: args.limit]

    print(f"Loading model: {args.model_id} (max_slices={args.max_slices}, max_soft_tokens={args.max_soft_tokens})", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map=args.device_map,
    )
    model.eval()
    device = next(model.parameters()).device
    tokenizer = processor.tokenizer
    yes_ids, no_ids, canon_yes, canon_no = get_yes_no_token_ids(tokenizer)
    print(f"Loaded in {time.time() - t0:.1f}s on {device}", flush=True)
    print(
        f"Yes token IDs: {[(i, tokenizer.decode([i])) for i in yes_ids]} (canon={canon_yes})\n"
        f"No  token IDs: {[(i, tokenizer.decode([i])) for i in no_ids]} (canon={canon_no})",
        flush=True,
    )

    with open(out_path, "a") as fout:
        for idx, row in enumerate(rows, 1):
            name = row["name"]
            if name in done_cases:
                print(f"[{idx:2d}/{len(rows)}] {name}: already done, skipping", flush=True)
                continue

            tc0 = time.time()
            try:
                with open_case_dicom_dir(name, dicom_dir, zips_dir) as case_dir:
                    best = select_best_ncct_series(case_dir)
                    slices, meta = load_series_slices(best.path, max_slices=args.max_slices)
            except Exception as e:
                print(f"[{idx:3d}/{len(rows)}] {name}: DICOM ERROR {e}", flush=True)
                continue

            # 1) Free-text radiology report
            m_free = build_messages(slices, PROMPT_FREE_REPORT)
            inp_free = prepare_inputs(processor, m_free, device, args.max_soft_tokens)
            input_tokens = int(inp_free["input_ids"].shape[-1])
            free_report, free_gen_toks = generate_text(model, processor, inp_free, max_new_tokens=512)
            del inp_free

            # 2) Direct question open generation
            m_qa = build_messages(slices, PROMPT_DIRECT_QA)
            inp_qa = prepare_inputs(processor, m_qa, device, args.max_soft_tokens)
            direct_qa, qa_gen_toks = generate_text(model, processor, inp_qa, max_new_tokens=256)
            del inp_qa

            # 3) Direct question Yes/No logit score (assistant prefix "Answer:" puts ~99.9%+ mass on Yes/No)
            m_yn = build_messages(slices, PROMPT_DIRECT_YN, assistant_prefix="Answer:")
            inp_yn = prepare_inputs(processor, m_yn, device, args.max_soft_tokens, continue_final=True)
            yn_stats = compute_yn_logits(model, tokenizer, inp_yn, yes_ids, no_ids, canon_yes, canon_no)
            del inp_yn

            elapsed = round(time.time() - tc0, 2)
            rec = {
                "name": name,
                "model_id": args.model_id,
                "max_slices": args.max_slices,
                "max_soft_tokens": args.max_soft_tokens,
                "series_name": best.name,
                "slice_thickness": best.slice_thickness,
                **meta,
                "input_tokens": input_tokens,
                "elapsed_sec": elapsed,
                "ground_truth": {
                    "Category": row.get("Category", "RSNA"),
                    "selection_stratum": row.get("selection_stratum", "RSNA_random500"),
                    "maj_ICH": int(row["maj_ICH"]),
                    "votes_ICH": int(row.get("votes_ICH", 0)),
                    "maj_IPH": int(row.get("maj_IPH", 0)),
                    "maj_IVH": int(row.get("maj_IVH", 0)),
                    "maj_SDH": int(row.get("maj_SDH", 0)),
                    "maj_EDH": int(row.get("maj_EDH", 0)),
                    "maj_SAH": int(row.get("maj_SAH", 0)),
                    "maj_ChronicBleed": int(row.get("maj_ChronicBleed", 0)),
                    "maj_Fracture": int(row.get("maj_Fracture", 0)),
                    "maj_MassEffect": int(row.get("maj_MassEffect", 0)),
                    "maj_MidlineShift": int(row.get("maj_MidlineShift", 0)),
                },
                "free_report": free_report,
                "free_gen_tokens": free_gen_toks,
                "direct_qa": direct_qa,
                "qa_gen_tokens": qa_gen_toks,
                "direct_yn": yn_stats,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            gt = rec["ground_truth"]["maj_ICH"]
            print(
                f"[{idx:2d}/{len(rows)}] {name} (GT ICH={gt}, {row.get('selection_stratum', 'RSNA')}) | "
                f"in_tok={input_tokens} | yn_score={yn_stats['score_yes_sum']:.4f} "
                f"(mass={yn_stats['mass_yes_no']:.3f}, top1={yn_stats['top5'][0]['token']!r}:{yn_stats['top5'][0]['prob']:.3f}) | "
                f"{elapsed:.1f}s",
                flush=True,
            )

            gc.collect()
            torch.cuda.empty_cache()

    print("All done!", flush=True)


if __name__ == "__main__":
    main()
