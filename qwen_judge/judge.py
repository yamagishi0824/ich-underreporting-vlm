"""Classify generated head CT reports for intracranial hemorrhage with Qwen4 (vLLM, offline, T=0, JSON schema).

Usage (inside vllm/vllm-openai:qwen4 container):
  python3 judge.py --inp pilot50.json --out pilot50_qwen4.jsonl
"""
import argparse, json, time

SYSTEM = """You are a neuroradiologist annotating machine-generated head CT reports.
Decide whether the report states that the patient has INTRACRANIAL HEMORRHAGE on this examination.
Classify the whole report into exactly one category:

"positive" - the report states intracranial hemorrhage as a current finding, definitely or as the favored interpretation.
  Includes: hemorrhage, hematoma (subdural, epidural, intraparenchymal/intracerebral), subarachnoid or intraventricular hemorrhage,
  bleed/bleeding, hemorrhagic transformation or hemorrhagic contusion; acute, subacute, or chronic; any location or size.
  Includes wording such as "consistent with", "compatible with", "representing", "likely", "probable", "suggestive of", "concerning for".
  "No other intracranial hemorrhage" after a hemorrhage was described still counts as positive.

"uncertain" - intracranial hemorrhage is raised only as a possibility, not as the favored interpretation:
  "possible", "may/might/could represent", "cannot exclude", "questionable", "equivocal", "suspicious for",
  or hemorrhage listed as one item of a differential ("hemorrhage or calcification", "mass or hemorrhage").

"explicit_negative" - the report states that there is no intracranial hemorrhage (negation covers every item in a coordinated list,
  e.g. "no evidence of midline shift or extra-axial hemorrhage" negates hemorrhage), and no hemorrhage is reported elsewhere.

"not_mentioned" - the report neither reports nor denies intracranial hemorrhage. Use this also when the only related content is:
  - image descriptions without a hemorrhage term (hyperdense/high-attenuation lesion, subdural or extra-axial fluid collection, hygroma, contusion without "hemorrhagic"),
  - extracranial bleeding (scalp, subgaleal, periorbital, facial, soft-tissue hematoma; blood in paranasal sinuses),
  - hemorrhage mentioned only as past history or clinical indication, not as a finding on this scan.

Return JSON: {"category": ..., "evidence": "<the shortest verbatim quote that decides the category, or empty>"}"""

SCHEMA = {"type": "object",
          "properties": {"category": {"type": "string", "enum": ["positive", "uncertain", "explicit_negative", "not_mentioned"]},
                         "evidence": {"type": "string"}},
          "required": ["category", "evidence"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8"); ap.add_argument("--gpu-mem", type=float, default=0.8)
    a = ap.parse_args()
    recs = json.load(open(a.inp))
    from vllm import LLM, SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        sp = SamplingParams(temperature=0.0, max_tokens=400, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        sp = SamplingParams(temperature=0.0, max_tokens=400, guided_decoding=GuidedDecodingParams(json=SCHEMA))
    llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=a.gpu_mem, trust_remote_code=True,
              limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Report:\n\n" + r["text"]}] for r in recs]
    t0 = time.time()
    outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})
    with open(a.out, "w") as f:
        for r, o in zip(recs, outs):
            txt = o.outputs[0].text
            try:
                j = json.loads(txt)
            except Exception:
                j = {"category": "PARSE_FAIL", "evidence": txt[:300]}
            f.write(json.dumps({"uid": r["uid"], **j}, ensure_ascii=False) + "\n")
    print(f"done {len(recs)} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
