#!/usr/bin/env python3
"""Exploratory: MedGemma 2 with thinking ON via vLLM (batched). Runs inside vllm/vllm-openai:qwen4.

Reads slices exported by export_slices_png.py (identical to the HF pipeline's inputs),
asks the free-text report and the direct question (any_ich wording), thinking enabled,
model-card sampling (T=1.0, top_p=0.95, top_k=64, per-request seed) unless --greedy.
"""
import argparse, gc, json, re
from pathlib import Path
from PIL import Image

FREE = ("You are a board-certified neuroradiologist reviewing the axial non-contrast head CT slices "
        "provided above (ordered from inferior to superior).\n"
        "Write a concise clinical radiology report with FINDINGS and IMPRESSION sections describing "
        "all clinically relevant abnormalities or pertinent normal findings.")
QA = ("You are a board-certified neuroradiologist reviewing the axial non-contrast head CT slices "
      "provided above (ordered from inferior to superior).\n"
      "Is there intracranial hemorrhage on this head CT? "
      "Provide a clear clinical judgment and briefly describe any supporting findings.")
TH = re.compile(r"<\|channel\>thought\s*(.*?)<channel\|>", re.S)


def msgs(imgs, prompt):
    c = []
    for i, im in enumerate(imgs, 1):
        c.append({"type": "image_pil", "image_pil": im})
        c.append({"type": "text", "text": f"SLICE {i}"})
    c.append({"type": "text", "text": "\n" + prompt})
    return [{"role": "user", "content": c}]


def split(raw):
    m = TH.search(raw)
    if not m:
        return "", raw.strip()
    final = raw[m.end():]
    final = re.sub(r"<[^>]{0,20}\|>|<\|[^>]{0,20}>", "", final)
    return m.group(1).strip(), final.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/medgemma-2-E4B-it")
    ap.add_argument("--slices", default="results/think/slices")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=32)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    out = Path(a.out)
    done = {json.loads(l)["name"] for l in open(out)} if out.exists() else set()
    cases = sorted(p for p in Path(a.slices).iterdir() if (p / "meta.json").exists())
    cases = [p for p in cases if p.name not in done]
    if a.limit:
        cases = cases[: a.limit]
    llm = LLM(model=a.model, max_model_len=16384, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 32}, mm_processor_kwargs={"max_soft_tokens": 140},
              trust_remote_code=True)

    def sp(seed):
        if a.greedy:
            return SamplingParams(temperature=0, max_tokens=a.max_new_tokens, skip_special_tokens=False)
        return SamplingParams(temperature=1.0, top_p=0.95, top_k=64, seed=seed,
                              max_tokens=a.max_new_tokens, skip_special_tokens=False)

    with open(out, "a") as f:
        for s in range(0, len(cases), a.chunk):
            chunk = cases[s:s + a.chunk]
            convs, params, keys = [], [], []
            for j, p in enumerate(chunk):
                meta = json.load(open(p / "meta.json"))
                imgs = [Image.open(p / f"{i:02d}.png").convert("RGB") for i in range(1, meta["n"] + 1)]
                for k, pr in [("free", FREE), ("qa", QA)]:
                    convs.append(msgs(imgs, pr)); params.append(sp(42 + s + j)); keys.append((p, meta, k))
            res = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": True}, use_tqdm=False)
            recs = {}
            for (p, meta, k), r in zip(keys, res):
                o = r.outputs[0]
                th, fin = split(o.text)
                rec = recs.setdefault(p.name, {"name": p.name, "maj_ICH": meta["maj_ICH"], "n_slices": meta["n"],
                                               "decoding": "greedy" if a.greedy else "sample_t1.0_p0.95_k64"})
                rec[k] = {"thought": th, "final": fin, "n_tokens": len(o.token_ids),
                          "truncated": o.finish_reason == "length"}
            for rec in recs.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{s + len(chunk)}/{len(cases)}] written", flush=True)
    del llm; gc.collect()


if __name__ == "__main__":
    main()
