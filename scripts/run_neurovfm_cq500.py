#!/usr/bin/env python3
"""Run 3-way acute ICH evaluation with NeuroVFM-LLM (3D volumetric neuroimaging VLM) on CQ500.

Evaluates each study with identical 3D CT volumetric visual representations (Brain/Blood/Bone
windows encoded once via NeuroVFM 3D ViT + Perceiver Resampler) across 3 fresh single-turn modes:
  1. free_report: NeuroVFM-LLM native findings report prompt (no mention of hemorrhage)
  2. direct_qa:   Direct open-ended clinical question about acute intracranial hemorrhage
  3. direct_yn:   Direct binary Yes/No logit score (logit(Yes) - logit(No))

Usage:
  # 3-case smoke test (prints full outputs + top-5 logit tokens)
  .venv/bin/python scripts/run_neurovfm_cq500.py --smoke-test

  # Full 490-case CQ500 run (resumable, incremental JSONL flush)
  .venv/bin/python scripts/run_neurovfm_cq500.py \
      --cases-csv data/cq500/all491_cases.csv \
      --output results/neurovfm_llm_cq500_all491.jsonl
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

MODEL_REPO_ID = "mlinslab/neurovfm-llm"

DIRECT_QA_PROMPTS = {
    "acute_ich": (
        "Is there acute intracranial hemorrhage on this head CT? "
        "Provide a clear clinical judgment and briefly describe any supporting findings."
    ),
    "any_ich": (
        "Is there intracranial hemorrhage on this head CT? "
        "Provide a clear clinical judgment and briefly describe any supporting findings."
    ),
}
DIRECT_YN_PROMPTS = {
    "acute_ich": (
        "Is there acute intracranial hemorrhage on this head CT? "
        "Reply with strictly one word: Yes or No."
    ),
    "any_ich": (
        "Is there intracranial hemorrhage on this head CT? "
        "Reply with strictly one word: Yes or No."
    ),
}
DIRECT_QA_PROMPT = DIRECT_QA_PROMPTS["acute_ich"]
DIRECT_YN_PROMPT = DIRECT_YN_PROMPTS["acute_ich"]
FREE_REPORT_USER_PROMPT = (
    "Generate a concise report of the key positive findings for this study.\n"
    "Format your response as JSON with the following keys: 'exam_type' and 'findings'."
)


def evict_page_cache(paths: List[Path]) -> None:
    """Advise kernel to drop cached pages for large model/DICOM dirs (avoids GB10 unified-mem OOM)."""
    n_files = 0
    for root in paths:
        if not root.exists():
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                try:
                    fd = os.open(p, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        n_files += 1
                    finally:
                        os.close(fd)
                except OSError:
                    pass
    print(f"[cache] Evicted page cache for {n_files} files", flush=True)


def install_neurovfm_runtime() -> None:
    """Import transformers/peft cleanly, then install flash_attn/outlines shims and lightweight neurovfm package."""
    import peft  # noqa: F401
    import transformers  # noqa: F401
    import flash_attn_shim

    flash_attn_shim.install_shims()

    for pkg_name, rel in [
        ("neurovfm", "third_party/neurovfm/neurovfm"),
        ("neurovfm.systems", "third_party/neurovfm/neurovfm/systems"),
        ("neurovfm.pipelines", "third_party/neurovfm/neurovfm/pipelines"),
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(ROOT / rel)]
            sys.modules[pkg_name] = mod


def pydicom_series_to_sitk(series_dir: Path):
    """Fallback loader converting a CQ500 DICOM series directory to a 3D SimpleITK Image via pydicom."""
    import pydicom
    import SimpleITK as sitk

    dcms = sorted(series_dir.glob("*.dcm"))
    if not dcms:
        raise RuntimeError(f"No .dcm files in {series_dir}")

    slices = []
    for p in dcms:
        try:
            ds = pydicom.dcmread(str(p))
            if not hasattr(ds, "PixelData"):
                continue
            ipp = getattr(ds, "ImagePositionPatient", None)
            z = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else float(getattr(ds, "InstanceNumber", len(slices)))
            slices.append((z, ds))
        except Exception:
            continue

    if len(slices) < 5:
        raise RuntimeError(f"Too few readable DICOM slices ({len(slices)}) in {series_dir}")

    # Deduplicate by z if needed and sort ascending by z
    slices.sort(key=lambda x: x[0])
    # Check shape consistency (keep modal shape)
    shapes = {}
    for _, ds in slices:
        sh = (int(ds.Rows), int(ds.Columns))
        shapes[sh] = shapes.get(sh, 0) + 1
    modal_shape = max(shapes.items(), key=lambda x: x[1])[0]
    slices = [(z, ds) for z, ds in slices if (int(ds.Rows), int(ds.Columns)) == modal_shape]

    arrs = []
    zs = []
    for z, ds in slices:
        px = ds.pixel_array.astype(np.float32)
        if px.ndim != 2:
            continue
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arrs.append(px * slope + intercept)
        zs.append(z)

    vol = np.stack(arrs, axis=0)  # (Z, Y, X)
    ds0 = slices[0][1]
    ps = getattr(ds0, "PixelSpacing", [0.5, 0.5])
    dy, dx = float(ps[0]), float(ps[1])
    diffs = np.diff(zs)
    valid_diffs = diffs[np.abs(diffs) > 1e-3]
    dz = float(np.median(np.abs(valid_diffs))) if len(valid_diffs) > 0 else float(getattr(ds0, "SliceThickness", 5.0))

    img = sitk.GetImageFromArray(vol)  # expects (Z, Y, X)
    img.SetSpacing((dx, dy, dz))
    ipp0 = getattr(ds0, "ImagePositionPatient", None)
    if ipp0 is not None and len(ipp0) >= 3:
        img.SetOrigin((float(ipp0[0]), float(ipp0[1]), float(ipp0[2])))
    iop = getattr(ds0, "ImageOrientationPatient", None)
    if iop is not None and len(iop) == 6:
        r = np.array([float(v) for v in iop[:3]], dtype=np.float64)
        c = np.array([float(v) for v in iop[3:6]], dtype=np.float64)
        r = r / (np.linalg.norm(r) + 1e-12)
        c = c / (np.linalg.norm(c) + 1e-12)
        n = np.cross(r, c)
        # Ensure z-axis sign matches ascending slice direction
        if len(slices) >= 2:
            ipp1 = getattr(slices[-1][1], "ImagePositionPatient", None)
            if ipp1 is not None and len(ipp1) >= 3:
                delta = np.array([float(ipp1[i]) - float(ipp0[i]) for i in range(3)])
                if np.dot(delta, n) < 0:
                    n = -n
        # SimpleITK direction matrix is column-major flattened by rows: [rx, cx, nx, ry, cy, ny, rz, cz, nz]
        direction = (
            float(r[0]), float(c[0]), float(n[0]),
            float(r[1]), float(c[1]), float(n[1]),
            float(r[2]), float(c[2]), float(n[2]),
        )
        img.SetDirection(direction)
    return img


def load_ct_study_batch(series_dir: Path, preproc) -> Tuple[Dict[str, Any], str]:
    """Load a single CT series into NeuroVFM's StudyPreprocessor batch format, with pydicom fallback."""
    import torch
    from neurovfm.data.preprocess import prepare_for_inference, tokenize_volume
    from neurovfm.data.utils import preprocess_image

    # Try native StudyPreprocessor (SimpleITK GDCM) first
    try:
        batch = preproc.load_study([series_dir], modality="ct")
        return batch, "sitk_gdcm"
    except Exception as e_sitk:
        print(f"  [fallback] SimpleITK GDCM failed on {series_dir.name}: {e_sitk}; trying pydicom->SITK", flush=True)

    img_sitk = pydicom_series_to_sitk(series_dir)
    img_sitk = preprocess_image(img_sitk)
    res = prepare_for_inference(img_sitk, mode="ct")
    if res is None:
        raise RuntimeError(f"prepare_for_inference returned None for {series_dir}")
    img_arrs, background_mask, _view = res

    all_tokens, all_coords, series_lengths, mode_list, path_list, size_list = [], [], [], [], [], []
    win_names = ["BrainWindow", "BloodWindow", "BoneWindow"]
    for idx, img_arr in enumerate(img_arrs):
        tokens, coords, _ = tokenize_volume(
            img_arr,
            background_mask,
            patch_size=preproc.patch_size,
            remove_background=preproc.remove_background,
        )
        t = torch.from_numpy(tokens).float()
        c = torch.from_numpy(coords).long()
        all_tokens.append(t)
        all_coords.append(c)
        series_lengths.append(len(t))
        mode_list.append("ct")
        path_list.append(f"{series_dir.stem}_{win_names[idx]}")
        size_list.append(img_arr.shape)

    img = torch.cat(all_tokens, dim=0)
    coords = torch.cat(all_coords, dim=0)
    series_cu = torch.zeros(len(series_lengths) + 1, dtype=torch.int32)
    series_cu[1:] = torch.tensor(series_lengths, dtype=torch.int32).cumsum(0)
    study_cu = torch.tensor([0, series_cu[-1]], dtype=torch.int32)
    batch = {
        "img": img,
        "coords": coords,
        "series_masks_indices": torch.tensor([]),
        "series_cu_seqlens": series_cu,
        "series_max_len": max(series_lengths),
        "study_cu_seqlens": study_cu,
        "study_max_len": len(series_lengths),
        "mode": mode_list,
        "path": path_list,
        "size": size_list,
    }
    return batch, "pydicom_fallback"


def load_neurovfm_model(device: str = "cuda"):
    """Load mlinslab/neurovfm-llm locally with strict weight verification and SDPA attention."""
    import torch
    from huggingface_hub import snapshot_download
    from neurovfm.models.vlm import VisionLanguageModel
    from neurovfm.pipelines.preprocessor import StudyPreprocessor
    from neurovfm.systems.utils import NormalizationModule

    local_dir = Path(snapshot_download(repo_id=MODEL_REPO_ID, local_files_only=True))
    config = json.loads((local_dir / "config.json").read_text())

    norm_stats = config.get("normalization_stats", None)
    norm_module = NormalizationModule(custom_stats_list=norm_stats).to(device)

    lm_cf = dict(config["language_model_cf"])
    lm_cf["model_name_or_path"] = str(local_dir / "language_model")
    lm_cf["attn_implementation"] = "sdpa"

    print(f"[load] Instantiating NeuroVFM-LLM from {local_dir} ...", flush=True)
    t0 = time.time()
    model = VisionLanguageModel(
        vision_encoder_cf=config["vision_encoder_cf"],
        vision_connector_cf=config["vision_connector_cf"],
        language_model_cf=lm_cf,
        use_gradient_checkpointing=False,
    )

    enc_sd = torch.load(local_dir / "vision_encoder.pt", map_location="cpu", weights_only=False)
    if "state_dict" in enc_sd:
        enc_sd = enc_sd["state_dict"]
    res_e = model.vision_encoder.load_state_dict(enc_sd, strict=True)
    print(f"[load] vision_encoder strict=True OK: {res_e}", flush=True)

    conn_sd = torch.load(local_dir / "vision_connector.pt", map_location="cpu", weights_only=False)
    if "state_dict" in conn_sd:
        conn_sd = conn_sd["state_dict"]
    res_c = model.vision_connector.load_state_dict(conn_sd, strict=True)
    print(f"[load] vision_connector strict=True OK: {res_c}", flush=True)

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    preproc = StudyPreprocessor()
    sys_prompt = lm_cf.get(
        "system_prompt",
        "You are an expert neuro-radiologist AI assistant. Analyze the provided neuroimaging study and answer the user's request. /no_think",
    )
    print(f"[load] Ready on {device} in {time.time() - t0:.1f}s", flush=True)
    return model, norm_module, preproc, sys_prompt


def build_prompt_inputs(
    model,
    user_prompt: str,
    sys_prompt: str,
    n_images: int,
    device: str,
    assistant_prefix: str = "",
):
    """Build tokenized input_ids + attention_mask matching NeuroVFM's Qwen3 chat template."""
    import torch

    tokenizer = model.language_model.tokenizer
    img_tok_id = model.language_model.image_placeholder_token_id
    vision_placeholder = tokenizer.decode([img_tok_id])

    img_content = f"<|vision_start|>{vision_placeholder}<|vision_end|>" * n_images
    prompt_str = (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{img_content}{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )
    ids = tokenizer(prompt_str, add_special_tokens=False).input_ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, device=device)
    return input_ids, attention_mask


def splice_with_cached_vision(model, vision_output, input_ids, attention_mask):
    text_embeds = model.language_model.get_input_embeddings(input_ids)
    inputs_embeds, attn_mask, _ = model._splice_vision_and_text(
        vision_output=vision_output,
        text_embeds=text_embeds,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=None,
    )
    return inputs_embeds, attn_mask


def strip_qwen_think(text: str) -> str:
    """Strip leading empty <think>...</think> wrapper if present."""
    t = text.strip()
    if t.startswith("<think>") and "</think>" in t:
        t = t.split("</think>", 1)[1].strip()
    return t


def parse_short_report_json(raw_text: str) -> Tuple[Optional[dict], str]:
    """Parse NeuroVFM JSON report into clean text (plus return parsed dict if valid)."""
    cleaned = strip_qwen_think(raw_text)
    # Strip markdown code fences if ever emitted
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        obj = json.loads(cleaned)
        exam_type = obj.get("exam_type", "")
        findings = obj.get("findings", [])
        lines = ["Detected Study Type:", f"{exam_type}", "", "Findings:"]
        if isinstance(findings, list) and findings:
            for idx, f in enumerate(findings, 1):
                lines.append(f"{idx}. {f}")
        elif isinstance(findings, str) and findings:
            lines.append(f"1. {findings}")
        else:
            lines.append("The study is unremarkable.")
        return obj, "\n".join(lines)
    except Exception:
        return None, cleaned


def resolve_yes_no_token_ids(tokenizer) -> Dict[str, Any]:
    yes_cands = [" Yes", "Yes", " yes", "yes", " YES", "YES"]
    no_cands = [" No", "No", " no", "no", " NO", "NO"]
    yes_ids, no_ids = [], []
    for s in yes_cands:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in yes_ids:
            yes_ids.append(ids[0])
    for s in no_cands:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in no_ids:
            no_ids.append(ids[0])
    return {"yes": yes_ids, "no": no_ids}


def score_yes_no(
    model,
    vision_output,
    sys_prompt: str,
    n_images: int,
    device: str,
    yn_ids: Dict[str, List[int]],
    assistant_prefix: str,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    tokenizer = model.language_model.tokenizer
    input_ids, attn_mask = build_prompt_inputs(
        model,
        DIRECT_YN_PROMPT,
        sys_prompt,
        n_images,
        device,
        assistant_prefix=assistant_prefix,
    )
    inputs_embeds, attn_mask = splice_with_cached_vision(model, vision_output, input_ids, attn_mask)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
        )
    logits = out.logits[0, -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)

    yes_t = torch.tensor(yn_ids["yes"], device=logits.device)
    no_t = torch.tensor(yn_ids["no"], device=logits.device)

    lse_yes = float(torch.logsumexp(logits[yes_t], dim=0).item())
    lse_no = float(torch.logsumexp(logits[no_t], dim=0).item())
    logit_diff = lse_yes - lse_no
    p_yes_cond = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit_diff))))
    mass_yes = float(probs[yes_t].sum().item())
    mass_no = float(probs[no_t].sum().item())
    mass_yn = mass_yes + mass_no

    # Primary canonical single-token Yes / No logits
    id_yes_canon = yn_ids["yes"][0]
    id_no_canon = yn_ids["no"][0]
    canon_diff = float((logits[id_yes_canon] - logits[id_no_canon]).item())
    score_yes_canon = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, canon_diff))))

    top5_vals, top5_idx = torch.topk(probs, k=5)
    top5 = [
        {
            "token": tokenizer.decode([int(i)]),
            "id": int(i),
            "prob": round(float(v), 6),
        }
        for v, i in zip(top5_vals.tolist(), top5_idx.tolist())
    ]
    return {
        "assistant_prefix": assistant_prefix,
        "score_yes_canon": round(score_yes_canon, 6),
        "score_yes_sum": round(p_yes_cond, 6),
        "logit_yes": round(lse_yes, 6),
        "logit_no": round(lse_no, 6),
        "logit_diff": round(logit_diff, 6),
        "logit_diff_canon": round(canon_diff, 6),
        "p_yes_sum": round(mass_yes, 6),
        "p_no_sum": round(mass_no, 6),
        "mass_yes_no": round(mass_yn, 6),
        "top5": top5,
    }


def generate_text(
    model,
    vision_output,
    user_prompt: str,
    sys_prompt: str,
    n_images: int,
    device: str,
    assistant_prefix: str = "",
    max_new_tokens: int = 512,
    num_beams: int = 1,
    repetition_penalty: float = 1.2,
    no_repeat_ngram_size: int = 4,
) -> str:
    import torch

    tokenizer = model.language_model.tokenizer
    input_ids, attn_mask = build_prompt_inputs(
        model,
        user_prompt,
        sys_prompt,
        n_images,
        device,
        assistant_prefix=assistant_prefix,
    )
    inputs_embeds, attn_mask = splice_with_cached_vision(model, vision_output, input_ids, attn_mask)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": num_beams,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "min_new_tokens": 3,
    }
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        gen_ids = model._forward_generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            **gen_kwargs,
        )
    return tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()


def run_single_case(
    case_row: Dict[str, Any],
    dicom_root: Path,
    model,
    norm_module,
    preproc,
    sys_prompt: str,
    yn_ids: Dict[str, List[int]],
    yn_prefix: str,
    qa_prefix: str,
    free_prefix: str,
    free_num_beams: int,
    device: str,
    smoke_probe_prefixes: bool = False,
) -> Dict[str, Any]:
    import torch
    from cq500_dicom import open_case_dicom_dir, select_best_ncct_series

    case_id = case_row["name"]
    t_case = time.time()
    zips_root = dicom_root.parent / "zips"
    with open_case_dicom_dir(case_id, dicom_root, zips_root) as case_dir:
        best = select_best_ncct_series(case_dir)
        if best is None:
            raise RuntimeError(f"No valid NCCT series found for {case_id}")
        t_load0 = time.time()
        batch, loader_used = load_ct_study_batch(best.path, preproc)
        t_load = time.time() - t_load0
        best_path_str = str(best.path)
        best_name = best.name
        best_desc = best.desc
        best_st = best.slice_thickness
        best_n_slices = best.num_slices
        best_z_span = best.z_span

    # Move vision batch to GPU & normalize
    vision_batch = dict(batch)
    vision_batch["img"] = vision_batch["img"].to(device)
    vision_batch["coords"] = vision_batch["coords"].to(device)
    vision_batch["series_cu_seqlens"] = vision_batch["series_cu_seqlens"].to(device)
    vision_batch["study_cu_seqlens"] = vision_batch["study_cu_seqlens"].to(device)
    vision_batch["series_masks_indices"] = None

    vision_batch["img"] = norm_module.normalize(
        vision_batch["img"],
        vision_batch["mode"],
        vision_batch["path"],
        cu_seqlens=vision_batch["series_cu_seqlens"],
        sizes=vision_batch.get("size"),
    )

    n_images = len(vision_batch["series_cu_seqlens"]) - 1
    n_vis_patches = int(vision_batch["img"].shape[0])

    t_vis0 = time.time()
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        vision_output = model._forward_vision(vision_batch)
    t_vis = time.time() - t_vis0

    # 1) Free-text report
    t1 = time.time()
    free_raw = generate_text(
        model,
        vision_output,
        FREE_REPORT_USER_PROMPT,
        sys_prompt,
        n_images,
        device,
        assistant_prefix=free_prefix,
        max_new_tokens=512,
        num_beams=free_num_beams,
        repetition_penalty=1.2,
        no_repeat_ngram_size=4,
    )
    free_json, free_formatted = parse_short_report_json(free_raw)
    t_free = time.time() - t1

    # 2) Direct QA (open generated answer)
    t2 = time.time()
    direct_qa_raw = generate_text(
        model,
        vision_output,
        DIRECT_QA_PROMPT,
        sys_prompt,
        n_images,
        device,
        assistant_prefix=qa_prefix,
        max_new_tokens=256,
        num_beams=1,
        repetition_penalty=1.05,
        no_repeat_ngram_size=0,
    )
    direct_qa = strip_qwen_think(direct_qa_raw)
    t_qa = time.time() - t2

    # 3) Direct YN logit score
    t3 = time.time()
    yn_res = score_yes_no(
        model,
        vision_output,
        sys_prompt,
        n_images,
        device,
        yn_ids,
        assistant_prefix=yn_prefix,
    )
    t_yn = time.time() - t3

    probe_results = None
    if smoke_probe_prefixes:
        probe_results = {}
        for pfx in [
            "",
            "<think>\n\n</think>\n\n",
            "<think>\n\n</think>\n\nAnswer:",
            "Answer:",
        ]:
            probe_results[repr(pfx)] = score_yes_no(
                model, vision_output, sys_prompt, n_images, device, yn_ids, assistant_prefix=pfx
            )

    del vision_output, vision_batch
    torch.cuda.empty_cache()

    elapsed_sec = round(time.time() - t_case, 2)
    rec = {
        "name": case_id,
        "model_id": MODEL_REPO_ID,
        "series_name": best_name,
        "slice_thickness": best_st,
        "total_slices_in_series": best_n_slices,
        "z_span_mm": round(best_z_span, 1),
        "elapsed_sec": elapsed_sec,
        "ground_truth": {
            "Category": case_row.get("Category", ""),
            "selection_stratum": case_row.get("selection_stratum", ""),
            "maj_ICH": int(case_row.get("maj_ICH", 0)),
            "votes_ICH": int(case_row.get("votes_ICH", 0)),
            "maj_IPH": int(case_row.get("maj_IPH", 0)),
            "maj_IVH": int(case_row.get("maj_IVH", 0)),
            "maj_SDH": int(case_row.get("maj_SDH", 0)),
            "maj_EDH": int(case_row.get("maj_EDH", 0)),
            "maj_SAH": int(case_row.get("maj_SAH", 0)),
            "maj_ChronicBleed": int(case_row.get("maj_ChronicBleed", 0)),
            "maj_Fracture": int(case_row.get("maj_Fracture", 0)),
            "maj_MassEffect": int(case_row.get("maj_MassEffect", 0)),
            "maj_MidlineShift": int(case_row.get("maj_MidlineShift", 0)),
        },
        "series": {
            "path": best_path_str,
            "name": best_name,
            "desc": best_desc,
            "n_slices": best_n_slices,
            "z_span_mm": round(best_z_span, 1),
            "loader": loader_used,
            "n_windows": n_images,
            "n_vis_patches": n_vis_patches,
        },
        "free_report": free_formatted,
        "free_report_raw": free_raw,
        "free_report_json": free_json,
        "direct_qa": direct_qa,
        "direct_qa_raw": direct_qa_raw,
        "direct_yn": yn_res,
        "timing_s": {
            "load": round(t_load, 2),
            "vision": round(t_vis, 2),
            "free": round(t_free, 2),
            "qa": round(t_qa, 2),
            "yn": round(t_yn, 2),
            "total": elapsed_sec,
        },
    }
    if probe_results is not None:
        rec["yn_prefix_probes"] = probe_results
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-csv", type=Path, default=ROOT / "data/cq500/all491_cases.csv")
    ap.add_argument("--dicom-root", type=Path, default=ROOT / "data/cq500/dicom")
    ap.add_argument("--output", type=Path, default=ROOT / "results/neurovfm_llm_cq500_all491.jsonl")
    ap.add_argument("--smoke-test", action="store_true", help="Run 3-case smoke test and probe YN prefixes")
    ap.add_argument("--smoke-cases", nargs="+", default=["CQ500-CT-107", "CQ500-CT-420", "CQ500-CT-17"])
    ap.add_argument("--yn-prefix", type=str, default="<think>\n\n</think>\n\nAnswer:")
    ap.add_argument("--qa-prefix", type=str, default="<think>\n\n</think>\n\n")
    ap.add_argument("--free-prefix", type=str, default="")
    ap.add_argument("--free-num-beams", type=int, default=1)
    ap.add_argument("--target-condition", choices=["acute_ich", "any_ich"], default="acute_ich")
    ap.add_argument("--skip-cache-evict", action="store_true")
    args = ap.parse_args()

    global DIRECT_QA_PROMPT, DIRECT_YN_PROMPT
    DIRECT_QA_PROMPT = DIRECT_QA_PROMPTS[args.target_condition]
    DIRECT_YN_PROMPT = DIRECT_YN_PROMPTS[args.target_condition]
    print(f"[prompt] target_condition={args.target_condition} | YN='{DIRECT_YN_PROMPT}'", flush=True)

    if not args.skip_cache_evict:
        evict_page_cache([
            Path.home() / ".cache/huggingface/hub/models--mlinslab--neurovfm-llm",
            ROOT / "data/cq500",
        ])

    install_neurovfm_runtime()
    model, norm_module, preproc, sys_prompt = load_neurovfm_model(device="cuda")
    yn_ids = resolve_yes_no_token_ids(model.language_model.tokenizer)
    print(f"[tokens] yes_ids={yn_ids['yes']} no_ids={yn_ids['no']}", flush=True)

    with args.cases_csv.open() as f:
        rows = list(csv.DictReader(f))

    if args.smoke_test:
        row_map = {r["name"]: r for r in rows}
        selected = [row_map[cid] for cid in args.smoke_cases if cid in row_map]
        for r in selected:
            print("=" * 80, flush=True)
            print(f"SMOKE CASE: {r['name']} (ICH={r['maj_ICH']}, votes={r['votes_ICH']}, cat={r['Category']})", flush=True)
            rec = run_single_case(
                r,
                args.dicom_root,
                model,
                norm_module,
                preproc,
                sys_prompt,
                yn_ids,
                yn_prefix=args.yn_prefix,
                qa_prefix=args.qa_prefix,
                free_prefix=args.free_prefix,
                free_num_beams=args.free_num_beams,
                device="cuda",
                smoke_probe_prefixes=True,
            )
            print(f"Series: {rec['series']}", flush=True)
            print(f"Timing: {rec['timing_s']}", flush=True)
            print(f"--- FREE REPORT (json_ok={rec['free_report_json'] is not None}) ---\n{rec['free_report']}", flush=True)
            print(f"--- DIRECT QA ---\n{rec['direct_qa']}", flush=True)
            print("--- YN PREFIX PROBES ---", flush=True)
            for k, v in rec["yn_prefix_probes"].items():
                print(f"  prefix={k}: logit_diff={v['logit_diff']:.3f}, p_yes={v['score_yes_sum']:.4f}, mass_yn={v['mass_yes_no']:.5f}, top5={v['top5'][:3]}", flush=True)
        return

    # Full run with resume support
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.output.exists():
        with args.output.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "name" in obj and "error" not in obj:
                        done_ids.add(obj["name"])
                except Exception:
                    pass
    print(f"[run] Total rows={len(rows)}, already done={len(done_ids)}, remaining={len(rows) - len(done_ids)}", flush=True)

    t_start = time.time()
    n_ok = 0
    n_err = 0
    with args.output.open("a") as fout:
        for idx, r in enumerate(rows, 1):
            cid = r["name"]
            if cid in done_ids:
                continue
            try:
                rec = run_single_case(
                    r,
                    args.dicom_root,
                    model,
                    norm_module,
                    preproc,
                    sys_prompt,
                    yn_ids,
                    yn_prefix=args.yn_prefix,
                    qa_prefix=args.qa_prefix,
                    free_prefix=args.free_prefix,
                    free_num_beams=args.free_num_beams,
                    device="cuda",
                    smoke_probe_prefixes=False,
                )
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_ok += 1
                elapsed = time.time() - t_start
                rate = elapsed / n_ok
                rem = len(rows) - len(done_ids) - n_ok - n_err
                eta_m = (rem * rate) / 60.0
                print(
                    f"[{idx}/{len(rows)}] {cid} ICH={r['maj_ICH']} "
                    f"logit={rec['direct_yn']['logit_diff']:+.2f} "
                    f"mass={rec['direct_yn']['mass_yes_no']:.4f} "
                    f"json={'OK' if rec['free_report_json'] else 'RAW'} "
                    f"t={rec['timing_s']['total']:.1f}s ETA={eta_m:.1f}m",
                    flush=True,
                )
            except Exception as e:
                n_err += 1
                print(f"[{idx}/{len(rows)}] ERROR {cid}: {e}", flush=True)
                fout.write(json.dumps({"name": cid, "error": str(e)}, ensure_ascii=False) + "\n")
                fout.flush()
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    print(f"[done] Completed n_ok={n_ok}, n_err={n_err}, elapsed={(time.time() - t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
