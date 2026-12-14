#!/usr/bin/env python3
"""Publication-grade statistical analysis for CQ500 3-way evaluation (MedGemma 2 26B & E4B):
- Leakage-free 5-fold stratified CV out-of-fold (OOF) threshold calibration
- Cross-cohort transfer (B2 enriched -> B1 consecutive unselected clinical cohort)
- Wilson 95% CIs, stratified bootstrap 95% CIs, exact McNemar's test, fast DeLong test
- Discordance, free-text miss rescue, subtype/severity breakdown, and sensitivity analysis (n=490)
"""
from __future__ import annotations

import csv
import json
import sys
import math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, norm
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from analyze_cq500_full import classify_direct_qa, classify_free_report

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "paper/tables"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    # Discordant pairs between binary correctness/predictions a and b
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n = n01 + n10
    p = float(binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    return {"a0_b1": n01, "a1_b0": n10, "p_value": p}


def delong_roc_test(y_true: np.ndarray, score1: np.ndarray, score2: np.ndarray) -> dict:
    """Fast DeLong test (Sun & Xu 2014) for two correlated ROC curves."""
    y = np.asarray(y_true, dtype=int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m, n = len(pos_idx), len(neg_idx)

    def _structural(scores):
        s_pos = scores[pos_idx][:, None]  # (m, 1)
        s_neg = scores[neg_idx][None, :]  # (1, n)
        psi = (s_pos > s_neg).astype(float) + 0.5 * (s_pos == s_neg).astype(float)
        v10 = psi.mean(axis=1)  # (m,)
        v01 = psi.mean(axis=0)  # (n,)
        auc = float(v10.mean())
        return auc, v10, v01

    auc1, v10_1, v01_1 = _structural(np.asarray(score1, dtype=float))
    auc2, v10_2, v01_2 = _structural(np.asarray(score2, dtype=float))

    s10 = np.cov(np.vstack([v10_1, v10_2]), ddof=1)
    s01 = np.cov(np.vstack([v01_1, v01_2]), ddof=1)
    cov = s10 / m + s01 / n

    se1 = math.sqrt(max(cov[0, 0], 0.0))
    se2 = math.sqrt(max(cov[1, 1], 0.0))
    diff = auc1 - auc2
    se_diff = math.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-15))
    z = diff / se_diff
    p = float(2.0 * norm.sf(abs(z)))
    return {
        "auc1": auc1,
        "ci1": [max(0.0, auc1 - 1.96 * se1), min(1.0, auc1 + 1.96 * se1)],
        "auc2": auc2,
        "ci2": [max(0.0, auc2 - 1.96 * se2), min(1.0, auc2 + 1.96 * se2)],
        "diff": diff,
        "diff_ci": [diff - 1.96 * se_diff, diff + 1.96 * se_diff],
        "z": z,
        "p_value": p,
    }


def bootstrap_metrics(
    y: np.ndarray,
    pred: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    if len(y) == 0:
        return {}
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    out: dict = {}

    if scores is not None:
        aurocs, auprcs = [], []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
            aurocs.append(roc_auc_score(y[idx], scores[idx]))
            auprcs.append(average_precision_score(y[idx], scores[idx]))
        out["auroc"] = float(roc_auc_score(y, scores))
        out["auroc_ci"] = [float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))]
        out["auprc"] = float(average_precision_score(y, scores))
        out["auprc_ci"] = [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))]

    if pred is not None:
        f1s, mccs = [], []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
            yt, yp = y[idx], pred[idx]
            tp = int(np.sum((yp == 1) & (yt == 1)))
            fp = int(np.sum((yp == 1) & (yt == 0)))
            fn = int(np.sum((yp == 0) & (yt == 1)))
            tn = int(np.sum((yp == 0) & (yt == 0)))
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
            mccs.append(matthews_corrcoef(yt, yp) if (tp + fp) > 0 and (tn + fn) > 0 else 0.0)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        mcc = float(matthews_corrcoef(y, pred)) if (tp + fp) > 0 and (tn + fn) > 0 else 0.0
        sens = wilson_ci(tp, tp + fn)
        spec = wilson_ci(tn, tn + fp)
        ppv = wilson_ci(tp, tp + fp)
        npv = wilson_ci(tn, tn + fn)
        acc = wilson_ci(tp + tn, len(y))
        out.update(
            {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "sens": sens[0],
                "sens_ci": [sens[1], sens[2]],
                "spec": spec[0],
                "spec_ci": [spec[1], spec[2]],
                "ppv": ppv[0],
                "ppv_ci": [ppv[1], ppv[2]],
                "npv": npv[0],
                "npv_ci": [npv[1], npv[2]],
                "acc": acc[0],
                "acc_ci": [acc[1], acc[2]],
                "f1": f1,
                "f1_ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
                "mcc": mcc,
                "mcc_ci": [float(np.percentile(mccs, 2.5)), float(np.percentile(mccs, 97.5))],
            }
        )
    return out


def bootstrap_delta_f1(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    def _f1(yt, yp):
        tp = int(np.sum((yp == 1) & (yt == 1)))
        fp = int(np.sum((yp == 1) & (yt == 0)))
        fn = int(np.sum((yp == 0) & (yt == 1)))
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    obs = _f1(y, pred_b) - _f1(y, pred_a)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        diffs.append(_f1(y[idx], pred_b[idx]) - _f1(y[idx], pred_a[idx]))
    diffs_arr = np.asarray(diffs)
    p_two = float(2 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0)))
    return {
        "delta_f1": obs,
        "ci": [float(np.percentile(diffs_arr, 2.5)), float(np.percentile(diffs_arr, 97.5))],
        "p_value": min(1.0, p_two),
    }


def fit_threshold(y_tr: np.ndarray, d_tr: np.ndarray, mode: str, mask_tr: np.ndarray | None = None) -> float:
    if mask_tr is not None:
        y_use = y_tr[mask_tr]
        d_use = d_tr[mask_tr]
    else:
        y_use = y_tr
        d_use = d_tr
    cands = sorted(set(float(x) for x in d_use), reverse=True)
    n_pos = int(np.sum(y_use == 1))
    n_neg = int(np.sum(y_use == 0))

    if mode.startswith("spec_"):
        target_spec = float(mode.split("_")[1])
        max_fp = int(math.floor(n_neg * (1.0 - target_spec) + 1e-9))
        best_tp = -1
        best_t = cands[0]
        for t in cands:
            fp = int(np.sum((d_use >= t) & (y_use == 0)))
            if fp <= max_fp:
                tp = int(np.sum((d_use >= t) & (y_use == 1)))
                if tp > best_tp:
                    best_tp = tp
                    best_t = t
        return best_t
    elif mode == "youden":
        best_j = -2.0
        best_t = cands[0]
        for t in cands:
            tp = int(np.sum((d_use >= t) & (y_use == 1)))
            tn = int(np.sum((d_use < t) & (y_use == 0)))
            j = tp / n_pos + tn / n_neg - 1.0
            if j > best_j:
                best_j = j
                best_t = t
        return best_t
    elif mode == "f1":
        best_f1 = -1.0
        best_t = cands[0]
        for t in cands:
            tp = int(np.sum((d_use >= t) & (y_use == 1)))
            fp = int(np.sum((d_use >= t) & (y_use == 0)))
            fn = n_pos - tp
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        return best_t
    raise ValueError(mode)


_FINAL = None
_FILE2KEY = {"neurovfm_llm_cq500_all491": "CQ500|NV", "medgemma2_26b_cq500_all491": "CQ500|26B", "medgemma2_e4b_cq500_all491": "CQ500|E4B",
             "neurovfm_llm_rsna500v2": "RSNA|NV", "medgemma2_26b_rsna500v2": "RSNA|26B", "medgemma2_e4b_rsna500v2": "RSNA|E4B"}


def _final_label(jsonl_path: Path, name: str):
    """Adjudicated free-text label (rule-based classifier + Qwen4, disagreements reviewed); see qwen_judge/final_labels.jsonl."""
    global _FINAL
    if _FINAL is None:
        _FINAL = {}
        fp = BASE_DIR / "qwen_judge/final_labels.jsonl"
        for line in open(fp):
            v = json.loads(line); _FINAL[v["uid"]] = v["final"]
    stem = jsonl_path.name.removesuffix(".jsonl").split("_anyich")[0]
    key = _FILE2KEY.get(stem)
    return _FINAL.get(f"{key}|{name}") if key else None


def load_cohort(jsonl_path: Path, exclude_chronic: bool = True) -> list[dict]:
    by_name = {}
    for line in open(jsonl_path):
        if line.strip():
            r = json.loads(line)
            if "error" in r:
                continue
            by_name[r["name"]] = r
    recs = sorted(by_name.values(), key=lambda r: int(r["name"].split("-")[-1].split("_")[0]))
    if exclude_chronic:
        recs = [r for r in recs if r["ground_truth"].get("maj_ChronicBleed", 0) == 0]
    for r in recs:
        r["_free_cls_rule"] = classify_free_report(r["free_report"])
        fl = _final_label(Path(jsonl_path), r["name"])
        r["_free_cls"] = fl if fl is not None else r["_free_cls_rule"]
        r["_qa_cls"] = classify_direct_qa(r["direct_qa"])
        r["_free_pos"] = 1 if r["_free_cls"] in ("positive", "uncertain") else 0  # hedged mentions count as reported
        r["_qa_pos"] = 1 if r["_qa_cls"] == "positive" else 0
        r["_logit_diff"] = float(r["direct_yn"]["logit_diff"])
        r["_prob"] = float(r["direct_yn"]["score_yes_sum"])
    return recs


def analyze_model(recs: list[dict], seed: int = 42) -> dict:
    y = np.array([r["ground_truth"]["maj_ICH"] for r in recs], dtype=int)
    f_pos = np.array([r["_free_pos"] for r in recs], dtype=int)
    q_pos = np.array([r["_qa_pos"] for r in recs], dtype=int)
    diffs = np.array([r["_logit_diff"] for r in recs], dtype=float)
    probs = np.array([r["_prob"] for r in recs], dtype=float)
    cats = np.array([r["ground_truth"]["Category"] for r in recs])
    votes = np.array([r["ground_truth"]["votes_ICH"] for r in recs], dtype=int)

    # 5-fold stratified CV (stratified on ICH label + B1/B2 category)
    strat_key = np.array([f"{yi}_{ci}" for yi, ci in zip(y, cats)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(recs)), strat_key))

    modes_overall = ["spec_0.95", "spec_0.90", "spec_0.80", "youden", "f1"]
    oof_preds: dict[str, np.ndarray] = {}
    fold_thrs: dict[str, list[float]] = {}
    for m in modes_overall:
        oof = np.zeros(len(recs), dtype=int)
        thrs = []
        for tr, te in folds:
            t = fit_threshold(y[tr], diffs[tr], m)
            thrs.append(t)
            oof[te] = (diffs[te] >= t).astype(int)
        oof_preds[m] = oof
        fold_thrs[m] = thrs

    # Rescue-specific OOF calibration (calibrated ONLY on free-text non-positives of training fold)
    rescue_modes = ["spec_0.95", "spec_0.90", "youden"]
    oof_rescue_preds: dict[str, np.ndarray] = {}
    oof_rescue_thrs: dict[str, list[float]] = {}
    for m in rescue_modes:
        oof = np.zeros(len(recs), dtype=int)
        thrs = []
        for tr, te in folds:
            mask_tr = f_pos[tr] == 0
            t = fit_threshold(y[tr], diffs[tr], m, mask_tr=mask_tr)
            thrs.append(t)
            oof[te] = (diffs[te] >= t).astype(int)
        oof_rescue_preds[m] = oof
        oof_rescue_thrs[m] = thrs

    # Overall metrics dictionary
    overall = {
        "n": int(len(recs)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "min_yn_mass": float(min(r["direct_yn"]["mass_yes_no"] for r in recs)),
        "free_4class_pos": dict(Counter(r["_free_cls"] for r, yi in zip(recs, y) if yi == 1)),
        "free_4class_neg": dict(Counter(r["_free_cls"] for r, yi in zip(recs, y) if yi == 0)),
        "qa_class_pos": dict(Counter(r["_qa_cls"] for r, yi in zip(recs, y) if yi == 1)),
        "qa_class_neg": dict(Counter(r["_qa_cls"] for r, yi in zip(recs, y) if yi == 0)),
        "scores": bootstrap_metrics(y, scores=diffs),
        "scores_b1": bootstrap_metrics(y[cats == "B1"], scores=diffs[cats == "B1"]),
        "scores_b2": bootstrap_metrics(y[cats == "B2"], scores=diffs[cats == "B2"]),
        "scores_unanimous": bootstrap_metrics(y[(votes == 0) | (votes == 3)], scores=diffs[(votes == 0) | (votes == 3)]),
        "free_report": bootstrap_metrics(y, pred=f_pos),
        "direct_qa": bootstrap_metrics(y, pred=q_pos),
        "direct_yn_050": bootstrap_metrics(y, pred=(probs >= 0.5).astype(int)),
        "oof_overall": {},
        "oof_rescue": {},
    }

    for m in modes_overall:
        thrs = fold_thrs[m]
        med_t = float(np.median(thrs))
        overall["oof_overall"][m] = {
            **bootstrap_metrics(y, pred=oof_preds[m]),
            "fold_thresholds": thrs,
            "median_thr_logit": med_t,
            "median_thr_prob": 1.0 / (1.0 + math.exp(-med_t)),
            "thr_range_logit": [min(thrs), max(thrs)],
        }

    # Rescue metrics among free-text misses (using OOF predictions!)
    missed_mask = (y == 1) & (f_pos == 0)
    neg_nonpos_mask = (y == 0) & (f_pos == 0)
    n_missed = int(np.sum(missed_mask))
    n_neg_nonpos = int(np.sum(neg_nonpos_mask))

    def _rescue_stats(pred_arr: np.ndarray, label_extra: dict | None = None) -> dict:
        r_tp = int(np.sum(pred_arr[missed_mask] == 1))
        r_fp = int(np.sum(pred_arr[neg_nonpos_mask] == 1))
        r_qa_yes = int(np.sum((pred_arr == 1) & (q_pos == 1) & missed_mask))
        r_qa_no = r_tp - r_qa_yes
        exp_neg_mask = missed_mask & np.array([r["_free_cls"] == "explicit_negative" for r in recs])
        not_ment_mask = missed_mask & np.array([r["_free_cls"] == "not_mentioned" for r in recs])
        unc_mask = missed_mask & np.array([r["_free_cls"] == "uncertain" for r in recs])
        rate_tp = wilson_ci(r_tp, n_missed)
        rate_fp = wilson_ci(r_fp, n_neg_nonpos)
        d_out = {
            "n_missed": n_missed,
            "n_neg_nonpos": n_neg_nonpos,
            "rescued_tp": r_tp,
            "rescue_rate": rate_tp[0],
            "rescue_rate_ci": [rate_tp[1], rate_tp[2]],
            "rescued_also_qa_pos": r_qa_yes,
            "rescued_logit_only": r_qa_no,
            "extra_fp": r_fp,
            "extra_alerts_per_100": rate_fp[0] * 100.0,
            "extra_alerts_per_100_ci": [rate_fp[1] * 100.0, rate_fp[2] * 100.0],
            "rescued_explicit_neg": [int(np.sum(pred_arr[exp_neg_mask] == 1)), int(np.sum(exp_neg_mask))],
            "rescued_not_mentioned": [int(np.sum(pred_arr[not_ment_mask] == 1)), int(np.sum(not_ment_mask))],
            "rescued_uncertain": [int(np.sum(pred_arr[unc_mask] == 1)), int(np.sum(unc_mask))],
        }
        if label_extra:
            d_out.update(label_extra)
        return d_out

    overall["oof_rescue"]["direct_qa"] = _rescue_stats(q_pos)
    overall["oof_rescue"]["yn_050"] = _rescue_stats((probs >= 0.5).astype(int))
    for m in rescue_modes:
        thrs = oof_rescue_thrs[m]
        med_t = float(np.median(thrs))
        overall["oof_rescue"][f"oof_{m}"] = _rescue_stats(
            oof_rescue_preds[m],
            {
                "fold_thresholds": thrs,
                "median_thr_logit": med_t,
                "median_thr_prob": 1.0 / (1.0 + math.exp(-med_t)),
                "thr_range_logit": [min(thrs), max(thrs)],
            },
        )

    # Cross-cohort transfer: train threshold on B2 (enriched, n=261), test on B1 (consecutive, n=210)
    if np.any(cats == "B1"):
        b2_mask = cats == "B2"
        b1_mask = cats == "B1"
        b2_to_b1: dict = {
            "n_b2": int(np.sum(b2_mask)),
            "n_b2_pos": int(np.sum(y[b2_mask] == 1)),
            "n_b1": int(np.sum(b1_mask)),
            "n_b1_pos": int(np.sum(y[b1_mask] == 1)),
            "b1_free": bootstrap_metrics(y[b1_mask], pred=f_pos[b1_mask]),
            "b1_direct_qa": bootstrap_metrics(y[b1_mask], pred=q_pos[b1_mask]),
            "b1_yn_050": bootstrap_metrics(y[b1_mask], pred=(probs[b1_mask] >= 0.5).astype(int)),
            "transfers": {},
        }
        for m in ["spec_0.95", "spec_0.90", "youden"]:
            t_b2 = fit_threshold(y[b2_mask], diffs[b2_mask], m)
            p_b1 = (diffs[b1_mask] >= t_b2).astype(int)
            # Also rescue on B1 misses using threshold fit on B2 free-text non-positives
            t_b2_resc = fit_threshold(y[b2_mask], diffs[b2_mask], m, mask_tr=(f_pos[b2_mask] == 0))
            b1_missed = (y == 1) & (f_pos == 0) & b1_mask
            b1_neg_np = (y == 0) & (f_pos == 0) & b1_mask
            r_tp = int(np.sum((diffs >= t_b2_resc) & b1_missed))
            r_fp = int(np.sum((diffs >= t_b2_resc) & b1_neg_np))
            b2_to_b1["transfers"][m] = {
                "thr_b2_overall": t_b2,
                "b1_metrics": bootstrap_metrics(y[b1_mask], pred=p_b1),
                "thr_b2_rescue": t_b2_resc,
                "b1_n_missed": int(np.sum(b1_missed)),
                "b1_rescued_tp": r_tp,
                "b1_rescue_rate": r_tp / int(np.sum(b1_missed)) if np.sum(b1_missed) else 0.0,
                "b1_n_neg_nonpos": int(np.sum(b1_neg_np)),
                "b1_extra_fp": r_fp,
                "b1_extra_alerts_per_100": (r_fp / int(np.sum(b1_neg_np)) * 100.0) if np.sum(b1_neg_np) else 0.0,
            }
    else:
        b2_to_b1 = {}
    overall["b2_to_b1"] = b2_to_b1

    # Paired statistical tests (exact McNemar on Sensitivity [y==1], Specificity [y==0], and bootstrap ΔF1)
    pos_idx = y == 1
    neg_idx = y == 0
    yn05 = (probs >= 0.5).astype(int)
    oof95 = oof_preds["spec_0.95"]
    oof90 = oof_preds["spec_0.90"]
    oof80 = oof_preds["spec_0.80"]
    oofj = oof_preds["youden"]

    def _pair_test(pa, pb):
        return {
            "sens_mcnemar": exact_mcnemar(pa[pos_idx], pb[pos_idx]),
            "spec_mcnemar": exact_mcnemar(1 - pa[neg_idx], 1 - pb[neg_idx]),
            "delta_f1": bootstrap_delta_f1(y, pa, pb),
        }

    overall["paired_tests"] = {
        "free_vs_qa": _pair_test(f_pos, q_pos),
        "free_vs_yn050": _pair_test(f_pos, yn05),
        "free_vs_oof_spec95": _pair_test(f_pos, oof95),
        "free_vs_oof_spec90": _pair_test(f_pos, oof90),
        "free_vs_oof_spec80": _pair_test(f_pos, oof80),
        "free_vs_oof_youden": _pair_test(f_pos, oofj),
        "qa_vs_yn050": _pair_test(q_pos, yn05),
        "qa_vs_oof_spec95": _pair_test(q_pos, oof95),
        "qa_vs_oof_spec90": _pair_test(q_pos, oof90),
        "qa_vs_oof_spec80": _pair_test(q_pos, oof80),
        "qa_vs_oof_youden": _pair_test(q_pos, oofj),
    }

    # Discordance tables
    overall["discordance"] = {
        "free_vs_qa_pos": {
            "both_pos": int(np.sum((f_pos == 1) & (q_pos == 1) & pos_idx)),
            "free_neg_qa_pos": int(np.sum((f_pos == 0) & (q_pos == 1) & pos_idx)),
            "free_pos_qa_neg": int(np.sum((f_pos == 1) & (q_pos == 0) & pos_idx)),
            "both_neg": int(np.sum((f_pos == 0) & (q_pos == 0) & pos_idx)),
        },
        "free_vs_qa_neg": {
            "both_pos": int(np.sum((f_pos == 1) & (q_pos == 1) & neg_idx)),
            "free_neg_qa_pos": int(np.sum((f_pos == 0) & (q_pos == 1) & neg_idx)),
            "free_pos_qa_neg": int(np.sum((f_pos == 1) & (q_pos == 0) & neg_idx)),
            "both_neg": int(np.sum((f_pos == 0) & (q_pos == 0) & neg_idx)),
        },
        "qa_vs_oof90_pos": {
            "both_pos": int(np.sum((q_pos == 1) & (oof90 == 1) & pos_idx)),
            "qa_neg_yn_pos": int(np.sum((q_pos == 0) & (oof90 == 1) & pos_idx)),
            "qa_pos_yn_neg": int(np.sum((q_pos == 1) & (oof90 == 0) & pos_idx)),
            "both_neg": int(np.sum((q_pos == 0) & (oof90 == 0) & pos_idx)),
        },
        "qa_vs_oof90_neg": {
            "both_pos": int(np.sum((q_pos == 1) & (oof90 == 1) & neg_idx)),
            "qa_neg_yn_pos": int(np.sum((q_pos == 0) & (oof90 == 1) & neg_idx)),
            "qa_pos_yn_neg": int(np.sum((q_pos == 1) & (oof90 == 0) & neg_idx)),
            "both_neg": int(np.sum((q_pos == 0) & (oof90 == 0) & neg_idx)),
        },
    }

    # Subtype & severity sensitivity (leakage-free OOF!)
    subtypes = {}
    for col in ["maj_IPH", "maj_IVH", "maj_SDH", "maj_EDH", "maj_SAH", "maj_ChronicBleed", "maj_MassEffect", "maj_MidlineShift"]:
        mask = pos_idx & np.array([r["ground_truth"].get(col, 0) == 1 for r in recs])
        n_s = int(np.sum(mask))
        if n_s == 0:
            continue
        subtypes[col.replace("maj_", "")] = {
            "n": n_s,
            "free": [int(np.sum(f_pos[mask])), int(np.sum(f_pos[mask])) / n_s],
            "qa": [int(np.sum(q_pos[mask])), int(np.sum(q_pos[mask])) / n_s],
            "yn_050": [int(np.sum(yn05[mask])), int(np.sum(yn05[mask])) / n_s],
            "oof_spec95": [int(np.sum(oof95[mask])), int(np.sum(oof95[mask])) / n_s],
            "oof_spec90": [int(np.sum(oof90[mask])), int(np.sum(oof90[mask])) / n_s],
            "oof_youden": [int(np.sum(oofj[mask])), int(np.sum(oofj[mask])) / n_s],
            "oof_spec80": [int(np.sum(oof80[mask])), int(np.sum(oof80[mask])) / n_s],
        }
    overall["subtypes"] = subtypes
    return overall


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Question variant: "anyich" (default; "Is there intracranial hemorrhage...") or "acute" (earlier prompt with "acute")
    variant = sys.argv[1] if len(sys.argv) > 1 else "anyich"
    sfx = {"anyich": ("_anyich", "_anyich", "_anyich"), "acute": ("", "", ""), "rsna": ("", "", "")}[variant]
    pnv = BASE_DIR / f"results/neurovfm_llm_cq500_all491{sfx[0]}.jsonl"
    if variant == "rsna":
        pnv, p26, p4 = [BASE_DIR / f"results/{m}_rsna500v2_anyich.jsonl" for m in ("neurovfm_llm", "medgemma2_26b", "medgemma2_e4b")]
    if variant != "rsna":
        p26 = BASE_DIR / f"results/medgemma2_26b_cq500_all491{sfx[1]}.jsonl"
        p4 = BASE_DIR / f"results/medgemma2_e4b_cq500_all491{sfx[2]}.jsonl"
    print(f"[variant] {variant}: {pnv.name}, {p26.name}, {p4.name}")

    results = {}
    for cohort_name, excl_ch in ([("rsna500", False)] if variant == "rsna" else [("acute471", True), ("all490", False)]):
        rnv = load_cohort(pnv, exclude_chronic=excl_ch)
        r26 = load_cohort(p26, exclude_chronic=excl_ch)
        r4 = load_cohort(p4, exclude_chronic=excl_ch)
        assert [x["name"] for x in rnv] == [x["name"] for x in r26] == [x["name"] for x in r4], "Case order mismatch!"
        y = np.array([x["ground_truth"]["maj_ICH"] for x in r26], dtype=int)
        dnv = np.array([x["_logit_diff"] for x in rnv], dtype=float)
        d26 = np.array([x["_logit_diff"] for x in r26], dtype=float)
        d4 = np.array([x["_logit_diff"] for x in r4], dtype=float)
        results[cohort_name] = {
            "neurovfm_llm": analyze_model(rnv),
            "medgemma2_26b": analyze_model(r26),
            "medgemma2_e4b": analyze_model(r4),
            "delong_nv_vs_26b": delong_roc_test(y, dnv, d26),
            "delong_nv_vs_e4b": delong_roc_test(y, dnv, d4),
            "delong_26b_vs_e4b": delong_roc_test(y, d26, d4),
        }

    out_json = OUT_DIR / {"anyich": "stats_all.json", "acute": "stats_all_acuteprompt.json", "rsna": "stats_rsna.json"}[variant]
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved complete stats to {out_json}\n")

    # Pretty-print headline primary cohort (acute471) results
    prim = results["rsna500" if variant == "rsna" else "acute471"]
    print(f"=== PRIMARY COHORT: CQ500 Acute ICH (n=471: 186 ICH+, 285 ICH-) ===")
    for k_dl, lbl_dl in [
        ("delong_nv_vs_26b", "NeuroVFM-LLM vs MedGemma 2 26B"),
        ("delong_nv_vs_e4b", "NeuroVFM-LLM vs MedGemma 2 E4B"),
        ("delong_26b_vs_e4b", "MedGemma 2 26B vs MedGemma 2 E4B"),
    ]:
        dl = prim[k_dl]
        print(
            f"DeLong {lbl_dl:34s}: {dl['auc1']:.3f} ({dl['ci1'][0]:.3f}-{dl['ci1'][1]:.3f}) vs "
            f"{dl['auc2']:.3f} ({dl['ci2'][0]:.3f}-{dl['ci2'][1]:.3f}) | diff={dl['diff']:+.3f} (p={dl['p_value']:.2e})"
        )
    print()
    for mkey, mlabel in [
        ("neurovfm_llm", "NeuroVFM-LLM (3D)"),
        ("medgemma2_26b", "MedGemma 2 26B MoE"),
        ("medgemma2_e4b", "MedGemma 2 E4B"),
    ]:
        d = prim[mkey]
        print(
            f"--- {mlabel} (AUROC={d['scores']['auroc']:.3f} [{d['scores']['auroc_ci'][0]:.3f}-{d['scores']['auroc_ci'][1]:.3f}], "
            f"B1={d['scores_b1']['auroc']:.3f}, Unam={d['scores_unanimous']['auroc']:.3f}, min_mass={d['min_yn_mass']:.4f}) ---"
        )
        print(f"  Free 4-class ICH+: {d['free_4class_pos']} | ICH-: {d['free_4class_neg']}")
        print(f"  QA   4-class ICH+: {d['qa_class_pos']} | ICH-: {d['qa_class_neg']}")
        for name, m in [
            ("1) Free report", d["free_report"]),
            ("2) Direct QA (text)", d["direct_qa"]),
            ("3a) Binary YN (p>=0.50)", d["direct_yn_050"]),
            ("3b) Binary YN (OOF Spec>=95%)", d["oof_overall"]["spec_0.95"]),
            ("3c) Binary YN (OOF Spec>=90%)", d["oof_overall"]["spec_0.90"]),
            ("3d) Binary YN (OOF Spec>=80%)", d["oof_overall"]["spec_0.80"]),
            ("3e) Binary YN (OOF Youden)", d["oof_overall"]["youden"]),
            ("3f) Binary YN (OOF Best F1)", d["oof_overall"]["f1"]),
        ]:
            thr_s = f" | med_thr={m['median_thr_logit']:+.2f}" if "median_thr_logit" in m else ""
            print(
                f"  {name:30s} | Sens={m['sens']*100:5.1f}% ({m['sens_ci'][0]*100:4.1f}-{m['sens_ci'][1]*100:4.1f}) "
                f"| Spec={m['spec']*100:5.1f}% ({m['spec_ci'][0]*100:4.1f}-{m['spec_ci'][1]*100:4.1f}) "
                f"| F1={m['f1']:.3f} ({m['f1_ci'][0]:.3f}-{m['f1_ci'][1]:.3f}){thr_s}"
            )
        print("  [OOF Rescue among Free-text misses]")
        for rname, rm in d["oof_rescue"].items():
            print(
                f"    {rname:14s}: {rm['rescued_tp']:3d}/{rm['n_missed']} ({rm['rescue_rate']*100:5.1f}%, "
                f"95% CI {rm['rescue_rate_ci'][0]*100:4.1f}-{rm['rescue_rate_ci'][1]*100:4.1f}) "
                f"[QA+={rm['rescued_also_qa_pos']}, logit-only={rm['rescued_logit_only']}] | "
                f"extra={rm['extra_fp']:2d}/{rm['n_neg_nonpos']} ({rm['extra_alerts_per_100']:4.1f}/100 ICH-)"
            )
        b = d["b2_to_b1"]
        print(f"  [Cross-cohort B2 (n={b['n_b2']}) -> B1 unselected (n={b['n_b1']}, pos={b['n_b1_pos']})]")
        print(f"    B1 Free: Sens={b['b1_free']['sens']*100:.1f}%, Spec={b['b1_free']['spec']*100:.1f}%, F1={b['b1_free']['f1']:.3f}")
        print(f"    B1 QA:   Sens={b['b1_direct_qa']['sens']*100:.1f}%, Spec={b['b1_direct_qa']['spec']*100:.1f}%, F1={b['b1_direct_qa']['f1']:.3f}")
        print(f"    B1 YN05: Sens={b['b1_yn_050']['sens']*100:.1f}%, Spec={b['b1_yn_050']['spec']*100:.1f}%, F1={b['b1_yn_050']['f1']:.3f}")
        for tm, td in b["transfers"].items():
            bm = td["b1_metrics"]
            print(
                f"    B2->B1 {tm:9s} (thr={td['thr_b2_overall']:+.2f}): Sens={bm['sens']*100:5.1f}%, Spec={bm['spec']*100:5.1f}%, F1={bm['f1']:.3f} | "
                f"rescue={td['b1_rescued_tp']}/{td['b1_n_missed']} ({td['b1_rescue_rate']*100:.1f}%), extra={td['b1_extra_fp']}/{td['b1_n_neg_nonpos']} ({td['b1_extra_alerts_per_100']:.1f}/100)"
            )
        print("  [Key paired tests]")
        for pk in ["free_vs_qa", "free_vs_yn050", "free_vs_oof_spec95", "free_vs_oof_spec90", "free_vs_oof_spec80", "free_vs_oof_youden", "qa_vs_yn050", "qa_vs_oof_spec90", "qa_vs_oof_youden"]:
            pt = d["paired_tests"][pk]
            print(
                f"    {pk:20s}: Sens McNemar p={pt['sens_mcnemar']['p_value']:.2e} "
                f"(+:{pt['sens_mcnemar']['a0_b1']}, -:{pt['sens_mcnemar']['a1_b0']}) | "
                f"ΔF1={pt['delta_f1']['delta_f1']:+.3f} ({pt['delta_f1']['ci'][0]:+.3f} to {pt['delta_f1']['ci'][1]:+.3f}, p={pt['delta_f1']['p_value']:.3f})"
            )
        print()


if __name__ == "__main__":
    main()
