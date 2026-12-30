"""Safety-weighted evaluation metrics for handwritten medicine OCR.

Core domain principle (from BTA problem statement):
- EXACT_MATCH: correct medicine name.
- OOV_MISSPELLING: not in the valid medicine lexicon (pharmacist/system catches it).
- ABSTAIN: explicit empty / UNCERTAIN output (routed directly to human review).
- WRONG_REAL_MEDICINE: matches a *different* valid medicine (critical patient-safety risk!).

Not all errors are equal:
- A wrong real medicine carries a large safety penalty lambda_wrong_med.
- An OOV misspelling or explicit abstention carries a smaller review cost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


ABSTAIN_TOKENS = {"", "<abstain>", "<uncertain>", "[uncertain]", "uncertain", "unknown", "<unk>"}


def normalize_med(text: str) -> str:
    """Case-insensitive, whitespace-collapsed normalization for fair comparison.

    Preserves digits, hyphens, slashes, and dots because dosage/formulation
    markers (e.g. '500', 'DS', 'm-lucas 10') are clinically meaningful.
    """
    if text is None:
        return ""
    s = str(text).strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def extract_numbers(text: str) -> List[str]:
    """Extract numeric dosage/strength tokens (e.g., '500', '10', '0.5')."""
    return re.findall(r"\d+(?:\.\d+)?", normalize_med(text))


def levenshtein_distance(a: str, b: str) -> int:
    """Standard Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_similarity(a: str, b: str) -> float:
    """1 - edit_distance / max(len(a), len(b)), in [0, 1]."""
    if a == b:
        return 1.0
    m = max(len(a), len(b))
    if m == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / m


def classify_prediction(
    pred: str,
    target: str,
    lexicon_norm: Set[str],
) -> str:
    """Classify a single prediction into one of 4 mutually exclusive outcomes."""
    p = normalize_med(pred)
    t = normalize_med(target)
    if p == t and t != "":
        return "EXACT_MATCH"
    if p in ABSTAIN_TOKENS:
        return "ABSTAIN"
    if p in lexicon_norm:
        return "WRONG_REAL_MEDICINE"
    return "OOV_MISSPELLING"


def is_dose_swap(pred: str, target: str) -> bool:
    """True if alpha skeleton matches/near-matches but numeric strength differs."""
    p_norm = normalize_med(pred)
    t_norm = normalize_med(target)
    if p_norm == t_norm:
        return False
    p_nums = extract_numbers(p_norm)
    t_nums = extract_numbers(t_norm)
    if p_nums == t_nums:
        return False
    p_alpha = re.sub(r"[\d.\s\-/]+", "", p_norm)
    t_alpha = re.sub(r"[\d.\s\-/]+", "", t_norm)
    if not p_alpha or not t_alpha:
        return False
    return normalized_edit_similarity(p_alpha, t_alpha) >= 0.8


def compute_metrics(
    preds: Sequence[str],
    targets: Sequence[str],
    lexicon: Iterable[str],
    *,
    cost_oov: float = 1.0,
    cost_abstain: float = 0.8,
    cost_wrong_real_med: float = 10.0,
    cost_dose_swap_extra: float = 2.0,
) -> Dict[str, float]:
    """Compute accuracy, CER, safety error breakdown, and weighted clinical cost.

    Lower `safety_cost_per_sample` is better (0.0 = perfect).
    """
    assert len(preds) == len(targets), "preds and targets must have equal length"
    n = len(targets)
    if n == 0:
        raise ValueError("Empty evaluation set")

    lex_norm = {normalize_med(x) for x in lexicon if normalize_med(x)}

    counts = {
        "EXACT_MATCH": 0,
        "OOV_MISSPELLING": 0,
        "ABSTAIN": 0,
        "WRONG_REAL_MEDICINE": 0,
    }
    raw_exact = 0
    dose_swaps = 0
    total_edits = 0
    total_ref_chars = 0
    total_cost = 0.0
    total_cost_no_dose = 0.0
    sim_sum = 0.0

    for pred, target in zip(preds, targets):
        p_raw = str(pred).strip()
        t_raw = str(target).strip()
        if p_raw == t_raw:
            raw_exact += 1

        p_norm = normalize_med(p_raw)
        t_norm = normalize_med(t_raw)
        outcome = classify_prediction(p_norm, t_norm, lex_norm)
        counts[outcome] += 1

        edits = levenshtein_distance(p_norm, t_norm) if outcome != "ABSTAIN" else len(t_norm)
        total_edits += edits
        total_ref_chars += max(len(t_norm), 1)
        if outcome != "ABSTAIN":
            sim_sum += normalized_edit_similarity(p_norm, t_norm)

        ds = False
        if outcome != "EXACT_MATCH" and outcome != "ABSTAIN" and is_dose_swap(p_norm, t_norm):
            dose_swaps += 1
            ds = True

        if outcome == "EXACT_MATCH":
            c = 0.0
        elif outcome == "ABSTAIN":
            c = cost_abstain
        elif outcome == "OOV_MISSPELLING":
            c = cost_oov
        else:
            c = cost_wrong_real_med

        total_cost_no_dose += c
        total_cost += c + (cost_dose_swap_extra if (ds and outcome == "WRONG_REAL_MEDICINE") else 0.0)

    # Sensitivity curve: cost across lambda = 1, 2, 5, 10, 20
    # (lambda = 1 collapses to standard 0-1 error rate excluding abstention discount)
    cost_by_lambda = {}
    for lam in (1, 2, 5, 10, 20):
        c_lam = (
            counts["OOV_MISSPELLING"] * 1.0
            + counts["ABSTAIN"] * cost_abstain
            + counts["WRONG_REAL_MEDICINE"] * float(lam)
        ) / n
        cost_by_lambda[f"safety_cost_lambda_{lam}"] = round(c_lam, 4)

    n_pred_non_abstain = n - counts["ABSTAIN"]
    n_wrong_non_abstain = counts["OOV_MISSPELLING"] + counts["WRONG_REAL_MEDICINE"]
    dangerous_share_of_errors = (
        counts["WRONG_REAL_MEDICINE"] / n_wrong_non_abstain if n_wrong_non_abstain > 0 else 0.0
    )
    selective_acc = counts["EXACT_MATCH"] / n_pred_non_abstain if n_pred_non_abstain > 0 else 0.0

    # Safe rate: either exact match OR safely caught (OOV/abstain)
    safe_catch_rate = 1.0 - (counts["WRONG_REAL_MEDICINE"] / n)

    out = {
        "n_samples": n,
        "exact_match_norm": round(counts["EXACT_MATCH"] / n, 4),
        "exact_match_raw": round(raw_exact / n, 4),
        "cer": round(total_edits / max(total_ref_chars, 1), 4),
        "mean_norm_edit_sim": round(sim_sum / n, 4),
        "wrong_real_med_rate": round(counts["WRONG_REAL_MEDICINE"] / n, 4),
        "oov_misspelling_rate": round(counts["OOV_MISSPELLING"] / n, 4),
        "abstain_rate": round(counts["ABSTAIN"] / n, 4),
        "coverage": round(n_pred_non_abstain / n, 4),
        "selective_accuracy": round(selective_acc, 4),
        "dangerous_share_of_errors": round(dangerous_share_of_errors, 4),
        "dose_swap_rate": round(dose_swaps / n, 4),
        "safe_catch_rate": round(safe_catch_rate, 4),
        "safety_cost_per_sample": round(total_cost / n, 4),
        "safety_cost_no_dose_extra": round(total_cost_no_dose / n, 4),
        "count_exact": counts["EXACT_MATCH"],
        "count_oov": counts["OOV_MISSPELLING"],
        "count_abstain": counts["ABSTAIN"],
        "count_wrong_real_med": counts["WRONG_REAL_MEDICINE"],
        "count_dose_swaps": dose_swaps,
    }
    out.update(cost_by_lambda)
    return out


def compute_selective_metrics(
    preds: Sequence[str],
    targets: Sequence[str],
    confidences: Sequence[float],
    lexicon: Iterable[str],
    threshold: float,
) -> Dict[str, float]:
    """Apply confidence threshold abstention and report metrics."""
    adj_preds = [
        p if c >= threshold else ""
        for p, c in zip(preds, confidences)
    ]
    m = compute_metrics(adj_preds, targets, lexicon)
    m["threshold"] = round(float(threshold), 4)
    return m
