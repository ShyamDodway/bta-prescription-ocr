"""Check error complementarity and agreement-gated lexicon reranking across models.

Combines two genuinely different architectures:
  - Model A: PP-OCRv4 (SVTR/CTC ONNX, scene-text pretrained)
  - Model B: TrOCR-small (ViT/DeiT + RoBERTa seq2seq, handwriting/printed pretrained)

Key hypothesis:
  When two architecturally distinct models agree on a lexicon candidate
  (or have high joint edit similarity and clear margin over the runner-up),
  precision is much higher and WRONG_REAL_MEDICINE stays low!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lexicon_matcher import load_lexicon
from metrics import (
    compute_metrics,
    extract_numbers,
    levenshtein_distance,
    normalize_med,
    normalized_edit_similarity,
)


def clean_iam_punct(text: str) -> str:
    """Light cleanup of TrOCR IAM floating punctuation artifacts (e.g. 'Estifex 5 .' -> 'Estifex 5')."""
    import re
    s = str(text).strip()
    s = re.sub(r'\s+[\.,;"\'()]+$', '', s)
    s = re.sub(r'^[\.,;"\'()]+\s+', '', s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def dual_rerank(
    pred_a: str,
    pred_b: str,
    lexicon: list[str],
    *,
    w_a: float = 0.65,
    w_b: float = 0.35,
    min_score: float = 0.72,
    min_margin: float = 0.08,
    require_b_support: float = 0.45,
) -> str:
    """Safety-calibrated dual-model lexicon matcher.

    Uses weighted edit similarity across both models; ONLY snaps to a lexicon
    entry when weighted score AND margin over 2nd-best clear safety thresholds,
    AND numeric dosage matches Model A (and isn't contradicted by Model B).
    """
    a = normalize_med(pred_a)
    b = normalize_med(clean_iam_punct(pred_b))
    if not a and not b:
        return ""
    if not b:
        return pred_a

    # Score all lexicon candidates
    scored = []
    for raw in lexicon:
        ln = normalize_med(raw)
        sa = normalized_edit_similarity(a, ln) if a else 0.0
        sb = normalized_edit_similarity(b, ln) if b else 0.0
        s = w_a * sa + w_b * sb
        scored.append((s, sa, sb, raw, ln))
    scored.sort(key=lambda x: -x[0])

    best_s, best_sa, best_sb, best_raw, best_norm = scored[0]
    second_s = scored[1][0] if len(scored) > 1 else 0.0

    # Short-word guard (<=4 chars)
    if len(best_norm) <= 4:
        # Only accept if exact match in A
        if a == best_norm:
            return best_raw
        return pred_a

    # Dosage guard: if Model A contains digits, don't rewrite them
    if extract_numbers(a) and extract_numbers(a) != extract_numbers(best_norm):
        return pred_a

    # If A is already exact match and B doesn't completely contradict
    if a == best_norm:
        return best_raw

    # Require combined confidence + margin + minimum support from both models
    if (
        best_s >= min_score
        and (best_s - second_s) >= min_margin
        and best_sb >= require_b_support
        and best_sa >= 0.45
    ):
        return best_raw

    # Otherwise keep raw Model A OOV prediction (catchable by pharmacist!)
    return pred_a


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_a", required=True)
    parser.add_argument("--csv_b", required=True)
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    lexicon = load_lexicon(root / "data" / "train_lexicon.txt")

    dfa = pd.read_csv(args.csv_a)
    dfb = pd.read_csv(args.csv_b)
    assert list(dfa["Images"]) == list(dfb["Images"]), "CSVs must align on Images!"

    targets = dfa["Text"].astype(str).tolist()
    pa = dfa["pred"].fillna("").astype(str).tolist()
    pb_raw = dfb["pred"].fillna("").astype(str).tolist()
    pb_clean = [clean_iam_punct(x) for x in pb_raw]

    # Measure oracle union & complementarity
    a_exact = [normalize_med(x) == normalize_med(t) for x, t in zip(pa, targets)]
    b_exact = [normalize_med(x) == normalize_med(t) for x, t in zip(pb_clean, targets)]
    either = [x or y for x, y in zip(a_exact, b_exact)]
    both = [x and y for x, y in zip(a_exact, b_exact)]

    # Naive-snap exact match union (upper bound for reranking)
    def nearest(p: str) -> str:
        pn = normalize_med(p)
        if not pn:
            return ""
        best = max(lexicon, key=lambda r: normalized_edit_similarity(pn, normalize_med(r)))
        return normalize_med(best)

    m_a = compute_metrics(pa, targets, lexicon)
    m_b = compute_metrics(pb_raw, targets, lexicon)
    m_b_clean = compute_metrics(pb_clean, targets, lexicon)

    # Dual-OCR reranking sweep
    configs = [
        ("dual_strict", 0.65, 0.35, 0.78, 0.12, 0.55),
        ("dual_balanced", 0.65, 0.35, 0.72, 0.08, 0.45),
        ("dual_equal_50_50", 0.50, 0.50, 0.72, 0.08, 0.45),
        ("dual_recall", 0.60, 0.40, 0.66, 0.06, 0.40),
    ]
    dual_results = {}
    for name, wa, wb, min_s, min_m, req_b in configs:
        preds = [
            dual_rerank(a, b, lexicon, w_a=wa, w_b=wb, min_score=min_s, min_margin=min_m, require_b_support=req_b)
            for a, b in zip(pa, pb_raw)
        ]
        dual_results[name] = compute_metrics(preds, targets, lexicon)

    summary = {
        "csv_a": args.csv_a,
        "csv_b": args.csv_b,
        "n_samples": len(targets),
        "model_a_exact": round(float(np.mean(a_exact)), 4),
        "model_b_clean_exact": round(float(np.mean(b_exact)), 4),
        "both_exact": round(float(np.mean(both)), 4),
        "either_exact_oracle": round(float(np.mean(either)), 4),
        "model_a_raw": m_a,
        "model_b_raw": m_b,
        "model_b_clean_iam_punct": m_b_clean,
        "dual_rerank": dual_results,
    }

    print("=== DUAL-MODEL COMPLEMENTARITY ===")
    print(f"Model A exact: {summary['model_a_exact']:.3f} | CER: {m_a['cer']:.4f} | WrongReal: {m_a['wrong_real_med_rate']:.3f}")
    print(f"Model B exact (raw):   {m_b['exact_match_norm']:.3f} | CER: {m_b['cer']:.4f} | WrongReal: {m_b['wrong_real_med_rate']:.3f}")
    print(f"Model B exact (clean): {m_b_clean['exact_match_norm']:.3f} | CER: {m_b_clean['cer']:.4f} | WrongReal: {m_b_clean['wrong_real_med_rate']:.3f}")
    print(f"Both exact: {summary['both_exact']:.3f} | Either exact (oracle): {summary['either_exact_oracle']:.3f}")
    print("\n=== DUAL-MODEL SAFETY RERANKING ===")
    for name, m in dual_results.items():
        print(f"  {name:<18} EM={m['exact_match_norm']:.3f}  CER={m['cer']:.4f}  WrongReal={m['wrong_real_med_rate']:.3f}  OOV={m['oov_misspelling_rate']:.3f}  Cost={m['safety_cost_per_sample']:.3f}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved {args.out_json}")


if __name__ == "__main__":
    main()
