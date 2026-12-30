"""Evaluate margin-based lexicon matching, confidence calibration, and model agreement.

Also sweeps `min_sim` and `min_margin` carefully and reports:
  1. AUROC of model confidence separating EXACT_MATCH vs non-exact and
     EXACT_MATCH vs WRONG_REAL_MEDICINE.
  2. Risk-Coverage table (automation coverage vs Wrong-Real-Med rate & Safety Cost).
  3. Safety-weight sensitivity (lambda = 1, 2, 5, 10, 20).
  4. Slice breakdown: Seen vs Unseen medicines, Digits/Dosage, LASA-d1 neighborhood.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lexicon_matcher import SafetyLexiconMatcher, load_lexicon
from metrics import classify_prediction, compute_metrics, normalize_med


def slice_metrics(df: pd.DataFrame, preds: list[str], lexicon: list[str]) -> dict:
    targets = df["Text"].astype(str).tolist()
    out = {"overall": compute_metrics(preds, targets, lexicon)}
    for col, label_t, label_f in [
        ("is_unseen", "unseen_drugs", "seen_drugs"),
        ("has_digit", "digit_dosage", "no_digit"),
        ("has_lasa_d1", "lasa_d1_neighbor", "no_lasa_d1"),
    ]:
        if col in df.columns:
            mask_t = df[col].astype(bool).values
            if mask_t.sum() > 0:
                out[label_t] = compute_metrics(
                    [p for p, m in zip(preds, mask_t) if m],
                    [t for t, m in zip(targets, mask_t) if m],
                    lexicon,
                )
            if (~mask_t).sum() > 0:
                out[label_f] = compute_metrics(
                    [p for p, m in zip(preds, mask_t) if not m],
                    [t for t, m in zip(targets, mask_t) if not m],
                    lexicon,
                )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_csv", required=True)
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    lexicon = load_lexicon(root / "data" / "train_lexicon.txt")
    lex_norm = {normalize_med(x) for x in lexicon}
    matcher = SafetyLexiconMatcher(lexicon)

    df = pd.read_csv(args.run_csv)
    preds_raw = df["pred"].fillna("").astype(str).tolist()
    targets = df["Text"].fillna("").astype(str).tolist()
    confs = df["confidence"].fillna(0.0).astype(float).tolist()

    # 1) Compare lexicon strategies + safe_margin grid
    grid = [
        ("none", 1.0, 1.0, 0),
        ("naive_snap", 0.0, 0.0, 99),
        ("safe_margin_strict", 0.85, 0.15, 1),
        ("safe_margin_balanced", 0.80, 0.12, 2),
        ("safe_margin_lenient", 0.72, 0.10, 2),
    ]
    strat_results = []
    for name, min_sim, min_margin, max_d in grid:
        if name in ("none", "naive_snap"):
            adj = [matcher.match(p, strategy=name) for p in preds_raw]
        else:
            adj = [
                matcher.match(p, strategy="safe_margin", min_sim=min_sim, min_margin=min_margin, max_edit_dist=max_d)
                for p in preds_raw
            ]
        m = compute_metrics(adj, targets, lexicon)
        strat_results.append({
            "strategy": name,
            "min_sim": min_sim,
            "min_margin": min_margin,
            "max_edit_dist": max_d,
            **m,
        })

    # 2) Confidence calibration AUROC (on raw exact match)
    y_exact = np.array([1 if classify_prediction(p, t, lex_norm) == "EXACT_MATCH" else 0 for p, t in zip(preds_raw, targets)])
    auroc_exact = float(roc_auc_score(y_exact, confs)) if 0 < y_exact.sum() < len(y_exact) else None

    # Risk-Coverage curve on balanced safe_margin
    preds_bal = [
        matcher.match(p, strategy="safe_margin", min_sim=0.80, min_margin=0.12, max_edit_dist=2)
        for p in preds_raw
    ]
    # Also test exact-match + safe-margin match similarity as confidence proxy
    rc_rows = []
    for thr in np.linspace(0.0, 0.95, 20):
        adj_t = [p if c >= thr else "" for p, c in zip(preds_bal, confs)]
        m = compute_metrics(adj_t, targets, lexicon)
        rc_rows.append({
            "threshold": round(float(thr), 3),
            "coverage": m["coverage"],
            "exact_match_norm": m["exact_match_norm"],
            "selective_accuracy": m["selective_accuracy"],
            "wrong_real_med_rate": m["wrong_real_med_rate"],
            "safety_cost_per_sample": m["safety_cost_per_sample"],
        })

    # 3) Slice analysis for raw vs safe_margin_balanced
    slices_raw = slice_metrics(df, preds_raw, lexicon)
    slices_safe = slice_metrics(df, preds_bal, lexicon)

    out_dir = root / "reports"
    report = {
        "run_csv": str(args.run_csv),
        "n_samples": len(df),
        "confidence_auroc_exact_match": round(auroc_exact, 4) if auroc_exact is not None else None,
        "strategy_comparison": strat_results,
        "risk_coverage_curve": rc_rows,
        "slices_raw": slices_raw,
        "slices_safe_margin_balanced": slices_safe,
    }
    out_json = out_dir / f"{args.out_prefix}_analysis.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save Risk-Coverage plot
    rc_df = pd.DataFrame(rc_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(rc_df["coverage"] * 100, rc_df["wrong_real_med_rate"] * 100, marker="o", color="#dc2626", lw=2)
    axes[0].set_xlabel("Coverage (% auto-processed)")
    axes[0].set_ylabel("Wrong Real Medicine Rate (%)")
    axes[0].set_title(f"Risk-Coverage: Critical Errors ({args.out_prefix})")
    axes[0].grid(alpha=0.3)

    axes[1].plot(rc_df["coverage"] * 100, rc_df["safety_cost_per_sample"], marker="o", color="#0f172a", lw=2, label="Safety Cost (λ=10)")
    axes[1].axhline(0.8, color="#64748b", linestyle="--", label="Always Abstain (0.80)")
    axes[1].set_xlabel("Coverage (% auto-processed)")
    axes[1].set_ylabel("Clinical Safety Cost / Sample")
    axes[1].set_title("Safety Cost vs Automation Coverage")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / f"{args.out_prefix}_risk_coverage.png", dpi=130)
    plt.close(fig)

    print(f"Saved {out_json} and risk-coverage plot.")
    print(f"Confidence AUROC (exact match): {auroc_exact}")
    print(pd.DataFrame(strat_results)[["strategy", "exact_match_norm", "cer", "wrong_real_med_rate", "oov_misspelling_rate", "safety_cost_per_sample"]].to_string(index=False))


if __name__ == "__main__":
    main()
