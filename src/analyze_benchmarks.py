"""Analyze all completed benchmark runs: lexicon ablations, slices, and plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lexicon_matcher import SafetyLexiconMatcher, load_lexicon
from metrics import classify_prediction, compute_metrics, normalize_med


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    runs_dir = root / "reports" / "runs"
    out_dir = root / "reports"
    lexicon = load_lexicon(root / "data" / "train_lexicon.txt")
    lex_norm = {normalize_med(x) for x in lexicon}
    matcher = SafetyLexiconMatcher(lexicon)

    json_files = sorted(runs_dir.glob("*.json"))
    if not json_files:
        print("No benchmark runs found.")
        return

    rows = []
    lex_ablation_rows = []
    for jf in json_files:
        meta_obj = json.loads(jf.read_text(encoding="utf-8"))
        csv_path = jf.with_suffix(".csv")
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        preds_raw = df["pred"].fillna("").astype(str).tolist()
        targets = df["Text"].fillna("").astype(str).tolist()
        confs = df["confidence"].fillna(0.0).astype(float).tolist()

        # Evaluate raw + lexicon strategies
        for strat in ("none", "naive_snap", "safe_margin"):
            adj = [matcher.match(p, strategy=strat) for p in preds_raw]
            m = compute_metrics(adj, targets, lexicon)
            lex_ablation_rows.append({
                "tag": meta_obj["tag"],
                "split": meta_obj["split"],
                "strategy": strat,
                **m,
            })

        m_raw = compute_metrics(preds_raw, targets, lexicon)
        rows.append({
            "tag": meta_obj["tag"],
            "split": meta_obj["split"],
            "model_family": meta_obj["meta"]["model_family"],
            "params": meta_obj["meta"]["approx_params"],
            "ms_per_img": meta_obj["meta"]["ms_per_img"],
            "peak_rss_mb": meta_obj["meta"]["peak_rss_mb"],
            "exact_match_norm": m_raw["exact_match_norm"],
            "exact_match_raw": m_raw["exact_match_raw"],
            "cer": m_raw["cer"],
            "mean_norm_edit_sim": m_raw["mean_norm_edit_sim"],
            "wrong_real_med_rate": m_raw["wrong_real_med_rate"],
            "oov_misspelling_rate": m_raw["oov_misspelling_rate"],
            "dose_swap_rate": m_raw["dose_swap_rate"],
            "dangerous_share_of_errors": m_raw["dangerous_share_of_errors"],
            "safety_cost_per_sample": m_raw["safety_cost_per_sample"],
            "safety_cost_lambda_2": m_raw["safety_cost_lambda_2"],
            "safety_cost_lambda_5": m_raw["safety_cost_lambda_5"],
            "safety_cost_lambda_10": m_raw["safety_cost_lambda_10"],
            "safety_cost_lambda_20": m_raw["safety_cost_lambda_20"],
        })

    summary_df = pd.DataFrame(rows).sort_values(["split", "safety_cost_per_sample"])
    ablation_df = pd.DataFrame(lex_ablation_rows)

    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    ablation_df.to_csv(out_dir / "lexicon_ablation.csv", index=False)

    print("=== RAW MODEL COMPARISON ===")
    print(summary_df[["tag", "split", "exact_match_norm", "cer", "wrong_real_med_rate", "oov_misspelling_rate", "safety_cost_per_sample", "ms_per_img"]].to_string(index=False))

    print("\n=== LEXICON STRATEGY ABLATION ===")
    print(ablation_df[["tag", "split", "strategy", "exact_match_norm", "wrong_real_med_rate", "oov_misspelling_rate", "safety_cost_per_sample"]].to_string(index=False))

    # Plot comparison for primary split (prefer val_200 if multiple, else val)
    for split_name in sorted(summary_df["split"].unique()):
        sub = summary_df[summary_df["split"] == split_name].copy()
        if len(sub) < 1:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        y = np.arange(len(sub))
        labels = sub["tag"].tolist()

        axes[0].barh(y, sub["exact_match_norm"] * 100, color="#2563eb", alpha=0.88)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=8.5)
        axes[0].set_xlabel("Exact Match % (higher is better)")
        axes[0].set_title(f"Exact Match ({split_name})")
        axes[0].invert_yaxis()

        axes[1].barh(y, sub["wrong_real_med_rate"] * 100, color="#dc2626", alpha=0.88, label="Wrong Real Med (critical)")
        axes[1].barh(y, sub["oov_misspelling_rate"] * 100, left=sub["wrong_real_med_rate"] * 100, color="#f59e0b", alpha=0.8, label="OOV Misspelling (catchable)")
        axes[1].set_yticks(y)
        axes[1].set_yticklabels([""] * len(labels))
        axes[1].set_xlabel("Error Rate %")
        axes[1].set_title("Error Severity Breakdown")
        axes[1].legend(fontsize=7.5, loc="lower right")
        axes[1].invert_yaxis()

        axes[2].barh(y, sub["safety_cost_per_sample"], color="#0f172a", alpha=0.88)
        axes[2].set_yticks(y)
        axes[2].set_yticklabels([""] * len(labels))
        axes[2].set_xlabel("Safety Cost / Sample (lower is better)")
        axes[2].set_title("Clinical Safety Cost (λ=10)")
        axes[2].invert_yaxis()

        plt.tight_layout()
        fig.savefig(out_dir / f"model_comparison_{split_name}.png", dpi=130)
        plt.close(fig)

    print(f"\nSaved benchmark_summary.csv, lexicon_ablation.csv, and plots to {out_dir}")


if __name__ == "__main__":
    main()
