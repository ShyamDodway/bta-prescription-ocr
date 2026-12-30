"""Generate publication-quality summary plots from real saved reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    full_rep = json.loads((ROOT / "reports" / "full_val_report.json").read_text(encoding="utf-8"))
    rh_rep = json.loads((ROOT / "reports" / "rl" / "reward_hacking_report.json").read_text(encoding="utf-8"))

    # --- Plot 1: Full val_666 comparison + lambda sensitivity + slices ---
    v666 = full_rep["val_666_full"]
    methods = [
        ("ppocr_raw", "PP-OCRv4 raw"),
        ("trocr_printed_raw", "TrOCR-printed raw"),
        ("ppocr_naive_snap", "PP-OCRv4 + naive_snap"),
        ("ppocr_safe_margin", "PP-OCRv4 + safe_margin"),
        ("dual_consensus_final", "Dual Consensus (final)"),
    ]
    labels = [lbl for _, lbl in methods]
    ems = [v666[k]["exact_match_norm"] * 100 for k, _ in methods]
    wrs = [v666[k]["wrong_real_med_rate"] * 100 for k, _ in methods]
    oovs = [v666[k]["oov_misspelling_rate"] * 100 for k, _ in methods]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    y = np.arange(len(methods))

    axes[0].barh(y, ems, color=["#64748b", "#64748b", "#ef4444", "#2563eb", "#059669"], alpha=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Exact Match % (higher is better)")
    axes[0].set_title("Full Validation (n=666): Exact Match")
    for i, v in enumerate(ems):
        axes[0].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8.5)
    axes[0].set_xlim(0, 68)

    axes[1].barh(y, wrs, color="#dc2626", alpha=0.9, label="Wrong Real Med (critical)")
    axes[1].barh(y, oovs, left=wrs, color="#f59e0b", alpha=0.75, label="OOV Misspelling (catchable)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(methods))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Error Rate %")
    axes[1].set_title("Error Breakdown (Safety Criticality)")
    axes[1].legend(fontsize=8, loc="lower right")

    # Lambda sensitivity curve (excluding naive_snap explosion or plotting log/clipped cleanly)
    lambdas = [1, 2, 5, 10, 20]
    for k, lbl, col, ls in [
        ("ppocr_raw", "PP-OCRv4 raw", "#64748b", "--"),
        ("trocr_printed_raw", "TrOCR-printed raw", "#94a3b8", ":"),
        ("ppocr_safe_margin", "PP-OCRv4 + safe_margin", "#2563eb", "-."),
        ("dual_consensus_final", "Dual Consensus (final)", "#059669", "-"),
    ]:
        ys = [v666[k][f"safety_cost_lambda_{lam}"] for lam in lambdas]
        axes[2].plot(lambdas, ys, marker="o", label=lbl, color=col, linestyle=ls, lw=2)
    axes[2].set_xlabel("Penalty Ratio λ (WrongReal / OOV cost)")
    axes[2].set_ylabel("Safety Cost / Sample (lower is better)")
    axes[2].set_title("Safety Cost Sensitivity (Dual wins all λ)")
    axes[2].legend(fontsize=7.8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(ROOT / "reports" / "final_validation_summary.png", dpi=135)
    plt.close(fig)

    # --- Plot 2: Reward Hacking Comparison (Naive v1 vs Hardened v2) ---
    ac = rh_rep["attack_comparison"]
    p_names = [x["policy"] for x in ac]
    v1 = [x["naive_v1_mean_reward"] for x in ac]
    v2 = [x["hardened_v2_mean_reward"] for x in ac]

    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    y = np.arange(len(p_names))
    h = 0.36
    ax.barh(y - h / 2, v1, height=h, color="#f97316", alpha=0.88, label="Naive Reward v1 (vulnerable)")
    ax.barh(y + h / 2, v2, height=h, color="#0f766e", alpha=0.90, label="Hardened Reward v2 (safety-aligned)")
    ax.axvline(0.0, color="#0f172a", lw=1.2, linestyle="--", label="Always-Abstain baseline (v2 = 0.0)")
    ax.set_yticks(y)
    ax.set_yticklabels(p_names, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Episode Reward")
    ax.set_title("Adversarial Reward-Hacking Suite (val n=666; dose_drop on digit slice n=27)")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(ROOT / "reports" / "rl" / "reward_hacking_comparison.png", dpi=135)
    plt.close(fig)

    print("Saved final_validation_summary.png and rl/reward_hacking_comparison.png")


if __name__ == "__main__":
    main()
