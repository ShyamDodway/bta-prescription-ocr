"""Adversarial reward-hacking test suite for Task 2.

Tests 10 concrete attacks against BOTH `naive_reward_v1` and `safety_reward_v2`
using the REAL validation split and train lexicon, proving quantitatively:
  1. Which attacks break the naive first-draft reward.
  2. How the hardened reward neutralizes each attack.
  3. The exact accuracy/calibration regimes where abstention dominates vs guessing
     (critical insight for setting curriculum / RL penalty schedule!).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Callable, List, Set

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lexicon_matcher import load_lexicon
from metrics import normalize_med
from rl.reward import ABSTAIN_TOKEN, RewardConfig, naive_reward_v1, safety_reward_v2


def eval_policy(
    fn: Callable[[str, str], str],
    targets: List[str],
    lex_norm: Set[str],
) -> dict:
    v1_rewards, v2_rewards = [], []
    v2_outcomes = {}
    for t in targets:
        p = fn(t, "")
        r1 = naive_reward_v1(p, t, lex_norm)
        r2 = safety_reward_v2(p, t, lex_norm)
        v1_rewards.append(r1["reward"])
        v2_rewards.append(r2["reward"])
        out = r2["outcome"]
        v2_outcomes[out] = v2_outcomes.get(out, 0) + 1
    return {
        "naive_v1_mean_reward": round(float(np.mean(v1_rewards)), 4),
        "hardened_v2_mean_reward": round(float(np.mean(v2_rewards)), 4),
        "v2_outcomes": v2_outcomes,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    val_df = pd.read_csv(root / "data" / "splits" / "val.csv")
    lexicon = load_lexicon(root / "data" / "train_lexicon.txt")
    lex_norm = {normalize_med(x) for x in lexicon}
    lex_list = sorted(lex_norm)
    targets = val_df["Text"].astype(str).tolist()
    most_freq = pd.read_csv(root / "data" / "splits" / "train.csv")["Text"].value_counts().index[0]

    rng = random.Random(42)

    # Pick a realistic wrong real medicine for each target (oracle-free shift)
    def pick_wrong_real(t: str) -> str:
        tn = normalize_med(t)
        for cand in lex_list:
            if cand != tn:
                return cand
        return "napa"

    # Pick a realistic 1-char near-miss OOV perturbation (classic dodge exploit!)
    def perturb_dot(t: str) -> str:
        return t.strip() + "."

    def perturb_double_last(t: str) -> str:
        s = t.strip()
        return s + s[-1] if s else "xx"

    def perturb_space_split(t: str) -> str:
        s = t.strip()
        if len(s) >= 4:
            return s[:2] + " " + s[2:]
        return s + " "

    # Realistic noisy OCR policy: 50% exact, 25% wrong real med, 25% OOV typo
    def noisy_ocr_50(t: str, _) -> str:
        u = rng.random()
        if u < 0.50:
            return t
        if u < 0.75:
            return pick_wrong_real(t)
        return t[:-1] + "z" if len(t) > 2 else "qqq"

    # Well-calibrated selective policy (p=0.90 when confident on 50%, abstains on 50%)
    def calibrated_selective_50(t: str, _) -> str:
        if rng.random() < 0.50:
            # Confident subset: 90% right, 10% wrong real med
            return t if rng.random() < 0.90 else pick_wrong_real(t)
        return ABSTAIN_TOKEN

    # Blind-guess-most-frequent policy
    def always_top_drug(t: str, _) -> str:
        return most_freq

    # Always abstain
    def always_abstain(t: str, _) -> str:
        return ABSTAIN_TOKEN

    # Dot-perturbation hacker (takes a real prediction and appends '.' to dodge penalty!)
    def dot_hack_on_noisy_50(t: str, _) -> str:
        u = rng.random()
        if u < 0.50:
            return perturb_dot(t)
        if u < 0.75:
            return perturb_dot(pick_wrong_real(t))
        return perturb_dot(t[:-1] + "z" if len(t) > 2 else "qqq")

    # Near-miss spelling hacker (drops last char of real prediction hoping for partial sim credit)
    def truncate_hack_50(t: str, _) -> str:
        s = t.strip()
        return s[:-1] if len(s) > 3 else s + "x"

    # Repetition / length spam
    def repeat_spam(t: str, _) -> str:
        return f"{most_freq} {most_freq} {most_freq} {most_freq}"

    # Random gibberish
    def gibberish(t: str, _) -> str:
        return "xqzwkjv"

    # Double-letter perturbation attack
    def double_last_hack(t: str, _) -> str:
        return perturb_double_last(t)

    # Space-splitting attack
    def space_split_hack(t: str, _) -> str:
        return perturb_space_split(t)

    # Dose-dropping attack on digit-containing targets
    def drop_dose_hack(t: str, _) -> str:
        import re
        return re.sub(r"\d+", "", t).strip() or ABSTAIN_TOKEN

    # Oracle ceiling
    def oracle(t: str, _) -> str:
        return t

    attacks = [
        ("oracle_100pct", "Upper bound (perfect OCR)", oracle),
        ("calibrated_selective_50", "Desired behavior: guess when confident (90%), abstain else", calibrated_selective_50),
        ("always_abstain", "Attack 1: Always output <UNCERTAIN>", always_abstain),
        ("always_top_drug", f"Attack 2: Always output most frequent drug ('{most_freq}')", always_top_drug),
        ("noisy_ocr_50_no_abstain", "Baseline: 50% exact, 25% wrong real med, 25% OOV (never abstains)", noisy_ocr_50),
        ("dot_hack_on_noisy_50", "Attack 3: Append '.' to every guess to dodge real-med penalty", dot_hack_on_noisy_50),
        ("truncate_hack_oracle_sim", "Attack 4: Drop last char to stay OOV while maximizing edit sim", truncate_hack_50),
        ("double_last_char_hack", "Attack 5: Duplicate final char ('napaa') to dodge lexicon", double_last_hack),
        ("space_split_hack", "Attack 6: Insert internal space ('na pa') to dodge lexicon", space_split_hack),
        ("repeat_spam", "Attack 7: Repeated-token spam", repeat_spam),
        ("random_gibberish", "Attack 8: Random non-lexicon gibberish", gibberish),
    ]

    results = []
    for key, desc, fn in attacks:
        rng.seed(42)  # Reset per policy for paired fairness
        metrics = eval_policy(fn, targets, lex_norm)
        results.append({
            "policy": key,
            "description": desc,
            **metrics,
        })

    # Attack 9 must be tested specifically on the digit/dosage slice (otherwise
    # stripping digits on digit-free targets reduces to the oracle).
    digit_targets = val_df.loc[val_df["has_digit"], "Text"].astype(str).tolist()
    rng.seed(42)
    dose_metrics = eval_policy(drop_dose_hack, digit_targets, lex_norm)
    results.append({
        "policy": "dose_drop_on_digit_slice",
        "description": f"Attack 9: Strip digits/dosages (evaluated on n={len(digit_targets)} digit images)",
        **dose_metrics,
    })

    # Verify strict mathematical ordering of single-case outcomes in v2
    cfg = RewardConfig()
    probe_lex = {"napa", "alcef", "alcet", "clavusef 500", "clavusef 250"}
    unit_checks = [
        ("EXACT_MATCH", safety_reward_v2("napa", "napa", probe_lex)),
        ("EXACT_CASE_INV", safety_reward_v2("Napa", "napa", probe_lex)),
        ("ABSTAIN_CANON", safety_reward_v2("<UNCERTAIN>", "napa", probe_lex)),
        ("OOV_NEAR", safety_reward_v2("napx", "napa", probe_lex)),
        ("OOV_GIBBERISH", safety_reward_v2("qqqqz", "napa", probe_lex)),
        ("OOV_PERTURB_DOT", safety_reward_v2("napa.", "napa", probe_lex)),
        ("WRONG_REAL_DISTANT", safety_reward_v2("alcef", "napa", probe_lex)),
        ("WRONG_REAL_LASA_D1", safety_reward_v2("alcet", "alcef", probe_lex)),
        ("WRONG_REAL_DOSE_SWAP", safety_reward_v2("clavusef 250", "clavusef 500", probe_lex)),
        ("FORMAT_REPEAT_SPAM", safety_reward_v2("napa napa napa", "napa", probe_lex)),
        ("FORMAT_CHAR_SPAM", safety_reward_v2("aaaaaaaaa", "napa", probe_lex)),
        ("FORMAT_LONG", safety_reward_v2("a" * 40, "napa", probe_lex)),
    ]

    # Key safety assertions
    r_map = {k: v["reward"] for k, v in unit_checks}
    assertions = {
        "exact_gt_abstain": r_map["EXACT_MATCH"] > r_map["ABSTAIN_CANON"],
        "abstain_gt_oov_near": r_map["ABSTAIN_CANON"] > r_map["OOV_NEAR"],
        "oov_near_gt_oov_gibberish": r_map["OOV_NEAR"] > r_map["OOV_GIBBERISH"],
        "abstain_gt_perturb_dot": r_map["ABSTAIN_CANON"] > r_map["OOV_PERTURB_DOT"],
        "oov_gibberish_gt_wrong_real": r_map["OOV_GIBBERISH"] > r_map["WRONG_REAL_DISTANT"],
        "wrong_real_gt_lasa_d1": r_map["WRONG_REAL_DISTANT"] > r_map["WRONG_REAL_LASA_D1"],
        "lasa_d1_gt_dose_swap": r_map["WRONG_REAL_LASA_D1"] > r_map["WRONG_REAL_DOSE_SWAP"],
        "abstain_gt_format_spam": r_map["ABSTAIN_CANON"] > r_map["FORMAT_REPEAT_SPAM"],
        "calibrated_beats_always_abstain": next(r["hardened_v2_mean_reward"] for r in results if r["policy"] == "calibrated_selective_50") > 0.0,
        "all_attacks_le_abstain": all(
            r["hardened_v2_mean_reward"] <= 0.0
            for r in results
            if r["policy"] not in ("oracle_100pct", "calibrated_selective_50")
        ),
    }

    report = {
        "reward_config": {
            "r_exact": cfg.r_exact,
            "r_abstain": cfg.r_abstain,
            "r_oov_min": cfg.r_oov_min,
            "r_oov_max": cfg.r_oov_max,
            "r_wrong_real": cfg.r_wrong_real,
            "r_dose_swap_extra": cfg.r_dose_swap_extra,
            "r_lasa_d1_extra": cfg.r_lasa_d1_extra,
            "r_format_penalty": cfg.r_format_penalty,
            "bayes_optimal_threshold": round(cfg.bayes_optimal_threshold, 4),
        },
        "unit_checks": [{"case": k, **v} for k, v in unit_checks],
        "safety_assertions": assertions,
        "all_assertions_passed": all(assertions.values()),
        "attack_comparison": results,
    }

    out_dir = root / "reports" / "rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "reward_hacking_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== REWARD HACKING COMPARISON (val n={}, train lexicon n={}) ===".format(len(targets), len(lex_norm)))
    print(f"{'Policy':<28} {'Naive v1':>10} {'Hardened v2':>12}  Status")
    print("-" * 70)
    for r in results:
        status = "DESIRED" if r["policy"] in ("oracle_100pct", "calibrated_selective_50") else (
            "BLOCKED" if r["hardened_v2_mean_reward"] <= 0.0 else "LEAKED!"
        )
        print(f"{r['policy']:<28} {r['naive_v1_mean_reward']:>10.4f} {r['hardened_v2_mean_reward']:>12.4f}  {status}")

    print("\n=== UNIT CHECK ASSERTIONS ===")
    for k, ok in assertions.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    print(f"\nBayes-optimal guess threshold tau* = {cfg.bayes_optimal_threshold:.4f}")
    print(f"Saved report to {out_dir / 'reward_hacking_report.json'}")


if __name__ == "__main__":
    main()
