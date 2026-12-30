"""Empirical RL / GRPO readiness diagnostic on the chosen OCR model.

Answers the key pre-training question before spending GPU hours:
  "Does RL actually have something to learn from on THIS model and data?"

Samples K completions per validation image from TrOCR-small-handwritten
(temperature sampling) and measures:
  - greedy pass@1 vs sampled pass@K exact match (headroom gap!)
  - greedy reward vs best-of-K reward vs mean-of-K reward
  - fraction of prompts with non-zero reward variance (GRPO signal!)
  - fraction of prompts in the "mixed_learnable" regime vs "all_correct" vs "all_wrong"
  - concrete example groups showing exact GRPO advantages
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lexicon_matcher import load_lexicon
from metrics import normalize_med
from preprocess import preprocess_image
from rl.env import PrescriptionOCREnv
from rl.reward import RewardConfig, safety_reward_v2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="microsoft/trocr-small-handwritten")
    parser.add_argument("--split", default="val_200")
    parser.add_argument("--n_images", type=int, default=50)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--preprocess", default="crop_unstretch")
    parser.add_argument("--aspect_boost", type=float, default=1.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    root = Path(__file__).resolve().parent.parent.parent
    split_csv = root / "data" / "splits" / f"{args.split}.csv"
    img_dir = root / "data" / "Train_Set"
    lexicon = load_lexicon(root / "data" / "train_lexicon.txt")
    lex_norm = {normalize_med(x) for x in lexicon}
    cfg = RewardConfig()

    df = pd.read_csv(split_csv)
    # Deterministic subsample across the full split (preserves unseen/digit/LASA mix)
    rng = np.random.default_rng(args.seed)
    pick = sorted(rng.choice(len(df), min(args.n_images, len(df)), replace=False).tolist())
    sub_df = df.iloc[pick].reset_index(drop=True)

    print(f"Loading model: {args.model_dir} ...", flush=True)
    processor = TrOCRProcessor.from_pretrained(args.model_dir)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_dir)
    model.eval()

    env = PrescriptionOCREnv(
        manifest_csv=split_csv,
        images_dir=img_dir,
        lexicon=lexicon,
        reward_cfg=cfg,
        shuffle=False,
    )

    records = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx, row in sub_df.iterrows():
            img_path = img_dir / str(row["Images"]).strip()
            target = str(row["Text"]).strip()
            with Image.open(img_path) as im:
                proc = preprocess_image(im, mode=args.preprocess, aspect_boost=args.aspect_boost)
            pixel_values = processor(images=proc, return_tensors="pt").pixel_values

            # 1) Greedy pass@1
            greedy_ids = model.generate(pixel_values, max_new_tokens=20, num_beams=1, do_sample=False)
            greedy_pred = processor.batch_decode(greedy_ids, skip_special_tokens=True)[0].strip()
            greedy_res = safety_reward_v2(greedy_pred, target, lex_norm, cfg)

            # 2) Stochastic group of K completions (temperature sampling)
            sample_ids = model.generate(
                pixel_values,
                max_new_tokens=20,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                num_return_sequences=args.k,
            )
            completions = [s.strip() for s in processor.batch_decode(sample_ids, skip_special_tokens=True)]

            orig_idx = pick[idx]
            grp = env.score_group(orig_idx, completions)

            n_unique = len({normalize_med(c) for c in completions})
            n_exact = sum(1 for o in grp["outcomes"] if o == "EXACT_MATCH")
            n_wrong_real = sum(1 for o in grp["outcomes"] if o == "WRONG_REAL_MEDICINE")
            n_oov = sum(1 for o in grp["outcomes"] if o in ("OOV_MISSPELLING", "OOV_PERTURBATION_HACK"))

            if n_exact == args.k:
                regime = "all_correct"
            elif 0 < n_exact < args.k:
                regime = "mixed_exact_and_wrong"
            elif n_wrong_real > 0 and n_oov > 0:
                regime = "mixed_wrong_real_and_oov"
            elif n_wrong_real == args.k:
                regime = "all_wrong_real"
            else:
                regime = "all_oov_or_other"

            records.append({
                "filename": str(row["Images"]).strip(),
                "target": target,
                "is_unseen": bool(row.get("is_unseen", False)),
                "has_lasa_d1": bool(row.get("has_lasa_d1", False)),
                "greedy_pred": greedy_pred,
                "greedy_outcome": greedy_res["outcome"],
                "greedy_reward": float(greedy_res["reward"]),
                "completions": completions,
                "outcomes": grp["outcomes"],
                "rewards": grp["rewards"],
                "advantages": grp["advantages"],
                "n_unique": n_unique,
                "n_exact_in_k": n_exact,
                "n_wrong_real_in_k": n_wrong_real,
                "std_reward": grp["std_reward"],
                "has_signal": grp["has_signal"],
                "pass_at_k_exact": n_exact > 0,
                "best_of_k_reward": max(grp["rewards"]),
                "mean_of_k_reward": grp["mean_reward"],
                "regime": regime,
            })

            if (idx + 1) % 10 == 0 or idx + 1 == len(sub_df):
                el = time.perf_counter() - t0
                print(f"  {idx+1}/{len(sub_df)} done ({el:.1f}s)", flush=True)

    # Aggregate statistics
    n = len(records)
    greedy_exact = sum(1 for r in records if r["greedy_outcome"] == "EXACT_MATCH") / n
    pass_at_k = sum(1 for r in records if r["pass_at_k_exact"]) / n
    frac_signal = sum(1 for r in records if r["has_signal"]) / n
    mean_std_r = float(np.mean([r["std_reward"] for r in records]))
    mean_unique = float(np.mean([r["n_unique"] for r in records]))
    mean_greedy_r = float(np.mean([r["greedy_reward"] for r in records]))
    mean_best_r = float(np.mean([r["best_of_k_reward"] for r in records]))
    mean_sample_r = float(np.mean([r["mean_of_k_reward"] for r in records]))

    regimes = {}
    for r in records:
        regimes[r["regime"]] = regimes.get(r["regime"], 0) + 1

    # Also measure oracle-selective reward upper bound on greedy predictions
    # (what happens if RL learns to abstain ONLY when greedy isn't exact!)
    n_greedy_wrong_real = sum(1 for r in records if r["greedy_outcome"] == "WRONG_REAL_MEDICINE")
    n_greedy_exact = sum(1 for r in records if r["greedy_outcome"] == "EXACT_MATCH")
    selective_ceiling = (n_greedy_exact * cfg.r_exact) / n  # abstain on all errors -> 0.0

    # Save interesting qualitative examples (prefer mixed groups with signal!)
    interesting = [r for r in records if r["regime"] in ("mixed_exact_and_wrong", "mixed_wrong_real_and_oov")]
    interesting.sort(key=lambda r: -r["std_reward"])
    examples = interesting[:8]

    report = {
        "model_dir": args.model_dir,
        "preprocess": args.preprocess,
        "aspect_boost": args.aspect_boost,
        "n_images": n,
        "k_samples": args.k,
        "temperature": args.temperature,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "metrics": {
            "greedy_pass_at_1_exact": round(greedy_exact, 4),
            "sampled_pass_at_k_exact": round(pass_at_k, 4),
            "headroom_gap_pass_k_minus_1": round(pass_at_k - greedy_exact, 4),
            "frac_groups_with_reward_variance": round(frac_signal, 4),
            "mean_group_reward_std": round(mean_std_r, 4),
            "mean_unique_completions_per_k": round(mean_unique, 2),
            "mean_greedy_reward": round(mean_greedy_r, 4),
            "mean_sampled_reward": round(mean_sample_r, 4),
            "mean_best_of_k_reward": round(mean_best_r, 4),
            "always_abstain_reward": 0.0,
            "greedy_wrong_real_count": n_greedy_wrong_real,
            "selective_abstention_ceiling_reward": round(selective_ceiling, 4),
        },
        "regime_counts": regimes,
        "top_signal_examples": examples,
    }

    out_dir = root / "reports" / "rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "grpo_readiness_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report["metrics"], indent=2))
    print("Regimes:", json.dumps(regimes, indent=2))
    print(f"Saved full report to {out_dir / 'grpo_readiness_report.json'}")

    del model, processor
    gc.collect()


if __name__ == "__main__":
    main()
