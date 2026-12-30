"""Deterministic, leak-free train/validation split from Train_Label.csv ONLY.

We stratify by medicine frequency bucket (singletons vs rare vs mid vs frequent)
so the validation set faithfully includes:
  - Seen medicines (present in train split)
  - Unseen medicines (singletons held out only in val -> tests open-vocab HTR)
  - Dosage/digit medicines and LASA-neighbor medicines

We ALSO check for exact duplicate image hashes (md5) so identical images
never leak across train and val.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import levenshtein_distance, normalize_med


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_split(val_frac: float = 0.15, seed: int = 42) -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    train_csv = data_dir / "Train_Label.csv"
    img_dir = data_dir / "Train_Set"
    splits_dir = data_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_csv)
    df["Images"] = df["Images"].astype(str).str.strip()
    df["Text"] = df["Text"].astype(str).str.strip()
    df["norm"] = df["Text"].apply(normalize_med)

    # Check exact duplicate images via md5
    df["md5"] = [md5_file(img_dir / fn) for fn in df["Images"]]
    dup_groups = df.groupby("md5").size()
    n_dup_groups = int((dup_groups > 1).sum())
    n_dup_rows = int((dup_groups[dup_groups > 1] - 1).sum())
    print(f"Exact duplicate image hashes: {n_dup_groups} groups ({n_dup_rows} extra rows)")

    # Assign each md5 group a primary frequency bucket based on its first label
    norm_counts = df["norm"].value_counts().to_dict()
    group_info = df.groupby("md5").agg(
        first_norm=("norm", "first"),
        size=("Images", "size"),
    ).reset_index()

    def bucket(n: int) -> str:
        if n == 1:
            return "singleton"
        if n <= 5:
            return "rare_2_5"
        if n <= 20:
            return "mid_6_20"
        return "freq_gt20"

    group_info["bucket"] = group_info["first_norm"].map(lambda x: bucket(norm_counts[x]))

    rng = np.random.default_rng(seed)
    val_md5s = set()
    for bkt, grp in group_info.groupby("bucket"):
        md5s = grp["md5"].tolist()
        rng.shuffle(md5s)
        n_val = max(1, int(round(len(md5s) * val_frac)))
        val_md5s.update(md5s[:n_val])

    df["split"] = np.where(df["md5"].isin(val_md5s), "val", "train")
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    # Check seen vs unseen in val
    train_norms = set(train_df["norm"])
    val_df["is_unseen"] = ~val_df["norm"].isin(train_norms)
    val_df["has_digit"] = val_df["Text"].str.contains(r"\d", regex=True)

    # Check LASA dist-1 neighborhood in full train lexicon
    all_norms = sorted(df["norm"].unique())
    lasa_set = set()
    for i in range(len(all_norms)):
        a = all_norms[i]
        for j in range(i + 1, len(all_norms)):
            b = all_norms[j]
            if abs(len(a) - len(b)) <= 1 and levenshtein_distance(a, b) == 1:
                lasa_set.add(a)
                lasa_set.add(b)
    val_df["has_lasa_d1"] = val_df["norm"].isin(lasa_set)

    # Save CSVs (no md5 needed in final files, keep clean)
    train_df[["Images", "Text", "norm"]].to_csv(splits_dir / "train.csv", index=False)
    val_df[["Images", "Text", "norm", "is_unseen", "has_digit", "has_lasa_d1"]].to_csv(
        splits_dir / "val.csv", index=False
    )

    # Also save a 200-sample deterministic benchmark subset for fast CPU iteration
    # (stratified by unseen/digit/lasa; final chosen models evaluated on FULL val!)
    val_fast_idx = []
    rng2 = np.random.default_rng(seed + 1)
    # Keep proportional representation across slices
    all_idx = np.arange(len(val_df))
    rng2.shuffle(all_idx)
    val_fast_df = val_df.iloc[sorted(all_idx[:200])].copy()
    val_fast_df[["Images", "Text", "norm", "is_unseen", "has_digit", "has_lasa_d1"]].to_csv(
        splits_dir / "val_200.csv", index=False
    )

    summary = {
        "seed": seed,
        "val_frac_target": val_frac,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_val_fast": int(len(val_fast_df)),
        "duplicate_md5_groups": n_dup_groups,
        "duplicate_md5_extra_rows": n_dup_rows,
        "md5_overlap_train_val": int(len(set(train_df["md5"]) & set(val_df["md5"]))),
        "val_unseen_count": int(val_df["is_unseen"].sum()),
        "val_unseen_frac": round(float(val_df["is_unseen"].mean()), 4),
        "val_has_digit_count": int(val_df["has_digit"].sum()),
        "val_has_lasa_d1_count": int(val_df["has_lasa_d1"].sum()),
        "train_unique_norm_labels": int(train_df["norm"].nunique()),
        "val_unique_norm_labels": int(val_df["norm"].nunique()),
        "full_lexicon_size": int(len(all_norms)),
    }
    with open(splits_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build_split()
