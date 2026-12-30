"""Exploratory Data Analysis for BTA Handwritten Prescription Medicine OCR.

Strictly reads ONLY Train_Label.csv and Train_Set/.
Never reads Test_Label_500.csv to prevent any data leakage.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def levenshtein(a: str, b: str) -> int:
    """Exact Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalize_text(s: str) -> str:
    """Case-insensitive whitespace-normalized form for analysis."""
    return re.sub(r"\s+", " ", str(s).strip()).lower()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    train_csv = data_dir / "Train_Label.csv"
    train_img_dir = data_dir / "Train_Set"
    out_dir = root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_csv)
    print("Columns:", list(df.columns))
    print("Shape:", df.shape)
    print("Nulls:\n", df.isna().sum())

    # Standardize column names locally for analysis
    df["Images"] = df["Images"].astype(str).str.strip()
    df["Text_raw"] = df["Text"].fillna("").astype(str)
    df["Text_strip"] = df["Text_raw"].str.strip()
    df["Text_norm"] = df["Text_strip"].apply(normalize_text)

    # Check duplicates & file matching
    dup_imgs = df["Images"].duplicated().sum()
    disk_files = {p.name for p in train_img_dir.iterdir() if p.is_file()}
    csv_files = set(df["Images"])
    missing_on_disk = sorted(csv_files - disk_files)
    extra_on_disk = sorted(disk_files - csv_files)

    # Check filename prefix/number ordering (possible writer/prescription ID clustering!)
    df["prefix"] = df["Images"].str.extract(r"^([A-Za-z]+)")
    df["num"] = pd.to_numeric(df["Images"].str.extract(r"(\d+)")[0], errors="coerce")

    # Label stats
    unique_raw = sorted(df["Text_strip"].unique())
    unique_norm = sorted(df["Text_norm"].unique())
    norm_counts = df["Text_norm"].value_counts()

    # Check casing variants mapping to same normalized label
    raw_by_norm = df.groupby("Text_norm")["Text_strip"].unique()
    case_variants = {k: list(v) for k, v in raw_by_norm.items() if len(v) > 1}

    # Check character set
    all_chars = Counter("".join(df["Text_strip"].tolist()))
    has_digit = int(df["Text_strip"].str.contains(r"\d", regex=True).sum())
    has_space = int(df["Text_strip"].str.contains(r"\s", regex=True).sum())
    has_punct = int(df["Text_strip"].str.contains(r"[^A-Za-z0-9\s]", regex=True).sum())
    non_ascii = [ch for ch in all_chars if ord(ch) > 127]

    # Sample label lengths
    lengths = df["Text_strip"].str.len()

    # Check image dimensions & modes across ALL train images
    widths, heights, modes = [], [], Counter()
    bad_images = []
    for fname in df["Images"]:
        p = train_img_dir / fname
        if not p.exists():
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
                modes[im.mode] += 1
        except Exception as e:
            bad_images.append((fname, str(e)))

    widths_arr = np.array(widths)
    heights_arr = np.array(heights)
    aspect_arr = widths_arr / np.maximum(heights_arr, 1)

    # Check near-collision (LASA) pairs inside the normalized lexicon
    d1_pairs = []
    d2_pairs = []
    n_u = len(unique_norm)
    for i in range(n_u):
        a = unique_norm[i]
        la = len(a)
        for j in range(i + 1, n_u):
            b = unique_norm[j]
            if abs(la - len(b)) > 2:
                continue
            d = levenshtein(a, b)
            if d == 1:
                d1_pairs.append((a, b))
            elif d == 2:
                d2_pairs.append((a, b))

    # Build frequency buckets
    freq_buckets = {
        "count_eq_1": int((norm_counts == 1).sum()),
        "count_eq_2": int((norm_counts == 2).sum()),
        "count_3_to_5": int(((norm_counts >= 3) & (norm_counts <= 5)).sum()),
        "count_6_to_10": int(((norm_counts >= 6) & (norm_counts <= 10)).sum()),
        "count_11_to_50": int(((norm_counts >= 11) & (norm_counts <= 50)).sum()),
        "count_gt_50": int((norm_counts > 50).sum()),
    }

    # Check if sequential image numbers tend to share the same label
    df_sorted = df.sort_values("num").reset_index(drop=True)
    same_as_prev = int((df_sorted["Text_norm"] == df_sorted["Text_norm"].shift(1)).sum())
    expected_random_same = float(((norm_counts / len(df)) ** 2).sum() * (len(df) - 1))

    # Save train-only lexicon (unique stripped original-case canonical forms)
    # Pick the most frequent casing variant for each normalized string
    canonical_map = {}
    for norm_label, grp in df.groupby("Text_norm"):
        canonical_map[norm_label] = grp["Text_strip"].value_counts().index[0]
    lexicon_path = data_dir / "train_lexicon.txt"
    with open(lexicon_path, "w", encoding="utf-8") as f:
        for norm_label in sorted(canonical_map):
            f.write(canonical_map[norm_label] + "\n")

    summary = {
        "num_rows": int(len(df)),
        "num_duplicate_filenames": int(dup_imgs),
        "missing_on_disk": missing_on_disk[:20],
        "num_missing_on_disk": len(missing_on_disk),
        "extra_on_disk": extra_on_disk[:20],
        "num_extra_on_disk": len(extra_on_disk),
        "num_bad_images": len(bad_images),
        "bad_images": bad_images[:10],
        "num_empty_labels": int((df["Text_strip"] == "").sum()),
        "num_leading_trailing_ws": int((df["Text_raw"] != df["Text_strip"]).sum()),
        "num_unique_raw_labels": len(unique_raw),
        "num_unique_norm_labels": len(unique_norm),
        "num_norm_labels_with_case_variants": len(case_variants),
        "sample_case_variants": dict(list(case_variants.items())[:15]),
        "filename_prefixes": df["prefix"].value_counts().to_dict(),
        "filename_num_min": float(df["num"].min()),
        "filename_num_max": float(df["num"].max()),
        "same_label_as_prev_num": same_as_prev,
        "expected_random_same_label": round(expected_random_same, 2),
        "freq_buckets": freq_buckets,
        "top_25_labels": norm_counts.head(25).to_dict(),
        "has_digit_rows": has_digit,
        "has_space_rows": has_space,
        "has_punct_rows": has_punct,
        "non_ascii_chars": non_ascii,
        "char_counts": dict(all_chars.most_common()),
        "label_len_stats": {
            "min": int(lengths.min()),
            "p50": float(lengths.median()),
            "p95": float(lengths.quantile(0.95)),
            "max": int(lengths.max()),
            "mean": round(float(lengths.mean()), 2),
        },
        "image_modes": dict(modes),
        "image_width_stats": {
            "min": int(widths_arr.min()),
            "p10": float(np.percentile(widths_arr, 10)),
            "p50": float(np.percentile(widths_arr, 50)),
            "p90": float(np.percentile(widths_arr, 90)),
            "max": int(widths_arr.max()),
        },
        "image_height_stats": {
            "min": int(heights_arr.min()),
            "p10": float(np.percentile(heights_arr, 10)),
            "p50": float(np.percentile(heights_arr, 50)),
            "p90": float(np.percentile(heights_arr, 90)),
            "max": int(heights_arr.max()),
        },
        "aspect_ratio_stats": {
            "min": round(float(aspect_arr.min()), 2),
            "p50": round(float(np.percentile(aspect_arr, 50)), 2),
            "p90": round(float(np.percentile(aspect_arr, 90)), 2),
            "max": round(float(aspect_arr.max()), 2),
        },
        "lexicon_lasa_dist1_count": len(d1_pairs),
        "lexicon_lasa_dist2_count": len(d2_pairs),
        "sample_lasa_dist1_pairs": d1_pairs[:30],
        "sample_lasa_dist2_pairs": d2_pairs[:30],
    }

    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save sample mosaic (24 diverse images: top frequent, digits, hyphens, rare)
    rng = np.random.default_rng(42)
    sample_indices = []
    # 6 random
    sample_indices.extend(rng.choice(len(df), 6, replace=False).tolist())
    # 6 with digits
    dig_idx = df.index[df["Text_strip"].str.contains(r"\d", regex=True)].tolist()
    sample_indices.extend(rng.choice(dig_idx, min(6, len(dig_idx)), replace=False).tolist())
    # 6 with punctuation / hyphen / space
    sp_idx = df.index[df["Text_strip"].str.contains(r"[-/\s]", regex=True)].tolist()
    sample_indices.extend(rng.choice(sp_idx, min(6, len(sp_idx)), replace=False).tolist())
    # 6 rare (count == 1)
    rare_norms = set(norm_counts[norm_counts == 1].index)
    rare_idx = df.index[df["Text_norm"].isin(rare_norms)].tolist()
    sample_indices.extend(rng.choice(rare_idx, min(6, len(rare_idx)), replace=False).tolist())

    fig, axes = plt.subplots(6, 4, figsize=(16, 12))
    for ax, idx in zip(axes.flat, sample_indices):
        row = df.iloc[idx]
        im_path = train_img_dir / row["Images"]
        if im_path.exists():
            im = Image.open(im_path).convert("RGB")
            ax.imshow(im)
            ax.set_title(f"{row['Images']} | {row['Text_strip']} ({im.size[0]}x{im.size[1]})", fontsize=9)
        ax.axis("off")
    plt.suptitle("Sample Training Crops (Random / Digits / Multi-word or Punct / Rare)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_dir / "eda_samples.png", dpi=130)
    plt.close(fig)

    # Label frequency & image size histograms
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(norm_counts.values, bins=40, color="#2563eb", alpha=0.85)
    axes[0].set_title(f"Label Frequency Distribution (n={len(unique_norm)} unique)")
    axes[0].set_xlabel("Samples per medicine")
    axes[0].set_ylabel("Number of medicines")
    axes[0].set_yscale("log")

    axes[1].hist(widths_arr, bins=30, color="#059669", alpha=0.85, label="Width")
    axes[1].hist(heights_arr, bins=30, color="#d97706", alpha=0.75, label="Height")
    axes[1].set_title("Image Dimensions (px)")
    axes[1].set_xlabel("Pixels")
    axes[1].legend()

    axes[2].hist(aspect_arr, bins=30, color="#7c3aed", alpha=0.85)
    axes[2].set_title("Image Aspect Ratio (W/H)")
    axes[2].set_xlabel("W / H")
    plt.tight_layout()
    fig.savefig(out_dir / "eda_distributions.png", dpi=130)
    plt.close(fig)

    print(json.dumps({
        k: summary[k]
        for k in [
            "num_rows", "num_unique_raw_labels", "num_unique_norm_labels",
            "num_norm_labels_with_case_variants", "num_missing_on_disk",
            "num_extra_on_disk", "num_empty_labels", "has_digit_rows",
            "has_space_rows", "has_punct_rows", "freq_buckets",
            "lexicon_lasa_dist1_count", "lexicon_lasa_dist2_count",
            "same_label_as_prev_num", "expected_random_same_label",
            "image_width_stats", "image_height_stats", "aspect_ratio_stats",
        ]
    }, indent=2))
    print(f"\nSaved lexicon to {lexicon_path} ({len(canonical_map)} entries)")
    print(f"Saved report to {out_dir / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
