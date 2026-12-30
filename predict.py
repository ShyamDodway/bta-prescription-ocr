"""Reproducible inference CLI for BTA Handwritten Prescription Medicine OCR.

Required interface:
  python predict.py --images <DIR> --lexicon <FILE> --out preds.csv

Selected architecture (see README.md for full benchmark comparison):
  Dual-Model Safety Consensus:
    - Model A: PP-OCRv4 recognizer-only (RapidOCR ONNX), crop_unstretch (x2.4)
    - Model B: TrOCR-small-printed (bundled local weights), crop_unstretch (x1.8)
    - Post-processing: safety-calibrated dual-model lexicon consensus matcher
      (snaps ONLY when weighted similarity, runner-up margin, per-model support,
      short-word guard, and dosage-token guard all pass; otherwise preserves
      Model A's raw OOV spelling so a pharmacist catches it instead of silently
      receiving a wrong real medicine).

Runs fully offline using bundled model weights in ./models/trocr-small-printed
and ONNX weights packaged inside rapidocr-onnxruntime.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Locked hyperparameters selected on validation dev split (val_200) and
# verified on untouched holdout (val_466) — see reports/full_val_report.json.
ASPECT_BOOST_A = 2.4
ASPECT_BOOST_B = 1.8
WEIGHT_A = 0.60
WEIGHT_B = 0.40
MIN_SCORE = 0.66
MIN_MARGIN = 0.06
REQUIRE_A_SUPPORT = 0.45
REQUIRE_B_SUPPORT = 0.40
MIN_FUZZY_WORD_LEN = 5  # never fuzzily rewrite short tokens (<= 4 chars)


def normalize_med(text: str) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).strip()).lower()


def extract_numbers(text: str) -> List[str]:
    return re.findall(r"\d+(?:\.\d+)?", normalize_med(text))


def levenshtein_distance(a: str, b: str) -> int:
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


def edit_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - levenshtein_distance(a, b) / m


def preprocess_crop(
    img: Image.Image,
    *,
    aspect_boost: float,
    pad: int = 18,
    ink_threshold: int = 200,
    min_speck_area: int = 15,
) -> Image.Image:
    """Remove tiny stray specks, crop to ink bbox, undo square vertical stretch."""
    rgb = img.convert("RGB")
    gray = np.array(rgb.convert("L"))
    mask = gray < ink_threshold
    if not mask.any():
        return rgb

    try:
        import cv2
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        if num_labels > 1:
            keep = np.zeros(num_labels, dtype=bool)
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] >= min_speck_area:
                    keep[i] = True
            cleaned = keep[labels]
            if cleaned.any():
                mask = cleaned
    except ImportError:
        pass

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = rgb.crop((x0, y0, x1, y1))

    if aspect_boost > 1.0:
        cw, ch = crop.size
        crop = crop.resize((max(cw, int(round(cw * aspect_boost))), ch), Image.Resampling.BICUBIC)

    return ImageOps.expand(crop, border=pad, fill=(255, 255, 255))


def load_lexicon(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Lexicon file not found: {path}")
    raw_lines: List[str] = []
    if path.suffix.lower() == ".csv":
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            col_idx = 0
            if header:
                lowered = [h.strip().lower() for h in header]
                for key in ("medicine", "name", "text", "label", "drug", "word"):
                    if key in lowered:
                        col_idx = lowered.index(key)
                        break
                else:
                    if len(header) == 1 and header[0].strip():
                        raw_lines.append(header[0].strip())
            for row in reader:
                if row and col_idx < len(row) and row[col_idx].strip():
                    raw_lines.append(row[col_idx].strip())
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s:
                    raw_lines.append(s)

    seen = set()
    out = []
    for s in raw_lines:
        n = normalize_med(s)
        if n and n not in seen:
            seen.add(n)
            out.append(s)
    return out


def clean_trocr_punct(text: str) -> str:
    s = str(text).strip()
    s = re.sub(r'\s+[\.,;"\'()]+$', "", s)
    s = re.sub(r'^[\.,;"\'()]+\s+', "", s)
    return re.sub(r"\s+", " ", s).strip()


def dual_consensus_match(
    pred_a: str,
    pred_b: str,
    lexicon: List[str],
    lex_norms: List[str],
) -> str:
    """Safety-calibrated dual-model lexicon matcher."""
    raw_a = str(pred_a).strip()
    a = normalize_med(raw_a)
    b = normalize_med(clean_trocr_punct(pred_b))
    if not a and not b:
        return ""
    if not lexicon:
        return raw_a
    if not b:
        return raw_a

    # Fast exact canonical match from Model A
    for raw, ln in zip(lexicon, lex_norms):
        if a == ln:
            return raw

    best_s, second_s = -1.0, -1.0
    best_sa, best_sb = 0.0, 0.0
    best_raw, best_norm = "", ""

    for raw, ln in zip(lexicon, lex_norms):
        sa = edit_similarity(a, ln) if a else 0.0
        sb = edit_similarity(b, ln) if b else 0.0
        s = WEIGHT_A * sa + WEIGHT_B * sb
        if s > best_s:
            second_s = best_s
            best_s = s
            best_sa, best_sb = sa, sb
            best_raw, best_norm = raw, ln
        elif s > second_s:
            second_s = s

    # Short-word guard: never fuzzily rewrite short ambiguous codes (e.g. 'tab', 'cap', 'p/c')
    if len(best_norm) < MIN_FUZZY_WORD_LEN:
        return raw_a

    # Dosage guard: never overwrite explicit numeric strength tokens from Model A
    a_nums = extract_numbers(a)
    if a_nums and a_nums != extract_numbers(best_norm):
        return raw_a

    # Require combined consensus score, margin over runner-up, and support from BOTH models
    if (
        best_s >= MIN_SCORE
        and (best_s - max(second_s, 0.0)) >= MIN_MARGIN
        and best_sa >= REQUIRE_A_SUPPORT
        and best_sb >= REQUIRE_B_SUPPORT
    ):
        return best_raw

    # Otherwise keep raw OOV string so a pharmacist catches it cleanly
    return raw_a


def predict_batch(
    img_paths: List[Path],
    lexicon: List[str],
    trocr_dir: Path,
    batch_size: int = 4,
) -> List[str]:
    lex_norms = [normalize_med(x) for x in lexicon]

    # --- Model A: PP-OCRv4 recognizer-only (ONNX) ---
    ocr = RapidOCR()
    preds_a: List[str] = []
    for p in img_paths:
        try:
            with Image.open(p) as im:
                proc = preprocess_crop(im, aspect_boost=ASPECT_BOOST_A)
            res, _ = ocr(np.array(proc), use_det=False, use_cls=False, use_rec=True)
            preds_a.append(str(res[0][0]).strip() if res and len(res) > 0 else "")
        except Exception:
            preds_a.append("")
    del ocr
    gc.collect()

    # --- Model B: TrOCR-small-printed (bundled local weights, offline) ---
    if not trocr_dir.exists():
        raise FileNotFoundError(
            f"Bundled model weights missing at {trocr_dir}. "
            "Ensure models/trocr-small-printed/ is included."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(str(trocr_dir), local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(str(trocr_dir), local_files_only=True)
    model.to(device)
    model.eval()

    preds_b: List[str] = []
    with torch.no_grad():
        for i in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[i : i + batch_size]
            imgs = []
            valid_idx = []
            for j, p in enumerate(batch_paths):
                try:
                    with Image.open(p) as im:
                        imgs.append(preprocess_crop(im, aspect_boost=ASPECT_BOOST_B))
                    valid_idx.append(j)
                except Exception:
                    pass
            batch_out = [""] * len(batch_paths)
            if imgs:
                pv = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
                gen_ids = model.generate(pv, max_new_tokens=24, num_beams=1, do_sample=False)
                decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
                for j, txt in zip(valid_idx, decoded):
                    batch_out[j] = txt.strip()
            preds_b.extend(batch_out)

    del model, processor
    gc.collect()

    return [
        dual_consensus_match(a, b, lexicon, lex_norms)
        for a, b in zip(preds_a, preds_b)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict handwritten medicine names.")
    parser.add_argument("--images", required=True, help="Directory of prescription crop images")
    parser.add_argument("--lexicon", required=True, help="Path to valid medicine names file (.txt or .csv)")
    parser.add_argument("--out", required=True, help="Output CSV path (columns: filename,prediction)")
    args = parser.parse_args()

    # Deterministic behavior
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(42)
    np.random.seed(42)

    images_dir = Path(args.images)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    img_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    )
    if not img_paths:
        raise ValueError(f"No valid image files found in {images_dir}")

    lexicon = load_lexicon(Path(args.lexicon))
    trocr_dir = Path(__file__).resolve().parent / "models" / "trocr-small-printed"

    preds = predict_batch(img_paths, lexicon, trocr_dir)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "prediction"])
        for p, pred in zip(img_paths, preds):
            writer.writerow([p.name, pred])

    print(f"Wrote {len(preds)} predictions to {out_path}")


if __name__ == "__main__":
    main()
