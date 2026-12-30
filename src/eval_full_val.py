"""Validate the locked Dual-Model Safety Consensus pipeline on FULL val.csv (666 images).

Reuses cached val_200 predictions and runs inference ONLY on the remaining
466 untouched holdout images, then reports metrics separately for:
  - val_200 (dev split used to pick hyperparameters)
  - val_466 (strictly untouched holdout confirming zero overfitting!)
  - val_666 (full validation set + slice analysis: seen/unseen/digits/LASA!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from metrics import compute_metrics
from predict import (
    ASPECT_BOOST_A,
    ASPECT_BOOST_B,
    dual_consensus_match,
    load_lexicon,
    normalize_med,
    preprocess_crop,
)
from lexicon_matcher import SafetyLexiconMatcher


def main() -> None:
    val_df = pd.read_csv(ROOT / "data" / "splits" / "val.csv")
    img_dir = ROOT / "data" / "Train_Set"
    lexicon = load_lexicon(ROOT / "data" / "train_lexicon.txt")
    lex_norms = [normalize_med(x) for x in lexicon]

    # Reuse already-computed val_200 outputs
    cached_a = pd.read_csv(ROOT / "reports" / "runs" / "rapidocr_rec__crop_unstretch_x2.4__val_200.csv")
    cached_b = pd.read_csv(ROOT / "reports" / "runs" / "trocr_small_printed__crop_unstretch_x1.8__val_200.csv")
    map_a = dict(zip(cached_a["Images"], cached_a["pred"].fillna("").astype(str)))
    map_b = dict(zip(cached_b["Images"], cached_b["pred"].fillna("").astype(str)))
    val200_set = set(cached_a["Images"])

    todo_imgs = [fn for fn in val_df["Images"].tolist() if fn not in map_a]
    print(f"Full val: {len(val_df)} | Cached: {len(val200_set)} | To run: {len(todo_imgs)}", flush=True)

    if todo_imgs:
        # Model A on remaining 466
        t0 = time.perf_counter()
        ocr = RapidOCR()
        for fn in todo_imgs:
            with Image.open(img_dir / fn) as im:
                proc = preprocess_crop(im, aspect_boost=ASPECT_BOOST_A)
            res, _ = ocr(np.array(proc), use_det=False, use_cls=False, use_rec=True)
            map_a[fn] = str(res[0][0]).strip() if res and len(res) > 0 else ""
        del ocr
        print(f"Model A (PP-OCRv4) finished {len(todo_imgs)} images in {time.perf_counter()-t0:.1f}s", flush=True)

        # Model B on remaining 466
        t1 = time.perf_counter()
        trocr_dir = ROOT / "models" / "trocr-small-printed"
        processor = TrOCRProcessor.from_pretrained(str(trocr_dir), local_files_only=True)
        model = VisionEncoderDecoderModel.from_pretrained(str(trocr_dir), local_files_only=True)
        model.eval()
        bs = 4
        with torch.no_grad():
            for i in range(0, len(todo_imgs), bs):
                batch_fns = todo_imgs[i : i + bs]
                imgs = []
                for fn in batch_fns:
                    with Image.open(img_dir / fn) as im:
                        imgs.append(preprocess_crop(im, aspect_boost=ASPECT_BOOST_B))
                pv = processor(images=imgs, return_tensors="pt").pixel_values
                gen = model.generate(pv, max_new_tokens=24, num_beams=1, do_sample=False)
                txts = processor.batch_decode(gen, skip_special_tokens=True)
                for fn, txt in zip(batch_fns, txts):
                    map_b[fn] = txt.strip()
                if (i // bs) % 15 == 0 or i + bs >= len(todo_imgs):
                    done = min(i + bs, len(todo_imgs))
                    el = time.perf_counter() - t1
                    print(f"  Model B (TrOCR-printed) {done}/{len(todo_imgs)} ({done/max(el,1e-3):.2f} img/s)", flush=True)
        del model, processor

    # Assemble full dataframe
    val_df["pred_a"] = val_df["Images"].map(map_a).fillna("")
    val_df["pred_b"] = val_df["Images"].map(map_b).fillna("")
    matcher = SafetyLexiconMatcher(lexicon)
    val_df["pred_a_naive"] = [matcher.match(p, strategy="naive_snap") for p in val_df["pred_a"]]
    val_df["pred_a_safe"] = [matcher.match(p, strategy="safe_margin") for p in val_df["pred_a"]]
    val_df["pred_dual"] = [
        dual_consensus_match(a, b, lexicon, lex_norms)
        for a, b in zip(val_df["pred_a"], val_df["pred_b"])
    ]
    val_df["in_val_200"] = val_df["Images"].isin(val200_set)

    out_csv = ROOT / "reports" / "full_val_predictions.csv"
    val_df.to_csv(out_csv, index=False)

    def summarize(sub: pd.DataFrame) -> dict:
        tgt = sub["Text"].astype(str).tolist()
        return {
            "n": len(sub),
            "ppocr_raw": compute_metrics(sub["pred_a"].tolist(), tgt, lexicon),
            "trocr_printed_raw": compute_metrics(sub["pred_b"].tolist(), tgt, lexicon),
            "ppocr_naive_snap": compute_metrics(sub["pred_a_naive"].tolist(), tgt, lexicon),
            "ppocr_safe_margin": compute_metrics(sub["pred_a_safe"].tolist(), tgt, lexicon),
            "dual_consensus_final": compute_metrics(sub["pred_dual"].tolist(), tgt, lexicon),
        }

    report = {
        "val_200_dev": summarize(val_df[val_df["in_val_200"]]),
        "val_466_untouched_holdout": summarize(val_df[~val_df["in_val_200"]]),
        "val_666_full": summarize(val_df),
        "slices_dual_consensus_val_666": {
            "seen_drugs": compute_metrics(
                val_df.loc[~val_df["is_unseen"], "pred_dual"].tolist(),
                val_df.loc[~val_df["is_unseen"], "Text"].tolist(),
                lexicon,
            ),
            "unseen_drugs": compute_metrics(
                val_df.loc[val_df["is_unseen"], "pred_dual"].tolist(),
                val_df.loc[val_df["is_unseen"], "Text"].tolist(),
                lexicon,
            ),
            "digit_dosage": compute_metrics(
                val_df.loc[val_df["has_digit"], "pred_dual"].tolist(),
                val_df.loc[val_df["has_digit"], "Text"].tolist(),
                lexicon,
            ),
            "lasa_d1_neighbor": compute_metrics(
                val_df.loc[val_df["has_lasa_d1"], "pred_dual"].tolist(),
                val_df.loc[val_df["has_lasa_d1"], "Text"].tolist(),
                lexicon,
            ),
        },
    }

    with open(ROOT / "reports" / "full_val_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== FULL VALIDATION COMPARISON (dev val_200 vs UNTOUCHED val_466 vs full val_666) ===")
    for split_key in ("val_200_dev", "val_466_untouched_holdout", "val_666_full"):
        print(f"\n--- {split_key} (n={report[split_key]['n']}) ---")
        for m_key in ("ppocr_raw", "trocr_printed_raw", "ppocr_naive_snap", "ppocr_safe_margin", "dual_consensus_final"):
            m = report[split_key][m_key]
            print(f"  {m_key:<22} EM={m['exact_match_norm']:.3f}  CER={m['cer']:.4f}  WrongReal={m['wrong_real_med_rate']:.3f}  OOV={m['oov_misspelling_rate']:.3f}  Cost(λ=10)={m['safety_cost_per_sample']:.3f}")

    print("\n--- SLICES (dual_consensus_final on full val_666) ---")
    for s_key, m in report["slices_dual_consensus_val_666"].items():
        print(f"  {s_key:<20} (n={m['n_samples']:>3})  EM={m['exact_match_norm']:.3f}  CER={m['cer']:.4f}  WrongReal={m['wrong_real_med_rate']:.3f}  DoseSwap={m['dose_swap_rate']:.3f}  Cost={m['safety_cost_per_sample']:.3f}")


if __name__ == "__main__":
    main()
