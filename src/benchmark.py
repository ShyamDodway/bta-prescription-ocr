"""Unified benchmarking harness for open-weight OCR/HTR models.

Runs one model at a time (to keep peak RAM low), saves per-image predictions,
confidence scores, and inference latency to reports/runs/<tag>.csv, and
writes summary JSON.

Usage:
  python src/benchmark.py --model rapidocr_rec --preprocess crop_unstretch --split val_200
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import psutil
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lexicon_matcher import load_lexicon
from metrics import compute_metrics
from preprocess import preprocess_image


def get_rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def run_rapidocr(
    img_paths: List[Path],
    *,
    mode: str,
    preprocess_mode: str,
    aspect_boost: float,
) -> Tuple[List[str], List[float], Dict]:
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    preds, confs = [], []
    t0 = time.perf_counter()

    for p in img_paths:
        with Image.open(p) as im:
            proc = preprocess_image(im, mode=preprocess_mode, aspect_boost=aspect_boost)
        arr = np.array(proc)
        if mode == "rec":
            # Recognizer-only (single-word crop already isolated)
            res, _ = engine(arr, use_det=False, use_cls=False, use_rec=True)
            if res and len(res) > 0:
                text, score = res[0][0], float(res[0][1])
            else:
                text, score = "", 0.0
        else:
            res, _ = engine(arr, use_det=True, use_cls=False, use_rec=True)
            if res and len(res) > 0:
                # Join detected lines left-to-right / top-to-bottom
                res_sorted = sorted(res, key=lambda r: (r[0][0][1], r[0][0][0]))
                text = " ".join(str(r[1]) for r in res_sorted)
                score = float(np.mean([float(r[2]) for r in res_sorted]))
            else:
                text, score = "", 0.0
        preds.append(str(text).strip())
        confs.append(score)

    elapsed = time.perf_counter() - t0
    meta = {
        "model_family": "PP-OCRv4 (RapidOCR ONNX)",
        "model_id": "rapidocr-onnxruntime (PP-OCRv4)",
        "approx_params": "~10-15M (det+rec) / ~8M (rec)",
        "elapsed_s": round(elapsed, 2),
        "ms_per_img": round(1000 * elapsed / len(img_paths), 1),
        "peak_rss_mb": get_rss_mb(),
    }
    del engine
    gc.collect()
    return preds, confs, meta


def run_easyocr(
    img_paths: List[Path],
    *,
    mode: str,
    preprocess_mode: str,
    aspect_boost: float,
) -> Tuple[List[str], List[float], Dict]:
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    preds, confs = [], []
    t0 = time.perf_counter()

    for p in img_paths:
        with Image.open(p) as im:
            proc = preprocess_image(im, mode=preprocess_mode, aspect_boost=aspect_boost)
        arr = np.array(proc)
        if mode == "rec":
            # Full-image recognition without CRAFT detector
            res = reader.recognize(arr, detail=1, paragraph=False)
            if res and len(res) > 0:
                text = " ".join(str(r[1]) for r in res)
                score = float(np.mean([float(r[2]) for r in res]))
            else:
                text, score = "", 0.0
        else:
            res = reader.readtext(arr, detail=1, paragraph=False)
            if res and len(res) > 0:
                res_sorted = sorted(res, key=lambda r: (r[0][0][1], r[0][0][0]))
                text = " ".join(str(r[1]) for r in res_sorted)
                score = float(np.mean([float(r[2]) for r in res_sorted]))
            else:
                text, score = "", 0.0
        preds.append(str(text).strip())
        confs.append(score)

    elapsed = time.perf_counter() - t0
    meta = {
        "model_family": "EasyOCR (VGG/ResNet+BiLSTM+CTC)",
        "model_id": "easyocr english_g2",
        "approx_params": "~25M (CRAFT+english_g2)",
        "elapsed_s": round(elapsed, 2),
        "ms_per_img": round(1000 * elapsed / len(img_paths), 1),
        "peak_rss_mb": get_rss_mb(),
    }
    del reader
    gc.collect()
    return preds, confs, meta


def run_trocr(
    img_paths: List[Path],
    *,
    model_id: str,
    preprocess_mode: str,
    aspect_boost: float,
    num_beams: int = 1,
    batch_size: int = 4,
    local_dir: str | None = None,
) -> Tuple[List[str], List[float], Dict]:
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    load_path = local_dir if local_dir else model_id
    processor = TrOCRProcessor.from_pretrained(load_path)
    model = VisionEncoderDecoderModel.from_pretrained(load_path)
    model.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    n_params = sum(p.numel() for p in model.parameters())
    preds, confs = [], []
    t0 = time.perf_counter()

    with torch.no_grad():
        for i in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[i : i + batch_size]
            imgs = []
            for p in batch_paths:
                with Image.open(p) as im:
                    imgs.append(preprocess_image(im, mode=preprocess_mode, aspect_boost=aspect_boost))
            pixel_values = processor(images=imgs, return_tensors="pt").pixel_values
            outputs = model.generate(
                pixel_values,
                max_new_tokens=24,
                num_beams=num_beams,
                return_dict_in_generate=True,
                output_scores=True,
            )
            texts = processor.batch_decode(outputs.sequences, skip_special_tokens=True)

            # Sequence confidence: geometric mean of token probabilities
            if num_beams == 1 and outputs.scores:
                probs_per_step = [
                    torch.softmax(step_logits, dim=-1) for step_logits in outputs.scores
                ]
                seq_ids = outputs.sequences[:, 1:]  # skip decoder_start_token
                for b in range(len(batch_paths)):
                    token_ps = []
                    for t, step_probs in enumerate(probs_per_step):
                        if t >= seq_ids.shape[1]:
                            break
                        tid = int(seq_ids[b, t].item())
                        if tid in (
                            processor.tokenizer.eos_token_id,
                            processor.tokenizer.pad_token_id,
                        ):
                            break
                        token_ps.append(float(step_probs[b, tid].item()))
                    conf = float(np.exp(np.mean(np.log(np.maximum(token_ps, 1e-9))))) if token_ps else 0.0
                    confs.append(round(conf, 4))
            else:
                # Beam search returns sequence log-probability scores directly
                if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
                    for s in outputs.sequences_scores:
                        confs.append(round(float(torch.exp(s).item()), 4))
                else:
                    confs.extend([0.5] * len(batch_paths))

            preds.extend([t.strip() for t in texts])
            if (i // batch_size) % 10 == 0 or i + batch_size >= len(img_paths):
                done = min(i + batch_size, len(img_paths))
                rate = done / max(time.perf_counter() - t0, 1e-3)
                print(f"  [{model_id}] {done}/{len(img_paths)} ({rate:.2f} img/s, RSS {get_rss_mb()} MB)", flush=True)

    elapsed = time.perf_counter() - t0
    meta = {
        "model_family": "TrOCR (ViT/DeiT + Seq2Seq Transformer)",
        "model_id": model_id,
        "num_beams": num_beams,
        "approx_params": f"{n_params / 1e6:.1f}M",
        "elapsed_s": round(elapsed, 2),
        "ms_per_img": round(1000 * elapsed / len(img_paths), 1),
        "peak_rss_mb": get_rss_mb(),
    }
    del model, processor
    gc.collect()
    return preds, confs, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "rapidocr_det_rec",
            "rapidocr_rec",
            "easyocr_det_rec",
            "easyocr_rec",
            "trocr_small_hw",
            "trocr_small_printed",
            "trocr_base_hw",
        ],
    )
    parser.add_argument("--preprocess", default="raw", choices=["raw", "crop_pad", "crop_unstretch"])
    parser.add_argument("--aspect_boost", type=float, default=1.8)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--split", default="val_200", choices=["val_200", "val"])
    parser.add_argument("--tag", default=None)
    parser.add_argument("--local_dir", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    split_csv = root / "data" / "splits" / f"{args.split}.csv"
    img_dir = root / "data" / "Train_Set"
    lex_path = root / "data" / "train_lexicon.txt"

    df = pd.read_csv(split_csv)
    lexicon = load_lexicon(lex_path)
    img_paths = [img_dir / fn for fn in df["Images"].tolist()]

    tag = args.tag or f"{args.model}__{args.preprocess}"
    if args.preprocess == "crop_unstretch" and args.tag is None:
        tag += f"_x{args.aspect_boost:.1f}"
    if args.num_beams > 1 and args.tag is None:
        tag += f"_b{args.num_beams}"

    print(f"=== Running {tag} on {args.split} ({len(img_paths)} images) ===", flush=True)

    if args.model == "rapidocr_det_rec":
        preds, confs, meta = run_rapidocr(img_paths, mode="det_rec", preprocess_mode=args.preprocess, aspect_boost=args.aspect_boost)
    elif args.model == "rapidocr_rec":
        preds, confs, meta = run_rapidocr(img_paths, mode="rec", preprocess_mode=args.preprocess, aspect_boost=args.aspect_boost)
    elif args.model == "easyocr_det_rec":
        preds, confs, meta = run_easyocr(img_paths, mode="det_rec", preprocess_mode=args.preprocess, aspect_boost=args.aspect_boost)
    elif args.model == "easyocr_rec":
        preds, confs, meta = run_easyocr(img_paths, mode="rec", preprocess_mode=args.preprocess, aspect_boost=args.aspect_boost)
    elif args.model == "trocr_small_hw":
        preds, confs, meta = run_trocr(
            img_paths,
            model_id="microsoft/trocr-small-handwritten",
            preprocess_mode=args.preprocess,
            aspect_boost=args.aspect_boost,
            num_beams=args.num_beams,
            batch_size=args.batch_size,
            local_dir=args.local_dir,
        )
    elif args.model == "trocr_small_printed":
        preds, confs, meta = run_trocr(
            img_paths,
            model_id="microsoft/trocr-small-printed",
            preprocess_mode=args.preprocess,
            aspect_boost=args.aspect_boost,
            num_beams=args.num_beams,
            batch_size=args.batch_size,
            local_dir=args.local_dir,
        )
    elif args.model == "trocr_base_hw":
        preds, confs, meta = run_trocr(
            img_paths,
            model_id="microsoft/trocr-base-handwritten",
            preprocess_mode=args.preprocess,
            aspect_boost=args.aspect_boost,
            num_beams=args.num_beams,
            batch_size=args.batch_size,
            local_dir=args.local_dir,
        )
    else:
        raise ValueError(args.model)

    runs_dir = root / "reports" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    out_df = df.copy()
    out_df["pred"] = preds
    out_df["confidence"] = confs
    out_df.to_csv(runs_dir / f"{tag}__{args.split}.csv", index=False)

    metrics = compute_metrics(preds, df["Text"].tolist(), lexicon)
    result = {
        "tag": tag,
        "split": args.split,
        "preprocess": args.preprocess,
        "aspect_boost": args.aspect_boost if args.preprocess == "crop_unstretch" else 1.0,
        "meta": meta,
        "metrics_raw": metrics,
    }
    with open(runs_dir / f"{tag}__{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps({
        "tag": tag,
        "exact_match_norm": metrics["exact_match_norm"],
        "cer": metrics["cer"],
        "wrong_real_med_rate": metrics["wrong_real_med_rate"],
        "oov_misspelling_rate": metrics["oov_misspelling_rate"],
        "safety_cost_per_sample": metrics["safety_cost_per_sample"],
        "ms_per_img": meta["ms_per_img"],
        "peak_rss_mb": meta["peak_rss_mb"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
