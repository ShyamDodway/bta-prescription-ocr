# BTA Technical Assessment — Handwritten Prescription Medicine OCR

Safety-aware OCR pipeline, RL environment & anti-hacking reward, GRPO readiness analysis, and evaluation proposal for reading handwritten medicine names from prescription crops.

> **Data-leakage safeguard:** The downloaded dataset folder contained `Test_Label_500.csv`. To strictly respect the evaluation rule (*"we will score your chosen model on test images whose labels you do not have"*), **none of our code ever reads `Test_Label_500.csv`**. All EDA, splits, model selection, lexicon construction, and RL diagnostics use **only `Train_Label.csv` and `Train_Set/`**. At evaluation time, `predict.py` accepts any external `--lexicon <FILE>`.

---

## Quick Start — Exact Required CLI (Offline, Reproducible)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```

- Writes a CSV with exact columns **`filename,prediction`** (sorted deterministically by filename, UTF-8).
- Runs **fully offline** (`HF_HUB_OFFLINE=1` verified) using bundled weights in `models/trocr-small-printed/` and ONNX weights packaged inside `rapidocr-onnxruntime`.
- Exact deterministic reproduction verified on a 12-image smoke test against `reports/full_val_predictions.csv` (see verification notes below).

---

## Key EDA Findings (Why Generic OCR Struggles Here)

From `src/eda.py` (`reports/eda_summary.json`, `reports/eda_distributions.png`; sample crop mosaic `reports/eda_samples.png` is kept local and gitignored to avoid redistributing dataset images in a public repo):

1. **Square-warped binarized crops:** All 4,445 training images are **512×512 RGB** black-ink-on-white crops, **vertically stretched / horizontally compressed** relative to natural text lines, with occasional tiny stray ink specks.
2. **Extreme long tail:** 1,318 raw unique labels collapse to **1,142 case-insensitive labels** (169 drugs have inconsistent casing like `Dexter`/`dexter`). **683 / 1,142 medicines (59.8%) appear only once** — closed-set classification cannot handle unseen drugs; open-vocabulary OCR is required.
3. **Dense Look-Alike (LASA) collisions:** Inside this 1,142-word lexicon alone, there are **181 pairs at edit distance 1** (e.g., `alcef`/`alcet`, `anlin`/`arlin`/`atlin`, `amdocal`/`amdoral`, `azinel`/`azinil`, `calcor-d`/`calcor-dx`) and **616 pairs at edit distance 2**.
4. **Formatting noise & non-drug tokens:** Frequent labels include `tablet` (134), `diet` (95), `injection` (69), `syrup` (33), `normal` (33); and formatting duplicates coexist in the lexicon (`nalbun 2` vs `nalbun-2`, `calboral d` vs `calboral-d`, `cap` vs `cap.`).

---

## Validation Strategy & Safety-Weighted Metrics

- **Split (`src/splits.py`):** 4,445 images → `train.csv` (**3,779**) and `val.csv` (**666**, ~15%), stratified by frequency bucket with **0 MD5 duplicate overlap**.
  - Dev subset `val_200.csv` (**200** images) used for fast model comparison & hyperparameter selection.
  - Remaining **`val_466` untouched holdout** used *only once* to confirm zero overfitting.
  - Key slices in `val.csv`: **117 unseen drugs (17.6%)**, **27 digit/dosage crops**, **183 LASA dist-1 neighbors (27.5%)**.
- **Metrics (`src/metrics.py`):** Every prediction falls into one mutually exclusive bucket:
  - `EXACT_MATCH` (case-insensitive normalized; raw also tracked) — cost `0.0`
  - `ABSTAIN` (`""` / `<UNCERTAIN>`) — cost `0.8` (routed to pharmacist)
  - `OOV_MISSPELLING` (not in lexicon — catchable by pharmacist/system) — cost `1.0`
  - `WRONG_REAL_MEDICINE` (valid *different* drug — **critical patient-safety error**) — cost `λ = 10.0` (`+2.0` extra for dose swaps; sensitivity checked across `λ ∈ {1, 2, 5, 10, 20}`)

---

## Task 1 — Model Comparison & Selection

### Step A: Architecture & Preprocessing Benchmark (`val_200` dev split)

| Model / Variant | Family | Params | Preproc | EM (norm) | CER | Wrong Real Med | Safety Cost (λ=10) | CPU ms/img |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `rapidocr_rec` | PP-OCRv4 (ONNX SVTR/CTC) | ~8M | `raw` | 3.0% | 0.7167 | 2.0% | 1.142 | 89.4 |
| `rapidocr_det_rec` | PP-OCRv4 (det+rec) | ~12M | `raw` | 7.0% | 0.6166 | 2.0% | 1.053 | 917.5 |
| `rapidocr_rec` | PP-OCRv4 (ONNX SVTR/CTC) | ~8M | `crop_pad` | 8.0% | 0.5801 | 2.0% | 1.098 | 78.5 |
| `rapidocr_rec` | PP-OCRv4 (ONNX SVTR/CTC) | ~8M | `crop_unstretch x1.8` | 12.0% | 0.4263 | 3.0% | 1.149 | 72.1 |
| **`rapidocr_rec`** | **PP-OCRv4 (ONNX SVTR/CTC)** | **~8M** | **`crop_unstretch x2.4`** | **9.5%** | **0.4249** | **0.5%** | **0.950** | **79.3** |
| `rapidocr_rec` | PP-OCRv4 (ONNX SVTR/CTC) | ~8M | `crop_unstretch x3.0` | 11.0% | 0.4471 | 1.0% | 0.979 | 116.9 |
| `trocr-small-handwritten` | DeiT + RoBERTa Seq2Seq | 61M | `crop_unstretch x1.8` | 4.0% | 0.7024 | 1.0% | 1.050 | 1022.2 |
| **`trocr-small-printed`** | **DeiT + RoBERTa Seq2Seq** | **61M** | **`crop_unstretch x1.8`** | **7.5%** | **0.5064** | **0.5%** | **0.970** | **885.4** |

**Two surprising, data-driven discoveries:**
1. **Unstretching the 512×512 crops cut PP-OCRv4 CER from `0.7167 → 0.4249`** (and bypassing the text detector sped inference up **12×** while eliminating ~28% detector dropouts).
2. **`trocr-small-printed` beat `trocr-small-handwritten`** (`CER 0.5064` vs `0.7024`). Error inspection showed `handwritten` (fine-tuned on IAM English sentences) hallucinates ordinary English words and floating punctuation (`Viglimet → vigilant`, `Nexemig → vacuuming .`, `Gabastar → Qatar Star`, `Calboral D → Cadbury 0`), whereas `printed` stays character-faithful on binarized brand-name strokes.

### Step B: Why Naive Lexicon Snapping Is Dangerous — And Why Dual-Model Consensus Wins

Full validation verification (`val_200` dev vs **untouched `val_466` holdout** vs **full `val_666`**):

| Pipeline | `val_200` EM | `val_466` EM | **`val_666` EM** | **`val_666` CER** | **`val_666` WrongReal** | **`val_666` Safety Cost (λ=10)** |
|---|---:|---:|---:|---:|---:|---:|
| `PP-OCRv4 raw` | 9.5% | 10.5% | **10.2%** | 0.4193 | 2.1% | 1.086 |
| `TrOCR-small-printed raw` | 7.5% | 9.0% | **8.6%** | 0.4791 | 1.5% | 1.050 |
| `PP-OCRv4 + naive_snap` | 54.0% | 57.5% | **56.5%** | 0.2797 | **42.9%** ❌ | **4.311** ❌ |
| `PP-OCRv4 + safe_margin` | 24.0% | 23.2% | **23.4%** | 0.3985 | 2.5% | 0.994 |
| **`Dual Consensus (final)`** | **32.0%** | **32.8%** | **32.6%** | **0.3634** | **2.7%** | **0.916** |

**Sensitivity across penalty ratios `λ = WrongReal / OOV` (`val_666`):**
- `Dual Consensus (final)` beats `PP-OCRv4 raw`, `TrOCR-printed raw`, and `PP-OCRv4 + safe_margin` at **every** `λ ∈ {1, 2, 5, 10, 20}` (`0.673`, `0.700`, `0.781`, `0.916`, `1.187`), and beats `naive_snap` everywhere `λ ≥ 2` (`0.864`, `2.152`, `4.299`, `8.593`).

**Slice breakdown (`Dual Consensus` on `val_666`):**
- `seen_drugs` (`n=549`): EM **33.2%**, WrongReal **2.5%**, Cost **0.896**
- `unseen_drugs` (`n=117`): EM **29.9%**, WrongReal **3.4%**, Cost **1.008** (strong open-vocab generalization)
- `digit_dosage` (`n=27`): EM **33.3%**, **WrongReal 0.0%** (dosage guard blocked every real-drug strength swap; raw OOV `DoseSwap` 14.8%)
- `lasa_d1_neighbor` (`n=183`): EM **25.1%**, **WrongReal 6.0%** (2.4× overall — confirms LASA pairs are the primary clinical risk!)

> **Hardware note:** Local machine has 4 GB RAM and CPU-only Intel i3, so we intentionally selected lightweight open-weight models (`PP-OCRv4` 8M + `TrOCR-small-printed` 61M, ~260 MB total weights, ~315 MB peak RSS) that run cleanly in any CPU evaluation environment. Larger VLMs (`Qwen2.5-VL-3B` / `TrOCR-large`) are strong candidates for free Kaggle/Colab T4 GPUs (see RL plan below).

![Full Validation Summary](reports/final_validation_summary.png)

---

## Task 2 — RL Environment, Anti-Hackable Reward & Readiness Evidence

- **Environment:** `src/rl/env.py` (`PrescriptionOCREnv` — single-step contextual bandit with clean `reset()/step()` + `score_group()` for GRPO/RLOO advantage computation).
- **Reward:** `src/rl/reward.py` (`safety_reward_v2`), with strict outcome ordering:
  - Dose/LASA swap `-2.50` / `-2.25` < other `WRONG_REAL_MEDICINE` `-2.00` < format/perturbation hack `-0.60` < `OOV_MISSPELLING` `[-0.50, -0.15]` < `ABSTAIN` (`<UNCERTAIN>`) `0.00` < `EXACT_MATCH` `+1.00`.
  - Bayes-optimal decision boundary: guess a real medicine only when calibrated $P(\text{exact}) > \frac{2}{3} \approx 66.7\%$.
- **Adversarial Reward-Hacking Suite (`src/rl/verify_reward_hacking.py`):** **10/10 assertions PASSED.** Exploits that *break* a naive reward (`dot_hack` `+0.303`, `double_last_char` `+0.431`, `space_split` `+0.451`, `truncate_hack` `+0.358`, `repeat_spam` `+0.049`, `gibberish` `+0.006`) are all blocked strictly below abstention (`0.0`) under `safety_reward_v2` (`-0.30` to `-0.60`). `dose_drop_on_digit_slice` scores `-1.795` (`n=27`). See `reports/rl/reward_hacking_comparison.png`.
- **Empirical GRPO Readiness (`src/rl/grpo_readiness.py` on `trocr-small-printed`, `n=40`, `k=8`, `T=0.9`):**
  - **`pass@1` = 5.0% → `pass@8` = 17.5%** (**3.5× exact-match headroom!**)
  - **95.0%** of groups have non-zero reward variance (`mean std = 0.1658`, `5.97` unique completions / 8 samples)
  - Concrete safety gradient found (`P2426.jpg`, target `Fasopen`: sampled `FAROPEN` gets `-2.25` / advantage `-1.73` vs catchable OOV reads at `+0.65`)
  - **Data-quality bug caught:** `P4707.jpg` (`nalbun 2` vs `NALBUN-2`) was falsely penalized `-2.25` because the dataset lexicon stores hyphen/space variants separately. Fix by canonicalizing punctuation equivalence classes before GPU RL training.
  - **Honest verdict:** Because zero-shot `mean_greedy_reward = -0.314 < 0.0` (always-abstain) and 75% of groups are `all_oov`, **Stage 1 SFT warm-start + 3-phase penalty curriculum MUST precede Stage 2 GRPO**.
- **Full Pipeline Plan:** See [src/rl/RL_PIPELINE_PLAN.md](src/rl/RL_PIPELINE_PLAN.md).

![Reward Hacking Suite](reports/rl/reward_hacking_comparison.png)

---

## Task 3 — Proposed Evaluation Task
See [TASK3_EVALUATION_PROPOSAL.md](TASK3_EVALUATION_PROPOSAL.md): **LASA & Dosage-Swap Stress Test with Calibrated Selective Abstention**, scored by **Automation Coverage @ ≤ 2% Silent Harm Rate**.

---

## GitHub Upload Note (Large Model File)
`models/trocr-small-printed/model.safetensors` is **235 MB** (above GitHub's 100 MB regular file limit). Push it with **Git LFS**:
```bash
git lfs install
git lfs track "*.safetensors"
git add .gitattributes models/
```
(Do **not** commit `data/` or `.venv/` — `.gitignore` excludes them so the private assessment dataset is not redistributed.)

---

## Project Layout

```
bta_prescription_ocr/
├── predict.py                         # Required offline CLI (--images --lexicon --out)
├── requirements.txt                   # Clean-environment dependencies
├── README.md
├── TASK3_EVALUATION_PROPOSAL.md       # Task 3 write-up
├── models/
│   └── trocr-small-printed/           # Bundled local weights (no internet needed)
├── src/
│   ├── eda.py                         # Train-only EDA & lexicon export
│   ├── splits.py                      # MD5-checked stratified train/val split
│   ├── metrics.py                     # Safety-weighted metrics & lambda sensitivity
│   ├── preprocess.py                  # Speck removal + unstretching
│   ├── lexicon_matcher.py             # Raw vs naive_snap vs safe_margin
│   ├── benchmark.py                   # Unified multi-model benchmark runner
│   ├── analyze_benchmarks.py          # Lexicon ablations & plots
│   ├── analyze_agreement.py           # Dual-model complementarity & reranking
│   ├── eval_full_val.py               # Untouched val_466 + full val_666 validation
│   ├── make_summary_plots.py          # Final figures
│   └── rl/
│       ├── env.py                     # PrescriptionOCREnv (reset/step/score_group)
│       ├── reward.py                  # naive_reward_v1 vs hardened safety_reward_v2
│       ├── verify_reward_hacking.py   # 10-check adversarial test suite
│       ├── grpo_readiness.py          # pass@1 vs pass@k empirical RL diagnostic
│       └── RL_PIPELINE_PLAN.md        # T4 Kaggle/Colab SFT → GRPO plan
├── data/                              # Copied Train_Set, Train_Label.csv, train_lexicon.txt, splits/
└── reports/                           # JSON/CSV metrics, plots, smoke test
```

---

## Stopping at ~5 Hours — What I Would Do Next

1. **Canonicalize the lexicon before training:** Merge punctuation/casing equivalence classes (`nalbun 2` ≡ `nalbun-2`, `calboral d` ≡ `calboral-d`, `cap` ≡ `cap.`) and separate non-drug tokens (`tablet`, `diet`, `normal`, `syrup`).
2. **Fine-tune on a free T4 GPU (Kaggle/Colab):** Run Stage 1 SFT on `train.csv` for both `TrOCR-small-printed` and `Qwen2.5-VL-3B-Instruct` (4-bit QLoRA), plus add **learned character-confusion weighted edit distance** estimated on `train.csv` OOF errors.
3. **Run Stage 2 GRPO with the 3-phase penalty curriculum:** Train calibrated `<UNCERTAIN>` abstention and re-run `grpo_readiness.py` + `verify_reward_hacking.py` on the SFT checkpoint first.
4. **Optimize CPU speed:** Export `TrOCR-small-printed` to **INT8 ONNX** to cut CPU latency ~3× and shrink bundled weights from ~245 MB to ~70 MB.
5. **Expand Task 3 benchmark:** Doubly annotate 300–500 crops across LASA, dosage-swap, and unlisted/unreadable slices to report Automation Coverage @ ≤ 2% Silent Harm Rate.
