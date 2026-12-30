# Task 2 — Full RL Fine-Tuning Pipeline Plan (Free Compute: Kaggle / Colab T4)

## Goal
Teach an open-weight vision-language / HTR model to **maximize exact medicine recognition while minimizing silent `WRONG_REAL_MEDICINE` errors**, using calibrated abstention (`<UNCERTAIN>`) whenever posterior confidence falls below the clinically safe threshold $\tau^*$.

## Why RL *After* SFT (Not RL From Zero)
From our Task 1 diagnostics on `microsoft/trocr-small-handwritten`:
- Out-of-the-box TrOCR-small has a **mismatched language-model prior** (IAM English prose with floating punctuation like `Estifex 5 .`, `Viglimet` → `vigilant`, `Nexemig` → `vacuuming .`).
- Zero-shot exact match is low (~4% raw, ~7.5% after punctuation cleanup), meaning **pure RL from cold weights would waste early rollouts** on uncalibrated tokens.
- Therefore, the right pipeline is **two-stage**:
  1. **Stage 1 — Supervised Fine-Tuning (SFT) warm-start** on `train.csv` (3,779 crops) to shift the decoder prior from English prose to pharmaceutical names, dosages, and hyphens.
  2. **Stage 2 — Verifiable-Reward RL (GRPO / RLOO)** using `src/rl/reward.py` (`safety_reward_v2`) to align the model's *decision boundary* with asymmetric clinical risk (penalizing LASA/dosage swaps and rewarding calibrated `<UNCERTAIN>` abstention).

> **Note on model choice for RL on free T4 (16 GB VRAM):**
> - **Fast option (recommended first experiment):** `microsoft/trocr-small-handwritten` (61M params, full fine-tune or LoRA — runs in ~10–15 min per epoch on a T4, **zero quantization needed**, fast rollout sampling).
> - **High-ceiling option (stretch):** `Qwen/Qwen2.5-VL-3B-Instruct` (4-bit QLoRA with `unsloth`/`peft` + TRL `GRPOTrainer` — fits in 16 GB T4 VRAM, stronger visual backbone & instruction following for `<UNCERTAIN>`).

---

## Stage 0 — Data & Lexicon Preparation (Leak-Free)
1. Use `data/splits/train.csv` (3,779 images, 0 MD5 overlap with val) for **both** SFT and RL rollouts.
2. **Crucial anti-overfitting split inside `train.csv`:**
   Hold out 10% of `train.csv` as an **SFT-held-out RL calibration set** (Wait: why? If you run RL on the *exact* same images SFT already memorized to 98% accuracy, the SFT model is overconfident and RL learns **wrong** abstention thresholds! Sampling RL rollouts on *out-of-fold* or heavily augmented images forces honest uncertainty calibration!).
3. Build **domain-matched augmentations** mimicking real prescription variability (without destroying cursive strokes):
   - Random aspect-ratio jitter (0.7× – 1.4× horizontal stretch)
   - Mild affine rotation (±5°), shear (±8°), and random border padding
   - Morphological dilation/erosion (simulates thick marker vs fine ballpoint)
   - Mild Gaussian blur / JPEG compression / salt-and-pepper specks
4. **Hard-negative / safety oversampling:**
   Upsample 2× during RL:
   - Digit/dosage crops (`has_digit == True`, 159 train rows)
   - LASA distance-1 neighborhood drugs (181 pairs in lexicon)
   - Singleton / rare medicines (prevents memorizing only top-12 frequent words!)

---

## Stage 1 — SFT Warm-Start (~15 min on T4 for TrOCR-small)
- **Objective:** Standard cross-entropy teacher forcing on preprocessed crops (`crop_unstretch`).
- **Regularization for long-tail drugs:** Label smoothing `0.05`, dropout `0.1`, cosine LR decay.
- **Suggested hyperparameters (TrOCR-small):**
  - Optimizer: AdamW, `lr=5e-5` (encoder `1e-5`, decoder `5e-5` — differential LR preserves visual features!)
  - Batch size: `32` (fp16), `epochs=8–12`, early stop on **val CER** (not loss!).
- **Optional Stage 1b — `<UNCERTAIN>` token priming:**
  Add `<UNCERTAIN>` to the tokenizer vocabulary and expose 10% **synthetically unreadable crops** (heavy blur / occluded middle 60% / blank / noise) paired with target `<UNCERTAIN>`, so the token already has non-zero logit mass before RL starts!
- **Exit gate before spending RL GPU hours:**
  - Val exact match ≥ 40–50% AND `pass@8 - pass@1 ≥ 10 pp` AND `frac_groups_with_reward_variance ≥ 0.40`.

---

## Stage 2 — RL with Verifiable Safety Reward (GRPO) (~30–60 min on T4)

### Algorithm: **GRPO (Group Relative Policy Optimization)**
Why GRPO over PPO?
- **No value/critic network needed** (saves ~40–50% VRAM on a free 16 GB T4!).
- Our reward (`safety_reward_v2`) is **deterministic, fast (< 0.1 ms/sample), and verifiable** — ideal for group-normalized advantages:
  $$\hat{A}_i = \frac{R(\hat{y}_i, y^*; \mathcal{L}) - \text{mean}(\mathbf{R})}{\text{std}(\mathbf{R}) + \epsilon}$$
- **KL regularization** ($\beta_{\text{KL}} = 0.04$) back to the frozen SFT checkpoint prevents catastrophic forgetting of visual character recognition and blocks mode collapse to `<UNCERTAIN>`.

### Curriculum Schedule for Safety Penalty (Prevents Early Collapse to Always-Abstain!)
A key mathematical trap we proved in `verify_reward_hacking.py`:
- At `r_wrong_real = -2.0` and `r_abstain = 0.0`, the Bayes-optimal threshold is $\tau^* = \frac{2}{3} \approx 66.7\%$.
- If the initial model's accuracy is below 66.7% *without* calibrated confidence, **always-abstain beats guessing** and the policy can collapse to 100% `<UNCERTAIN>`.
- **Solution — 3-phase penalty curriculum:**
  | Phase | Steps | `r_wrong_real` | `r_dose_swap_extra` | Bayes $\tau^*$ | Purpose |
  |---|---|---|---|---|---|
  | Warmup | 0–30% | `-0.50` | `-0.25` | `33%` | Sharpen spelling & visual accuracy first |
  | Transition | 30–70% | `-1.00` | `-0.40` | `50%` | Separate LASA pairs & start abstaining on hard crops |
  | Clinical | 70–100% | `-2.00` | `-0.50` | `67%` | Enforce final asymmetric patient-safety boundary |

### Suggested Hyperparameters (TrOCR-small, T4 16 GB)
- Group size: `G = 8` completions per image (`temperature = 0.85`, `top_p = 0.95`)
- Prompts per batch: `16` images (= `128` rollouts/step)
- LoRA (optional for Qwen2.5-VL-3B) or full-model fp16 (for TrOCR-small): `lr = 5e-6`, cosine decay
- KL coefficient: `beta = 0.04` (increase to `0.08` if abstain rate spikes > 50% without accuracy gain)
- Clip ratio: `eps = 0.2`, `max_grad_norm = 1.0`
- **Filter zero-variance groups** (`std(R) == 0`) or resample them, because they contribute zero gradient!
- **Estimated compute (T4):** ~30–60 minutes for 500–800 GRPO steps on TrOCR-small; ~2–3 hours for Qwen2.5-VL-3B QLoRA.

---

## Stage 3 — Evaluation, Monitoring & Safety Gating

### Real-Time Training Watchdogs (Abort/Alert Conditions)
1. **Abstain Collapse:** `abstain_rate > 0.70` for > 50 steps → lower `r_wrong_real` or raise `beta_KL`.
2. **Perturbation Hacking:** `OOV_PERTURBATION_HACK > 0.02` → check new evasion patterns and add to `reward.py`.
3. **Format/Length Drift:** `FORMAT_VIOLATION > 0.02` or mean output length > 1.5× target length.
4. **Entropy Collapse:** `mean_unique_completions_per_k < 2.0` → raise temperature or KL penalty.
5. **Overfitting to Frequent Drugs:** track reward *separately* on `seen_drugs` vs `unseen_drugs` (singleton held-outs).

### Promotion Gate vs SFT Baseline
Promote the RL checkpoint **only if** on the held-out validation set (`val.csv`, n=666):
1. **Lower Clinical Safety Cost** across *all* penalty ratios $\lambda \in \{5, 10, 20\}$ (not just one tuned $\lambda$).
2. **Lower `wrong_real_med_rate`** AND **non-regressed `dose_swap_rate`** on the digit slice.
3. **Non-trivial automation coverage** (e.g., coverage ≥ 40% while improving selective accuracy — not cheating by abstaining on everything!).
4. **Clean `OOV_PERTURBATION_HACK` rate = 0%** (no learned trailing dots/spaces/doubled letters).

---

## Empirical Pre-Training Readiness Evidence (`microsoft/trocr-small-printed`)
Measured directly via `src/rl/grpo_readiness.py` (`n=40` stratified val images, `k=8` temperature samples at `T=0.9`, `top_p=0.95`, see `reports/rl/grpo_readiness_report.json`):

| Metric | Value | Interpretation |
|---|---:|---|
| Greedy `pass@1` Exact Match | **5.0%** | Weak zero-shot point estimate |
| Sampled `pass@8` Exact Match | **17.5%** | **3.5× exact-match headroom (+12.5 pp)!** |
| Groups with reward variance (`std(R) > 0`) | **95.0%** | Non-zero GRPO advantage on nearly every prompt |
| Mean group reward std | **0.1658** | Healthy gradient scale |
| Mean unique completions / 8 samples | **5.97** | Good exploration diversity (no collapse) |
| Mean greedy reward (`safety_reward_v2`) | **-0.3140** | Below `always_abstain` (`0.0000`)! |
| Mean best-of-8 reward | **-0.0741** | Strong reranking/RL upside |
| Regimes (`mixed_exact_and_wrong` / `mixed_wrong_real_and_oov` / `all_oov` / `all_correct`) | **6 / 3 / 30 / 1** | 22.5% high-signal mixed groups zero-shot; 75% still `all_oov` |

**Concrete real GRPO groups captured:**
- **`P4824.jpg` (`omeprazole`)**: greedy `DMEPRAZOLE` (`-0.185`) vs sampled **`OMEPRAZOLE`** (`+1.00`, advantage **`+2.62`**) — exact match already inside distribution!
- **`P1506.jpg` (`Flexinor`, unseen drug)**: greedy `FURTAINOR` (`-0.306`) vs sampled **`FLEXINOR`** (`+1.00`, advantage **`+2.63`**) — open-vocab brand name recoverable!
- **`P4970.jpg` (`emistat`)**: greedy `EMLSTAT` (`-0.200`) vs sampled **`EMISTAT`** 2/8× (`+1.00`, advantage **`+1.73`**).
- **`P4305.jpg` (`Normal`)**: greedy `NOTMAL` (`-0.208`) vs sampled **`NORMAL`** 5/8× (`+1.00`, advantage **`+0.77`**).
- **`P2426.jpg` (`Fasopen`, unseen, LASA-d1)**: sampled wrong real medicine **`FAROPEN`** 2/8× (`-2.25`, advantage **`-1.73`**) vs safe OOV reads (`GAROPEN`/`PANOPEN`, advantage **`+0.65`**) — exact clinical-safety gradient!
- **Real data-quality bug caught by the diagnostic — `P4707.jpg` (`nalbun 2`):** greedy predicted `NALBUN-2`, which was scored `WRONG_REAL_MEDICINE (-2.25)` because the dataset lexicon stores `nalbun 2` and `nalbun-2` as *separate* entries! **Fix before any GPU RL run:** canonicalize hyphen/space/dot equivalence classes (e.g. `nalbun 2` ≡ `nalbun-2`, `calboral d` ≡ `calboral-d`, `cap` ≡ `cap.`) when checking `WRONG_REAL_MEDICINE` so RL is never punished for harmless punctuation formatting.

**Bottom-line verdict on RL readiness:**
- **YES**, the model already has genuine learnable variance (**`pass@8` = 3.5× `pass@1`**, 95% non-zero group std, clean LASA safety gradients).
- **HOWEVER**, running RL straight from zero-shot weights would be wasteful and unstable (`mean_greedy_reward = -0.314 < 0.0` abstain reward, and 75% of groups are `all_oov`). **Stage 1 SFT warm-start + lexicon canonicalization + the 3-phase penalty curriculum are mandatory before spending GPU hours on Stage 2 GRPO.**

## Reproducible Compute Script
A minimal runnable script outline for Kaggle/Colab (`T4`) is straightforward to wire directly to `src/rl/env.py` and `src/rl/reward.py`:
- Replace the placeholder generator with `trl.GRPOTrainer` (for VLMs) or a 60-line PyTorch REINFORCE/GRPO loop over `VisionEncoderDecoderModel` log-probs.
- Keep `src/rl/reward.py` untouched as the **single source of truth** for verifiable reward scoring and unit-tested anti-hacking checks.
