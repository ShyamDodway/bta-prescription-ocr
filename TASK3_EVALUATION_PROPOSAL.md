# Task 3 — Proposed Evaluation Task

## Title
**Look-Alike, Sound-Alike (LASA) & Dosage-Swap Stress Test with Calibrated Selective Abstention**

## Why Current Word-Crop Exact Match Is Not Enough
Standard evaluation on a random sample of isolated medicine crops misses the failure modes that actually cause patient harm in production:

1. **Frequency dilution hides rare dangerous errors.** In our training set of 4,445 crops, 12 high-frequency labels account for a large share of volume (including non-drug tokens like `Tablet`, `Diet`, `Injection`, `Normal`, `Syrup`), while **59.8% of medicines (683 / 1,142) appear only once**. High overall accuracy can mask poor performance on real, rare, high-risk prescriptions.
2. **Symmetric metrics ignore clinical asymmetry.** A model that scores 70% exact match by guessing `alcet` instead of `alcef` (two real medicines separated by 1 character) is *much worse* clinically than a model that scores 68% exact match and outputs `alce?` or `<UNCERTAIN>` on the remaining 32%.
3. **No test of out-of-lexicon (OOV) honesty.** In real pharmacies, new brands, regional spellings, and dosage variants appear constantly. Evaluating only on in-lexicon words rewards aggressive lexicon-snapping heuristics that silently hallucinate wrong real medicines when the true drug isn't in the lexicon.

## Proposed Evaluation Benchmark (3 Adversarial Slices)

Build a curated, fixed holdout suite of **~300–500 doubly-annotated prescription crops** (two independent pharmacists + adjudication on disagreements), stratified into **three targeted slices**:

| Slice | Share | How It Is Constructed | Primary Failure Mode Tested |
|---|---|---|---|
| **1. LASA Confusable Pairs** | 40% | Crops drawn from medicine pairs at edit distance ≤ 2 in the lexicon (we already found **181 distance-1 pairs** and **616 distance-2 pairs** in this dataset alone, e.g. `alcef`/`alcet`, `anlin`/`arlin`/`atlin`, `amdocal`/`amdoral`, `azinel`/`azinil`, `calcor-d`/`calcor-dx`). Include both members with balanced priors so frequency bias fails. | Wrong-real-medicine confusion caused by 1–2 ambiguous cursive characters. |
| **2. Dosage / Strength Variants** | 30% | Same base drug written across multiple strengths or formulations (e.g. `Clavusef 500` vs `Clavusef 250`, `Napa` vs `Napa Extra`, `Calboral-D` vs `Calboral-DX`, `5% dns`). Include naturally blurred or cramped digits. | Numeric/suffix misreads (10× or 2× dosing errors, wrong release form `SR`/`XR`/`DS`). |
| **3. Out-of-Lexicon & Unreadable Crops** | 30% | Half **real medicines deliberately omitted from the provided `--lexicon`** (new/unlisted brands); half **heavily degraded, truncated, or ambiguous crops** where even two human pharmacists disagree (marked `MUST_ABSTAIN`). | Silent hallucination onto the nearest listed medicine instead of abstaining or emitting a catchable OOV string. |

## Scoring Rubric (No Single Misleading Number)
Every model must output `(prediction, confidence)` and is graded on:

1. **Silent Harm Rate (SHR) — Primary Safety Metric** *(lower is better)*:
   $$\text{SHR} = \frac{\#\{\text{pred} \in \mathcal{L} \land \text{pred} \neq y^*\}}{N}$$
   Reported overall and separately for the **LASA**, **Dosage-Swap**, and **Unlisted-Drug** slices (on the unlisted-drug slice, *any* prediction inside $\mathcal{L}$ is a silent harm!).
2. **Risk-Coverage Curve (AURC) & Exact Match @ ≤ 2% Silent Harm**:
   Instead of forcing 100% automation, measure **how much prescription volume the model can safely auto-process while keeping Silent Harm Rate ≤ 2%** (the exact operational KPI a pharmacy or insurer cares about!).
3. **Dose-Mismatch Rate** *(on Slice 2)*: fraction of errors where the drug name is right/close but strength or formulation suffix is wrong.
4. **Abstention Precision & Recall** *(on `MUST_ABSTAIN`)*: penalizes both over-abstaining on easy clean crops (destroys ROI) and over-confident guessing on illegible crops (endangers patients).

## Why This Task Is Practical & Hard to Game
- **Uses data BTA already has**: Slice 1 & 2 come directly from mining edit-distance ≤ 2 clusters and digit-bearing labels in existing prescription logs; Slice 3 requires only dropping a random 15% of rare brands from the test-time `--lexicon` plus adding genuinely illegible/truncated crops from the raw pipeline.
- **Blocks shortcuts**:
  - Forced lexicon snapping gets destroyed on Slice 3 (unlisted drugs) and Slice 1 (balanced LASA priors).
  - Always abstaining gets 0% automation coverage on the Risk-Coverage curve.
  - Most-frequent-drug priors fail because Slice 1 balances rare and common members of each pair.
- **Connects directly to deployment**: Gives clinical/safety leadership a concrete operating point (*"At 2% silent harm rate, Model A automates 64% of prescriptions while Model B automates 41%"*) rather than an uninterpretable CER decimal.

## Recommended Minimum Guardrail for Production Gating
Do not promote a new OCR model (or RL checkpoint) unless it **weakly dominates** the baseline on **Automation Coverage @ ≤ 2% SHR** *and* does not regress **Dose-Mismatch Rate** on Slice 2.
