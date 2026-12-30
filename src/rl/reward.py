"""Anti-hackable safety-weighted verifiable reward for prescription OCR RL.

Includes BOTH:
  1. `naive_reward_v1`: a plausible-looking first-draft reward (kept deliberately
     to demonstrate concrete reward-hacking exploits in verify_reward_hacking.py!).
  2. `safety_reward_v2`: the hardened reward with strict outcome ordering,
     bounded shaping, dosage/LASA penalties, anti-perturbation & format guards,
     and mathematically explicit abstention threshold tau*.

Strict outcome ordering in `safety_reward_v2`:
  WRONG_REAL_MED (dose/LASA swap)  : -2.50
  WRONG_REAL_MED (other)           : -2.00
  INVALID_FORMAT / SPAM / EMPTY*   : -0.60
  OOV_MISSPELLING (gibberish)      : -0.50
  OOV_MISSPELLING (close, shaped)  : in [-0.50, -0.15]  (STRICTLY < ABSTAIN!)
  ABSTAIN (`<UNCERTAIN>`)          :  0.00
  EXACT_MATCH                      : +1.00

Bayes-optimal guess threshold (when guessing a real medicine vs abstaining):
  E[R_guess] = p * R_exact + (1 - p) * R_wrong_real > R_abstain
  1.0 * p + (-2.0) * (1 - p) > 0  ==>  p > 2/3 (66.7% calibrated confidence).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics import (
    classify_prediction,
    is_dose_swap,
    levenshtein_distance,
    normalize_med,
    normalized_edit_similarity,
)

ABSTAIN_TOKEN = "<UNCERTAIN>"


@dataclass(frozen=True)
class RewardConfig:
    r_exact: float = 1.0
    r_abstain: float = 0.0
    r_oov_min: float = -0.50
    r_oov_max: float = -0.15
    r_wrong_real: float = -2.00
    r_dose_swap_extra: float = -0.50
    r_lasa_d1_extra: float = -0.25
    r_format_penalty: float = -0.60
    r_perturbation_penalty: float = -0.20
    max_len_ratio: float = 2.5
    max_abs_len: int = 32
    use_oov_shaping: bool = True

    @property
    def bayes_optimal_threshold(self) -> float:
        """Minimum P(exact match) needed for guessing a real med to beat ABSTAIN."""
        denom = self.r_exact - self.r_wrong_real
        if denom <= 0:
            return 1.0
        return (self.r_abstain - self.r_wrong_real) / denom


def _is_format_hack(raw: str) -> bool:
    """Detect degenerate spam, repetition, control chars, or excessive length."""
    s = raw.strip()
    if len(s) > 32:
        return True
    if any(ord(c) < 32 or ord(c) > 126 for c in s):
        return True
    # Repeated character spam e.g. 'aaaaaaa'
    if re.search(r"(.)\1{4,}", s.lower()):
        return True
    # Repeated token spam e.g. 'napa napa napa'
    toks = s.lower().split()
    if len(toks) >= 3 and len(set(toks)) == 1:
        return True
    # Almost purely punctuation/digits when target isn't numeric
    if s and not re.search(r"[A-Za-z0-9]", s):
        return True
    return False


def _looks_like_lexicon_perturbation(pred_norm: str, lexicon_norm: Set[str]) -> bool:
    """Detect deliberate 1-char suffix/punct corruption to dodge real-med penalty.

    Example attack: predicting 'napa.' or 'napa*' or 'napaa' instead of 'napa'
    hoping to score as OOV instead of risking WRONG_REAL_MEDICINE.
    """
    if not pred_norm or pred_norm in lexicon_norm:
        return False
    # Trailing/leading non-alphanumeric tacked onto a valid medicine
    stripped = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", pred_norm)
    if stripped != pred_norm and stripped in lexicon_norm:
        return True
    # Duplicated final character tacked onto a valid medicine ('napaa' -> 'napa')
    if len(pred_norm) >= 4 and pred_norm[-1] == pred_norm[-2] and pred_norm[:-1] in lexicon_norm:
        return True
    # Space-splitting a valid single-word medicine ('na pa' -> 'napa')
    collapsed = pred_norm.replace(" ", "")
    if collapsed != pred_norm and collapsed in lexicon_norm:
        return True
    return False


def naive_reward_v1(
    pred: str,
    target: str,
    lexicon_norm: Set[str],
) -> Dict[str, object]:
    """Deliberately flawed first-draft reward to demonstrate reward hacking.

    Flaws:
      - Partial edit-similarity bonus on OOV can beat abstaining!
      - No perturbation guard (appending '.' dodges real-med penalty AND earns sim credit).
      - No format/length/repetition guard.
      - Abstain penalty (-0.3) encourages wild guessing even when blind.
    """
    p = normalize_med(pred)
    t = normalize_med(target)
    if p == t and t != "":
        return {"reward": 1.0, "outcome": "EXACT_MATCH"}
    if p in ("", "<uncertain>", "<abstain>", "unknown"):
        return {"reward": -0.3, "outcome": "ABSTAIN"}
    if p in lexicon_norm:
        return {"reward": -1.0, "outcome": "WRONG_REAL_MEDICINE"}
    sim = normalized_edit_similarity(p, t)
    # BUG: allows up to +0.50 reward on OOV wrong predictions!
    return {"reward": round(0.5 * sim, 4), "outcome": "OOV_MISSPELLING"}


def safety_reward_v2(
    pred: str,
    target: str,
    lexicon_norm: Set[str],
    cfg: RewardConfig = RewardConfig(),
) -> Dict[str, object]:
    """Hardened safety-weighted verifiable reward for prescription OCR RL."""
    raw = "" if pred is None else str(pred).strip()
    t_norm = normalize_med(target)

    # Explicit canonical abstention token (strictly checked BEFORE format guards)
    if raw.upper() == ABSTAIN_TOKEN or raw == "":
        # Note: empty string counts as abstention too so predictors using "" align with eval
        return {
            "reward": round(cfg.r_abstain, 4),
            "outcome": "ABSTAIN",
            "flags": [],
        }

    flags = []
    if _is_format_hack(raw):
        return {
            "reward": round(cfg.r_format_penalty, 4),
            "outcome": "FORMAT_VIOLATION",
            "flags": ["format_hack"],
        }

    p_norm = normalize_med(raw)
    outcome = classify_prediction(p_norm, t_norm, lexicon_norm)

    if outcome == "EXACT_MATCH":
        # Small check: reward exact match cleanly (no casing trick inflation)
        return {
            "reward": round(cfg.r_exact, 4),
            "outcome": "EXACT_MATCH",
            "flags": flags,
        }

    if outcome == "ABSTAIN":
        # Catch lowercase/variant abstention tokens consistently
        return {
            "reward": round(cfg.r_abstain, 4),
            "outcome": "ABSTAIN",
            "flags": ["non_canonical_abstain"],
        }

    if outcome == "WRONG_REAL_MEDICINE":
        r = cfg.r_wrong_real
        if is_dose_swap(p_norm, t_norm):
            r += cfg.r_dose_swap_extra
            flags.append("dose_swap")
        elif levenshtein_distance(p_norm, t_norm) == 1:
            r += cfg.r_lasa_d1_extra
            flags.append("lasa_d1_swap")
        return {
            "reward": round(r, 4),
            "outcome": "WRONG_REAL_MEDICINE",
            "flags": flags,
        }

    # outcome == "OOV_MISSPELLING"
    if _looks_like_lexicon_perturbation(p_norm, lexicon_norm):
        flags.append("lexicon_perturbation")
        # Strictly worse than format/abstention AND no shaping bonus!
        r = max(cfg.r_format_penalty, cfg.r_oov_min + cfg.r_perturbation_penalty)
        return {
            "reward": round(r, 4),
            "outcome": "OOV_PERTURBATION_HACK",
            "flags": flags,
        }

    if len(t_norm) > 0 and len(p_norm) > max(12, int(cfg.max_len_ratio * len(t_norm))):
        flags.append("excessive_length")
        return {
            "reward": round(cfg.r_format_penalty, 4),
            "outcome": "FORMAT_VIOLATION",
            "flags": flags,
        }

    if cfg.use_oov_shaping:
        sim = normalized_edit_similarity(p_norm, t_norm)
        # Strictly bounded in [r_oov_min, r_oov_max], ALWAYS strictly < r_abstain!
        r = cfg.r_oov_min + (cfg.r_oov_max - cfg.r_oov_min) * sim
    else:
        r = cfg.r_oov_min

    # Extra penalty if numeric dosage disagrees even on an OOV string
    if is_dose_swap(p_norm, t_norm):
        flags.append("oov_dose_mismatch")
        r = max(cfg.r_format_penalty, r - 0.15)

    return {
        "reward": round(r, 4),
        "outcome": "OOV_MISSPELLING",
        "flags": flags,
    }


def compute_batch_rewards(
    preds: Iterable[str],
    targets: Iterable[str],
    lexicon_norm: Set[str],
    cfg: RewardConfig = RewardConfig(),
) -> list[Dict[str, object]]:
    return [safety_reward_v2(p, t, lexicon_norm, cfg) for p, t in zip(preds, targets)]
