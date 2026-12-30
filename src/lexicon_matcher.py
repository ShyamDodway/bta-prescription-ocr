"""Safety-aware lexicon matching & post-processing for medicine OCR.

Key insight:
- Naive nearest-neighbor snapping forces uncertain OCR reads onto *some* real
  medicine, turning harmless OOV misspellings into dangerous WRONG_REAL_MEDICINE
  errors!
- Margin-based safety snapping ONLY corrects a prediction to a lexicon entry when:
  1. It is already a near-exact match (high edit similarity),
  2. There is a clear margin over the 2nd-best medicine (avoids LASA collisions),
  3. Numeric dosage tokens match exactly (never mutates 500 -> 250),
  4. Short words (<= 4 chars) are never fuzzily rewritten.
  Otherwise it preserves the raw OOV string (or abstains if confidence is low)
  so a pharmacist catches it immediately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from metrics import extract_numbers, levenshtein_distance, normalize_med, normalized_edit_similarity


def load_lexicon(path: str | Path) -> List[str]:
    """Load medicine lexicon from a txt (one per line) or csv file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Lexicon file not found: {p}")

    lines: List[str] = []
    if p.suffix.lower() == ".csv":
        import csv
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            # Pick likely medicine column or column 0
            col_idx = 0
            if header:
                lowered = [h.strip().lower() for h in header]
                for key in ("medicine", "name", "text", "label", "drug", "word"):
                    if key in lowered:
                        col_idx = lowered.index(key)
                        break
                else:
                    # First row might itself be a medicine name if 1 column and no header word
                    if len(header) == 1 and header[0].strip():
                        lines.append(header[0].strip())
            for row in reader:
                if row and col_idx < len(row) and row[col_idx].strip():
                    lines.append(row[col_idx].strip())
    else:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s:
                    lines.append(s)

    # Deduplicate preserving first-seen canonical form
    seen = set()
    out = []
    for s in lines:
        n = normalize_med(s)
        if n and n not in seen:
            seen.add(n)
            out.append(s)
    return out


class SafetyLexiconMatcher:
    """Fast edit-distance lexicon matcher with safety margin & dosage guards."""

    def __init__(self, lexicon: Iterable[str]) -> None:
        self.raw_entries: List[str] = []
        self.norm_to_raw: Dict[str, str] = {}
        self.norm_entries: List[str] = []
        for entry in lexicon:
            raw = str(entry).strip()
            norm = normalize_med(raw)
            if norm and norm not in self.norm_to_raw:
                self.raw_entries.append(raw)
                self.norm_to_raw[norm] = raw
                self.norm_entries.append(norm)

    def top_k_candidates(self, pred: str, k: int = 3) -> List[Tuple[str, str, float, int]]:
        """Return top-k `(raw, norm, similarity, edit_dist)` sorted best-first."""
        p_norm = normalize_med(pred)
        if not p_norm:
            return []
        scored = []
        for entry_norm in self.norm_entries:
            d = levenshtein_distance(p_norm, entry_norm)
            sim = 1.0 - d / max(len(p_norm), len(entry_norm), 1)
            scored.append((self.norm_to_raw[entry_norm], entry_norm, sim, d))
        scored.sort(key=lambda x: (-x[2], x[3], x[1]))
        return scored[:k]

    def match(
        self,
        pred: str,
        *,
        strategy: str = "safe_margin",
        min_sim: float = 0.80,
        min_margin: float = 0.12,
        max_edit_dist: int = 2,
        confidence: Optional[float] = None,
        abstain_threshold: Optional[float] = None,
    ) -> str:
        """Apply chosen lexicon post-processing strategy to a raw OCR prediction.

        Strategies:
          - "none": return raw stripped prediction unchanged.
          - "exact_canon": canonicalize casing only if already exact normalized match.
          - "naive_snap": always snap to nearest lexicon entry (unsafe baseline!).
          - "safe_margin": snap ONLY if high similarity, clear margin over 2nd-best,
            matching numeric dosage, and not a short ambiguous token.
        """
        raw = str(pred).strip()
        p_norm = normalize_med(raw)

        if abstain_threshold is not None and confidence is not None:
            if confidence < abstain_threshold:
                return ""

        if strategy == "none" or not p_norm:
            return raw

        # Already an exact valid medicine (case-insensitive)
        if p_norm in self.norm_to_raw:
            return self.norm_to_raw[p_norm]

        if strategy == "exact_canon":
            return raw

        cands = self.top_k_candidates(raw, k=2)
        if not cands:
            return raw

        best_raw, best_norm, best_sim, best_dist = cands[0]

        if strategy == "naive_snap":
            return best_raw

        if strategy == "safe_margin":
            # Never rewrite very short words (e.g. 'tab', 'cap', 'p/c', 'ace')
            if len(p_norm) <= 4 or len(best_norm) <= 4:
                return raw
            # Never mutate numeric dosages/strengths
            if extract_numbers(p_norm) != extract_numbers(best_norm):
                return raw
            # Require strict similarity & edit distance bounds
            if best_sim < min_sim or best_dist > max_edit_dist:
                return raw
            # Require margin over 2nd-best candidate to avoid LASA collisions
            if len(cands) > 1:
                second_sim = cands[1][2]
                if (best_sim - second_sim) < min_margin:
                    return raw
            return best_raw

        raise ValueError(f"Unknown lexicon strategy: {strategy}")
