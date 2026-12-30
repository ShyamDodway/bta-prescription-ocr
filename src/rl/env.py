"""Standalone RL environment for handwritten prescription OCR (no Gym dependency required).

Supports two clean formulations:
  1. Single-step contextual bandit / GRPO environment (recommended for VLM/TrOCR):
     - Observation: prescription crop image (+ optional candidate lexicon hint)
     - Action: generated medicine string OR `<UNCERTAIN>`
     - Reward: `safety_reward_v2(action, target, lexicon)`
     - Episode terminates in 1 step (matches GRPO / RLOO / DPO directly!).

  2. Two-stage selective-decision interface (`step_with_abstain`):
     - Useful for training a lightweight calibration / accept-or-abstain head
       on top of a frozen OCR model!
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from PIL import Image

from .reward import ABSTAIN_TOKEN, RewardConfig, safety_reward_v2
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metrics import normalize_med


@dataclass
class EpisodeSample:
    image_path: Path
    target: str
    target_norm: str
    filename: str


class PrescriptionOCREnv:
    """Contextual-bandit / verifiable-reward RL environment for medicine OCR.

    Exposes a clean Gymnasium-compatible reset()/step() API without requiring
    heavy external RL frameworks. Plugs directly into TRL GRPOTrainer, VERL,
    or custom PyTorch REINFORCE/RLOO loops.
    """

    ABSTAIN_TOKEN = ABSTAIN_TOKEN

    def __init__(
        self,
        manifest_csv: str | Path,
        images_dir: str | Path,
        lexicon: List[str],
        *,
        reward_cfg: RewardConfig = RewardConfig(),
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        self.manifest_csv = Path(manifest_csv)
        self.images_dir = Path(images_dir)
        self.reward_cfg = reward_cfg
        self.lexicon_raw = [str(x).strip() for x in lexicon if str(x).strip()]
        self.lexicon_norm: Set[str] = {normalize_med(x) for x in self.lexicon_raw}
        self.rng = random.Random(seed)
        self.shuffle = shuffle

        df = pd.read_csv(self.manifest_csv)
        self.samples: List[EpisodeSample] = [
            EpisodeSample(
                image_path=self.images_dir / str(row["Images"]).strip(),
                target=str(row["Text"]).strip(),
                target_norm=normalize_med(str(row["Text"]).strip()),
                filename=str(row["Images"]).strip(),
            )
            for _, row in df.iterrows()
        ]
        self._order: List[int] = list(range(len(self.samples)))
        self._cursor: int = 0
        self._current: Optional[EpisodeSample] = None
        if self.shuffle:
            self.rng.shuffle(self._order)

    def reset(self, index: Optional[int] = None) -> Tuple[Dict[str, object], Dict[str, object]]:
        """Return `(observation, info)`. Never leaks `target` inside `observation`."""
        if index is not None:
            sample = self.samples[index % len(self.samples)]
        else:
            if self._cursor >= len(self._order):
                self._cursor = 0
                if self.shuffle:
                    self.rng.shuffle(self._order)
            sample = self.samples[self._order[self._cursor]]
            self._cursor += 1

        self._current = sample
        obs = {
            "image": Image.open(sample.image_path).convert("RGB"),
            "filename": sample.filename,
            "prompt": (
                "Read the handwritten medicine name in this prescription crop. "
                f"Output ONLY the medicine name, or {self.ABSTAIN_TOKEN} if you are not confident."
            ),
        }
        info = {"filename": sample.filename, "lexicon_size": len(self.lexicon_norm)}
        return obs, info

    def step(self, action: str) -> Tuple[None, float, bool, bool, Dict[str, object]]:
        """Score one generated prediction; episode ends immediately (1-step bandit)."""
        if self._current is None:
            raise RuntimeError("Call reset() before step().")

        res = safety_reward_v2(
            pred=action,
            target=self._current.target,
            lexicon_norm=self.lexicon_norm,
            cfg=self.reward_cfg,
        )
        info = {
            "filename": self._current.filename,
            "prediction": str(action).strip(),
            "target": self._current.target,
            "outcome": res["outcome"],
            "flags": res["flags"],
        }
        self._current = None
        # (next_obs, reward, terminated, truncated, info)
        return None, float(res["reward"]), True, False, info

    def score_group(self, index: int, completions: List[str]) -> Dict[str, object]:
        """Score K sampled completions for a single image (for GRPO / RLOO advantage)."""
        sample = self.samples[index % len(self.samples)]
        results = [
            safety_reward_v2(c, sample.target, self.lexicon_norm, self.reward_cfg)
            for c in completions
        ]
        rewards = [float(r["reward"]) for r in results]
        outcomes = [str(r["outcome"]) for r in results]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = var_r ** 0.5
        advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards] if std_r > 1e-9 else [0.0] * len(rewards)
        return {
            "filename": sample.filename,
            "target": sample.target,
            "completions": completions,
            "outcomes": outcomes,
            "rewards": rewards,
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "advantages": [round(a, 4) for a in advantages],
            "has_signal": std_r > 1e-6,
        }
