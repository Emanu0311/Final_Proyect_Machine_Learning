"""Heuristic and classical Machine Learning baseline models (Workshop 1).

Serve as baseline reference points to quantify improvement from the multi-agent RL ecosystem:
  - RandomPolicyBaseline: uniform random selection among valid slots.
  - ClinicalPopularityBaseline: selects the treatment with highest popularity/clinical prior score.
  - MatrixFactorizationBaseline: selects by cosine similarity in SVD space + pharmacological prior.
"""

from __future__ import annotations

import numpy as np


class RandomPolicyBaseline:
    """Uniform random baseline policy over unvisited valid candidates."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: dict[str, np.ndarray], valid_mask: np.ndarray) -> int:
        valid_indices = np.flatnonzero(valid_mask > 0.5)
        if len(valid_indices) == 0:
            return 0
        return int(self.rng.choice(valid_indices))


class ClinicalPopularityBaseline:
    """W1 heuristic based on clinical popularity and historical mean efficacy."""

    def select_action(self, obs: dict[str, np.ndarray], valid_mask: np.ndarray) -> int:
        # cand_features[:, 0] = drug_prior_score, cand_features[:, 1] = drug_popularity
        cand_feats = obs["cand_features"]
        scores = 0.7 * cand_feats[:, 0] + 0.3 * cand_feats[:, 1]
        masked_scores = np.where(valid_mask > 0.5, scores, -1e9)
        return int(np.argmax(masked_scores))


class MatrixFactorizationBaseline:
    """W1 matrix factorization / patient-treatment latent similarity heuristic."""

    def select_action(self, obs: dict[str, np.ndarray], valid_mask: np.ndarray) -> int:
        # cand_features[:, 2] = patient-drug SVD similarity, cand_features[:, 3] = novelty
        cand_feats = obs["cand_features"]
        scores = 0.8 * cand_feats[:, 2] + 0.2 * cand_feats[:, 0]
        masked_scores = np.where(valid_mask > 0.5, scores, -1e9)
        return int(np.argmax(masked_scores))
