"""Modelos base heurísticos y clásicos de Aprendizaje Automático (Taller 1).

Sirven como referencia base (baselines) para cuantificar la mejora del ecosistema multiagente RL:
  - RandomPolicyBaseline: selección aleatoria uniforme entre slots válidos.
  - ClinicalPopularityBaseline: selecciona el tratamiento con mayor score de popularidad/prior clínico.
  - MatrixFactorizationBaseline: selecciona según similitud coseno en espacio SVD + prior farmacológico.
"""

from __future__ import annotations

import numpy as np


class RandomPolicyBaseline:
    """Política base aleatoria uniforme sobre candidatos válidos no visitados."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: dict[str, np.ndarray], valid_mask: np.ndarray) -> int:
        valid_indices = np.flatnonzero(valid_mask > 0.5)
        if len(valid_indices) == 0:
            return 0
        return int(self.rng.choice(valid_indices))


class ClinicalPopularityBaseline:
    """Heurística T1 basada en popularidad clínica y eficacia promedio histórica."""

    def select_action(self, obs: dict[str, np.ndarray], valid_mask: np.ndarray) -> int:
        # cand_features[:, 0] = drug_prior_score, cand_features[:, 1] = drug_popularity
        cand_feats = obs["cand_features"]
        scores = 0.7 * cand_feats[:, 0] + 0.3 * cand_feats[:, 1]
        masked_scores = np.where(valid_mask > 0.5, scores, -1e9)
        return int(np.argmax(masked_scores))


class MatrixFactorizationBaseline:
    """Heurística T1 de factorización de matrices / similitud latente paciente-tratamiento."""

    def select_action(self, obs: dict[str, np.ndarray], valid_mask: np.ndarray) -> int:
        # cand_features[:, 2] = similitud SVD paciente-fármaco, cand_features[:, 3] = novedad
        cand_feats = obs["cand_features"]
        scores = 0.8 * cand_feats[:, 2] + 0.2 * cand_feats[:, 0]
        masked_scores = np.where(valid_mask > 0.5, scores, -1e9)
        return int(np.argmax(masked_scores))
