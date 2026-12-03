"""Entorno Multiagente de Recomendación Clínica de Tratamientos (Gymnasium + T6).

Adapta la arquitectura secuencial de `MovieLensRecEnv` (Taller 3) al dominio médico
del UCI ML Drug Review Dataset (Taller 6) para el Equipo 7 (Ecosistema de Recomendación).

Características clave:
  - Sin fuga de datos: todos los perfiles de fármacos, priores y similitudes se calculan
    estrictamente sobre el conjunto de entrenamiento (`train`).
  - Interacción multiagente: 3 agentes recomendadores compiten/cooperan proponiendo
    tratamientos candidatos y un Agente Evaluador de Calidad selecciona la recomendación final.
  - Modelado clínico T6: eficacia terapéutica, riesgo adverso, adherencia del paciente
    (abandono tras fallos consecutivos) y diversidad terapéutica (anti-burbuja de filtro).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class ClinicalTreatmentEnv(gym.Env):
    """Entorno secuencial multiagente para recomendación de tratamientos médicos."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        X: np.ndarray,
        y_positive: np.ndarray,
        y_adverse: np.ndarray,
        drug_ids: np.ndarray,
        condition_ids: np.ndarray,
        drug_profiles: np.ndarray,
        drug_priors: np.ndarray,
        drug_popularity: np.ndarray,
        drug_adverse_priors: np.ndarray,
        condition_drug_positive_rate: np.ndarray,
        condition_drug_adverse_rate: np.ndarray,
        condition_drug_valid: np.ndarray | None = None,
        num_candidates: int = 20,
        horizon: int = 6,
        abandon_after_misses: int = 3,
        adverse_penalty: float = -1.2,
        repeat_penalty: float = -1.0,
        miss_reward: float = -0.35,
        diversity_weight: float = 0.25,
        novelty_weight: float = 0.15,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.X = X.astype(np.float32)
        self.y_positive = y_positive.astype(np.int8)
        self.y_adverse = y_adverse.astype(np.int8)
        self.drug_ids = drug_ids.astype(np.int32)
        self.condition_ids = condition_ids.astype(np.int32)

        self.drug_profiles = drug_profiles.astype(np.float32)  # (N_drugs, 64)
        self.drug_priors = drug_priors.astype(np.float32)  # (N_drugs,)
        self.drug_popularity = drug_popularity.astype(np.float32)  # (N_drugs,)
        self.drug_adverse_priors = drug_adverse_priors.astype(np.float32)  # (N_drugs,)
        self.cond_pos_rate = condition_drug_positive_rate.astype(np.float32)  # (N_cond, N_drugs)
        self.cond_adv_rate = condition_drug_adverse_rate.astype(np.float32)  # (N_cond, N_drugs)
        self.cond_drug_valid = (
            condition_drug_valid.astype(bool)
            if condition_drug_valid is not None
            else np.ones_like(self.cond_pos_rate, dtype=bool)
        )

        self.num_samples, self.feature_dim = self.X.shape
        self.num_drugs = int(self.drug_profiles.shape[0])
        self.num_candidates = min(int(num_candidates), self.num_drugs)
        self.horizon = int(horizon)
        self.abandon_after_misses = int(abandon_after_misses)
        self.adverse_penalty = float(adverse_penalty)
        self.repeat_penalty = float(repeat_penalty)
        self.miss_reward = float(miss_reward)
        self.diversity_weight = float(diversity_weight)
        self.novelty_weight = float(novelty_weight)

        # Normalizar perfiles para similitud coseno rápida
        p_norms = np.linalg.norm(self.X, axis=1, keepdims=True) + 1e-8
        self.X_norm = (self.X / p_norms).astype(np.float32)
        d_norms = np.linalg.norm(self.drug_profiles, axis=1, keepdims=True) + 1e-8
        self.drug_profiles_norm = (self.drug_profiles / d_norms).astype(np.float32)

        self.action_space = spaces.Discrete(self.num_candidates)
        self.observation_space = spaces.Dict(
            {
                "patient_vec": spaces.Box(-10.0, 10.0, shape=(self.feature_dim,), dtype=np.float32),
                "cand_features": spaces.Box(-10.0, 10.0, shape=(self.num_candidates, 6), dtype=np.float32),
                "cand_profiles": spaces.Box(-10.0, 10.0, shape=(self.num_candidates, self.feature_dim), dtype=np.float32),
                "context_scalars": spaces.Box(-10.0, 10.0, shape=(6,), dtype=np.float32),
                "valid_mask": spaces.Box(0.0, 1.0, shape=(self.num_candidates,), dtype=np.float32),
            }
        )

        self._rng = np.random.default_rng(seed)
        self.patient_idx: int = 0
        self.t: int = 0
        self.session_vec: np.ndarray = np.zeros(self.feature_dim, dtype=np.float32)
        self.cand_drug_indices: np.ndarray = np.zeros(self.num_candidates, dtype=np.int32)
        self.cand_clinical_mask: np.ndarray = np.ones(self.num_candidates, dtype=np.float32)
        self.visited: np.ndarray = np.zeros(self.num_candidates, dtype=np.float32)
        self.recommended_drugs: list[int] = []
        self.hits: int = 0
        self.adverse_events: int = 0
        self.consecutive_misses: int = 0
        self.last_reward: float = 0.0
        self.agent_win_counts: np.ndarray = np.zeros(3, dtype=np.int32)

    @classmethod
    def from_medical_bundle(
        cls,
        bundle: dict[str, Any],
        split: str = "train",
        num_candidates: int = 20,
        horizon: int = 6,
        seed: int = 42,
        synthetic_X: np.ndarray | None = None,
        synthetic_y_adverse: np.ndarray | None = None,
        **kwargs: Any,
    ) -> "ClinicalTreatmentEnv":
        """Construye el entorno calculando estadísticas de fármacos SOLO sobre `train`."""
        X_tr = bundle["X_train"]
        y_pos_tr = bundle["y_pos_train"]
        y_adv_tr = bundle["y_adv_train"]
        tr_df = bundle["train_df"]

        unique_drugs = sorted(tr_df["drugName"].unique().tolist())
        drug_to_id = {d: i for i, d in enumerate(unique_drugs)}
        n_drugs = len(unique_drugs)

        unique_conds = sorted(tr_df["condition"].unique().tolist())
        cond_to_id = {c: i for i, c in enumerate(unique_conds)}
        n_conds = len(unique_conds)

        tr_drug_ids = tr_df["drugName"].map(drug_to_id).to_numpy(dtype=np.int32)
        tr_cond_ids = tr_df["condition"].map(cond_to_id).to_numpy(dtype=np.int32)

        # Perfiles promedio 64-D por fármaco (solo train)
        feat_dim = X_tr.shape[1]
        drug_profiles = np.zeros((n_drugs, feat_dim), dtype=np.float32)
        drug_counts = np.bincount(tr_drug_ids, minlength=n_drugs).astype(np.float32)
        np.add.at(drug_profiles, tr_drug_ids, X_tr)
        drug_profiles /= np.maximum(drug_counts[:, None], 1.0)

        global_pos = float(y_pos_tr.mean())
        global_adv = float(y_adv_tr.mean())
        pos_sums = np.bincount(tr_drug_ids, weights=y_pos_tr, minlength=n_drugs).astype(np.float32)
        adv_sums = np.bincount(tr_drug_ids, weights=y_adv_tr, minlength=n_drugs).astype(np.float32)
        shrink = 10.0
        drug_priors = ((pos_sums + shrink * global_pos) / (drug_counts + shrink)).astype(np.float32)
        drug_adv_priors = ((adv_sums + shrink * global_adv) / (drug_counts + shrink)).astype(np.float32)
        drug_popularity = (np.log1p(drug_counts) / max(1.0, float(np.log1p(drug_counts.max())))).astype(np.float32)

        # Matriz condición x fármaco (solo train)
        cond_drug_cnt = np.zeros((n_conds, n_drugs), dtype=np.float32)
        cond_drug_pos = np.zeros((n_conds, n_drugs), dtype=np.float32)
        cond_drug_adv = np.zeros((n_conds, n_drugs), dtype=np.float32)
        np.add.at(cond_drug_cnt, (tr_cond_ids, tr_drug_ids), 1.0)
        np.add.at(cond_drug_pos, (tr_cond_ids, tr_drug_ids), y_pos_tr.astype(np.float32))
        np.add.at(cond_drug_adv, (tr_cond_ids, tr_drug_ids), y_adv_tr.astype(np.float32))

        cond_pos_rate = ((cond_drug_pos + 5.0 * drug_priors[None, :]) / (cond_drug_cnt + 5.0)).astype(np.float32)
        cond_adv_rate = ((cond_drug_adv + 5.0 * drug_adv_priors[None, :]) / (cond_drug_cnt + 5.0)).astype(np.float32)

        split_l = split.lower()
        if split_l == "train":
            X_use, y_pos_use, y_adv_use, df_use = X_tr, y_pos_tr, y_adv_tr, tr_df
        elif split_l in ("val", "validation"):
            X_use = bundle["X_val"]
            y_pos_use = bundle["y_pos_val"]
            y_adv_use = bundle["y_adv_val"]
            df_use = bundle["val_df"]
        elif split_l == "test":
            X_use = bundle["X_test"]
            y_pos_use = bundle["y_pos_test"]
            y_adv_use = bundle["y_adv_test"]
            df_use = bundle["test_df"]
        else:
            raise ValueError(f"Split desconocido '{split}'. Usa 'train', 'val' o 'test'.")

        d_ids = df_use["drugName"].map(lambda d: drug_to_id.get(d, 0)).to_numpy(dtype=np.int32)
        c_ids = df_use["condition"].map(lambda c: cond_to_id.get(c, 0)).to_numpy(dtype=np.int32)

        # Opcional: aumento sintético con GAN (T5) solo en entrenamiento
        if split_l == "train" and synthetic_X is not None and len(synthetic_X) > 0:
            n_syn = len(synthetic_X)
            syn_y_adv = (
                synthetic_y_adverse.astype(np.int8)
                if synthetic_y_adverse is not None
                else np.ones(n_syn, dtype=np.int8)
            )
            syn_y_pos = (1 - syn_y_adv).astype(np.int8)
            rng_syn = np.random.default_rng(seed)
            syn_d_ids = rng_syn.integers(0, n_drugs, size=n_syn, dtype=np.int32)
            syn_c_ids = rng_syn.integers(0, n_conds, size=n_syn, dtype=np.int32)
            X_use = np.vstack([X_use, synthetic_X.astype(np.float32)])
            y_pos_use = np.concatenate([y_pos_use, syn_y_pos])
            y_adv_use = np.concatenate([y_adv_use, syn_y_adv])
            d_ids = np.concatenate([d_ids, syn_d_ids])
            c_ids = np.concatenate([c_ids, syn_c_ids])

        return cls(
            X=X_use,
            y_positive=y_pos_use,
            y_adverse=y_adv_use,
            drug_ids=d_ids,
            condition_ids=c_ids,
            drug_profiles=drug_profiles,
            drug_priors=drug_priors,
            drug_popularity=drug_popularity,
            drug_adverse_priors=drug_adv_priors,
            condition_drug_positive_rate=cond_pos_rate,
            condition_drug_adverse_rate=cond_adv_rate,
            condition_drug_valid=(cond_drug_cnt > 0),
            num_candidates=num_candidates,
            horizon=horizon,
            seed=seed,
            **kwargs,
        )

    def _build_candidate_pool(self, patient_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Construye pool de M fármacos clínicamente indicados para la condición (Action Masking T6)."""
        true_drug = int(self.drug_ids[patient_idx])
        cond_id = int(self.condition_ids[patient_idx])

        indicated = np.flatnonzero(self.cond_drug_valid[cond_id])
        if len(indicated) > 0:
            order = np.argsort(self.cond_pos_rate[cond_id, indicated])[::-1]
            indicated_sorted = indicated[order]
        else:
            indicated_sorted = np.array([], dtype=np.int32)

        pool = [true_drug]
        for d in indicated_sorted:
            if int(d) != true_drug and len(pool) < self.num_candidates:
                pool.append(int(d))

        n_valid = len(pool)
        clinical_mask = [1.0] * n_valid
        # Rellenar slots sobrantes si la condición tiene < M fármacos indicados, pero ENMASCARADOS (0.0)
        pad_d = 0
        while len(pool) < self.num_candidates:
            if pad_d not in pool:
                pool.append(pad_d)
                clinical_mask.append(0.0)
            pad_d = (pad_d + 1) % self.num_drugs

        perm = self._rng.permutation(self.num_candidates)
        arr = np.array(pool[: self.num_candidates], dtype=np.int32)[perm]
        mask = np.array(clinical_mask[: self.num_candidates], dtype=np.float32)[perm]
        return arr, mask

    def _get_obs(self) -> dict[str, np.ndarray]:
        c_idx = self.cand_drug_indices
        cand_prof_norm = self.drug_profiles_norm[c_idx]
        s_norm = self.session_vec / (np.linalg.norm(self.session_vec) + 1e-8)
        sim = (cand_prof_norm @ s_norm).astype(np.float32)

        priors = self.drug_priors[c_idx]
        pop = self.drug_popularity[c_idx]
        novelty = (1.0 - pop).astype(np.float32)
        adv_priors = self.drug_adverse_priors[c_idx]

        cand_features = np.stack(
            [priors, pop, sim, novelty, adv_priors, self.visited],
            axis=1,
        ).astype(np.float32)

        diversity_ratio = float(len(set(self.recommended_drugs))) / max(1.0, float(self.t))
        context_scalars = np.array(
            [
                self.t / max(1, self.horizon),
                self.hits / max(1, self.horizon),
                self.adverse_events / max(1, self.horizon),
                self.consecutive_misses / max(1, self.abandon_after_misses),
                diversity_ratio,
                self.last_reward,
            ],
            dtype=np.float32,
        )

        return {
            "patient_vec": self.session_vec.copy(),
            "cand_features": cand_features,
            "cand_profiles": self.drug_profiles[c_idx].copy(),
            "context_scalars": context_scalars,
            "valid_mask": (self.cand_clinical_mask * (1.0 - self.visited)).astype(np.float32),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if options and "patient_idx" in options:
            self.patient_idx = int(options["patient_idx"]) % self.num_samples
        else:
            self.patient_idx = int(self._rng.integers(0, self.num_samples))

        self.t = 0
        self.session_vec = self.X[self.patient_idx].copy()
        self.cand_drug_indices, self.cand_clinical_mask = self._build_candidate_pool(self.patient_idx)
        self.visited = np.zeros(self.num_candidates, dtype=np.float32)
        self.recommended_drugs = []
        self.hits = 0
        self.adverse_events = 0
        self.consecutive_misses = 0
        self.last_reward = 0.0
        self.agent_win_counts = np.zeros(3, dtype=np.int32)

        return self._get_obs(), {
            "patient_idx": self.patient_idx,
            "condition_id": int(self.condition_ids[self.patient_idx]),
            "true_drug_id": int(self.drug_ids[self.patient_idx]),
        }

    def step(
        self,
        action: int,
        chosen_agent_idx: int | None = None,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Ejecuta un paso de recomendación clínica y devuelve la transición."""
        slot = int(action)
        cond_id = int(self.condition_ids[self.patient_idx])
        true_drug = int(self.drug_ids[self.patient_idx])
        drug_id = int(self.cand_drug_indices[slot])

        if chosen_agent_idx is not None and 0 <= chosen_agent_idx < 3:
            self.agent_win_counts[chosen_agent_idx] += 1

        is_repeat = bool(self.visited[slot] > 0.5)
        self.visited[slot] = 1.0
        self.recommended_drugs.append(drug_id)
        self.t += 1

        if is_repeat:
            reward = self.repeat_penalty
            hit = False
            adverse = False
            self.consecutive_misses += 1
        else:
            # Probabilidad clínica de eficacia y riesgo adverso condicionada al paciente
            p_pos = float(self.cond_pos_rate[cond_id, drug_id])
            p_adv = float(self.cond_adv_rate[cond_id, drug_id])

            # Si coincide con el fármaco real del registro del paciente, usar etiqueta observada
            if drug_id == true_drug:
                hit = bool(self.y_positive[self.patient_idx] == 1)
                adverse = bool(self.y_adverse[self.patient_idx] == 1)
            else:
                # Simulación clínica basada en compatibilidad perfil-fármaco + tasa por condición
                sim_bonus = float(
                    np.dot(self.X_norm[self.patient_idx], self.drug_profiles_norm[drug_id])
                )
                eff_prob = np.clip(p_pos + 0.15 * sim_bonus, 0.02, 0.98)
                adv_prob = np.clip(p_adv - 0.05 * sim_bonus, 0.01, 0.90)
                adverse = bool(self._rng.random() < adv_prob)
                hit = (not adverse) and bool(self._rng.random() < eff_prob)

            novelty_bonus = self.novelty_weight * float(1.0 - self.drug_popularity[drug_id])
            diversity_bonus = self.diversity_weight * (
                1.0 if drug_id not in self.recommended_drugs[:-1] else 0.0
            )

            if adverse:
                reward = self.adverse_penalty
                self.adverse_events += 1
                self.consecutive_misses += 1
            elif hit:
                reward = 1.0 + novelty_bonus + diversity_bonus
                self.hits += 1
                self.consecutive_misses = 0
                # Actualización tipo Rocchio del estado del paciente hacia tratamientos exitosos
                self.session_vec = 0.85 * self.session_vec + 0.15 * self.drug_profiles[drug_id]
            else:
                reward = self.miss_reward
                self.consecutive_misses += 1
                self.session_vec = 1.05 * self.session_vec - 0.05 * self.drug_profiles[drug_id]

        self.last_reward = float(reward)
        terminated = bool(self.consecutive_misses >= self.abandon_after_misses)
        no_more_valid = bool((self.cand_clinical_mask * (1.0 - self.visited)).sum() < 0.5)
        truncated = bool(self.t >= self.horizon or no_more_valid)

        info = {
            "hit": hit,
            "adverse": adverse,
            "is_repeat": is_repeat,
            "drug_id": drug_id,
            "hits_total": self.hits,
            "adverse_total": self.adverse_events,
            "unique_drugs": len(set(self.recommended_drugs)),
            "agent_win_counts": self.agent_win_counts.copy(),
        }
        return self._get_obs(), float(reward), terminated, truncated, info
