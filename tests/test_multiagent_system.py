"""Pruebas unitarias y de integración del Ecosistema Multiagente (Equipo 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.agents.collaborative_agent import CollaborativeRecommenderAgent
from src.agents.content_agent import ContentRecommenderAgent
from src.agents.context_agent import ContextAwareRecommenderAgent
from src.agents.quality_evaluator_agent import QualityEvaluatorAgent
from src.config import ProjectConfig, set_global_seed
from src.environment.clinical_rec_env import ClinicalTreatmentEnv
from src.models.autoencoder import StandardAutoencoder, VariationalAutoencoder
from src.models.baselines import (
    ClinicalPopularityBaseline,
    MatrixFactorizationBaseline,
    RandomPolicyBaseline,
)
from src.models.gan import ConditionalGenerator


def _make_synthetic_bundle(n_train: int = 80, n_val: int = 20, n_test: int = 20) -> dict:
    rng = np.random.default_rng(42)
    drugs = [f"Drug_{i}" for i in range(15)]
    conds = ["Pain", "Depression", "Anxiety", "Hypertension"]

    def _df(n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "drugName": rng.choice(drugs, size=n),
                "condition": rng.choice(conds, size=n),
            }
        )

    return {
        "X_train": rng.normal(size=(n_train, 64)).astype(np.float32),
        "X_val": rng.normal(size=(n_val, 64)).astype(np.float32),
        "X_test": rng.normal(size=(n_test, 64)).astype(np.float32),
        "y_pos_train": rng.integers(0, 2, size=n_train, dtype=np.int8),
        "y_pos_val": rng.integers(0, 2, size=n_val, dtype=np.int8),
        "y_pos_test": rng.integers(0, 2, size=n_test, dtype=np.int8),
        "y_adv_train": rng.integers(0, 2, size=n_train, dtype=np.int8),
        "y_adv_val": rng.integers(0, 2, size=n_val, dtype=np.int8),
        "y_adv_test": rng.integers(0, 2, size=n_test, dtype=np.int8),
        "train_df": _df(n_train),
        "val_df": _df(n_val),
        "test_df": _df(n_test),
    }


def test_reproducibility_seed() -> None:
    set_global_seed(123)
    a1 = torch.randn(4)
    set_global_seed(123)
    a2 = torch.randn(4)
    assert torch.allclose(a1, a2)


def test_recycled_ae_and_cgan_shapes() -> None:
    ae = StandardAutoencoder(input_dim=64, z_dim=16)
    vae = VariationalAutoencoder(input_dim=64, z_dim=16)
    x = torch.randn(8, 64)
    x_hat, z = ae(x)
    assert x_hat.shape == (8, 64)
    assert z.shape == (8, 16)

    x_hat_v, mu, logvar, z_v = vae(x)
    assert x_hat_v.shape == (8, 64)
    assert mu.shape == (8, 16)
    assert logvar.shape == (8, 16)
    assert z_v.shape == (8, 16)

    cgan = ConditionalGenerator(noise_dim=32, data_dim=64, n_classes=2)
    syn = cgan.sample(5, label=1, device=torch.device("cpu"))
    assert syn.shape == (5, 64)


def test_environment_and_all_four_agents_step() -> None:
    cfg = ProjectConfig(num_candidates=10, episode_horizon=4, batch_size=4)
    bundle = _make_synthetic_bundle()
    env = ClinicalTreatmentEnv.from_medical_bundle(
        bundle, split="train", num_candidates=cfg.num_candidates, horizon=cfg.episode_horizon
    )
    obs, info = env.reset(seed=42)
    assert obs["patient_vec"].shape == (64,)
    assert obs["cand_features"].shape == (env.num_candidates, 6)
    assert obs["valid_mask"].sum() == env.num_candidates
    assert "condition_id" in info

    ae = StandardAutoencoder(input_dim=64, z_dim=16)
    ag1 = ContentRecommenderAgent(ae, num_candidates=env.num_candidates, batch_size=4)
    ag2 = CollaborativeRecommenderAgent(num_candidates=env.num_candidates, batch_size=4)
    ag3 = ContextAwareRecommenderAgent(patient_dim=64, num_candidates=env.num_candidates)
    ev = QualityEvaluatorAgent(num_agents=3, batch_size=4)

    agents = [ag1, ag2, ag3]
    for _ in range(4):
        s1 = ag1.encode_observation(obs)
        s2 = ag2.encode_observation(obs)
        props = [ag.act(obs, epsilon=0.1)[0] for ag in agents]
        es = ev.encode_proposals(obs, props)
        winner = ev.select_agent(es, epsilon=0.1)
        assert 0 <= winner < 3
        next_obs, r, term, trunc, step_info = env.step(props[winner], chosen_agent_idx=winner)
        ag1.store_transition(s1, props[0], r, ag1.encode_observation(next_obs), term or trunc, obs["valid_mask"], next_obs["valid_mask"])
        ag2.store_transition(s2, props[1], r, ag2.encode_observation(next_obs), term or trunc, obs["valid_mask"], next_obs["valid_mask"])
        ag3.store_transition(reward=r)
        next_props = [ag.act(next_obs, deterministic=True)[0] for ag in agents]
        ev.store_transition(es, winner, r, ev.encode_proposals(next_obs, next_props), term or trunc)
        obs = next_obs
        if term or trunc:
            break

    # Verificar updates de los 4 agentes
    ag1.update()
    ag2.update()
    loss3 = ag3.update()
    ev.update()
    assert loss3 is not None


def test_t1_baselines_valid_actions() -> None:
    bundle = _make_synthetic_bundle()
    env = ClinicalTreatmentEnv.from_medical_bundle(bundle, split="test", num_candidates=10, horizon=4)
    obs, _ = env.reset(seed=7)
    for baseline in (
        RandomPolicyBaseline(seed=7),
        ClinicalPopularityBaseline(),
        MatrixFactorizationBaseline(),
    ):
        a = baseline.select_action(obs, obs["valid_mask"])
        assert 0 <= a < env.num_candidates
        assert obs["valid_mask"][a] == 1.0


def test_condition_based_action_masking() -> None:
    bundle = _make_synthetic_bundle()
    # Forzar una condición rara con solo 2 fármacos indicados
    bundle["train_df"].loc[bundle["train_df"]["condition"] == "Hypertension", "drugName"] = "Drug_0"
    bundle["train_df"].iloc[0, bundle["train_df"].columns.get_loc("condition")] = "Hypertension"
    bundle["train_df"].iloc[0, bundle["train_df"].columns.get_loc("drugName")] = "Drug_1"
    bundle["test_df"].iloc[0, bundle["test_df"].columns.get_loc("condition")] = "Hypertension"
    bundle["test_df"].iloc[0, bundle["test_df"].columns.get_loc("drugName")] = "Drug_0"

    env = ClinicalTreatmentEnv.from_medical_bundle(bundle, split="test", num_candidates=10, horizon=6)
    obs, info = env.reset(options={"patient_idx": 0})
    valid_slots = np.flatnonzero(obs["valid_mask"] > 0.5)
    assert len(valid_slots) == 2
    for s in valid_slots:
        d_id = int(env.cand_drug_indices[s])
        assert env.cond_drug_valid[info["condition_id"], d_id]
