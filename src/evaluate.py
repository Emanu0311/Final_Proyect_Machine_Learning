"""Evaluación integral del Ecosistema Multiagente (Proyecto Final — Equipo 7).

Evalúa sobre el conjunto de prueba reservado (`test`):
  1. Ecosistema Multiagente completo vs. cada agente individual (Contenido, Colaborativo, Contexto).
  2. Comparación contra modelos base heurísticos de T1 (Random, Popularity, MatrixFactorization).
  3. Prueba de robustez con perfiles sintéticos adversariales generados por la cGAN (T5).
  4. Análisis de dinámicas inter-agente, especialización emergente y curvas de aprendizaje.
  5. Generación de figuras en `runs/figures/` y reporte JSON en `runs/evaluation_summary.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.agents.collaborative_agent import CollaborativeRecommenderAgent
from src.agents.content_agent import ContentRecommenderAgent
from src.agents.context_agent import ContextAwareRecommenderAgent
from src.agents.quality_evaluator_agent import QualityEvaluatorAgent
from src.config import CHECKPOINTS_DIR, RUNS_DIR, ProjectConfig, get_device, set_global_seed
from src.data.medical_preprocessing import fit_gan_minmax, prepare_medical_datasets, unscale_from_gan
from src.environment.clinical_rec_env import ClinicalTreatmentEnv
from src.models.autoencoder import StandardAutoencoder
from src.models.baselines import (
    ClinicalPopularityBaseline,
    MatrixFactorizationBaseline,
    RandomPolicyBaseline,
)
from src.models.gan import ConditionalGenerator


def _compute_trajectory_diversity(drug_ids: list[int], catalog_size: int) -> tuple[float, float]:
    """Calcula Entropía de Shannon Normalizada y Cobertura de Catálogo sobre trayectorias."""
    if not drug_ids or catalog_size <= 1:
        return 0.0, 0.0
    _, counts = np.unique(np.asarray(drug_ids, dtype=np.int64), return_counts=True)
    probs = counts.astype(np.float64) / float(len(drug_ids))
    entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
    norm_entropy = entropy / float(np.log(catalog_size))
    catalog_coverage = float(len(counts)) / float(catalog_size)
    return float(norm_entropy), float(catalog_coverage)


@torch.no_grad()
def _evaluate_multiagent_test(
    env: ClinicalTreatmentEnv,
    agents: list[Any],
    evaluator: QualityEvaluatorAgent,
    num_episodes: int,
    seed: int = 123,
) -> dict[str, float]:
    """Evalúa el ecosistema multiagente midiendo diversidad real sobre todas las trayectorias."""
    returns, hit_rates, adv_rates, all_drugs = [], [], [], []
    win_counts = np.zeros(len(agents), dtype=np.int64)

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        done = False
        steps = 0
        while not done:
            acts_and_scores = [ag.act(obs, epsilon=0.0, deterministic=True) for ag in agents]
            proposals = [a for a, _ in acts_and_scores]
            agent_scores = [s for _, s in acts_and_scores]
            eval_state = evaluator.encode_proposals(obs, proposals, agent_scores=agent_scores)
            action, chosen_idx = evaluator.route_ensemble_action(obs, eval_state, agent_scores)
            win_counts[chosen_idx] += 1

            obs, reward, terminated, truncated, info = env.step(action, chosen_agent_idx=chosen_idx)
            all_drugs.append(int(info["drug_id"]))
            ep_ret += reward
            steps += 1
            done = terminated or truncated

        returns.append(ep_ret)
        hit_rates.append(info["hits_total"] / max(1, steps))
        adv_rates.append(info["adverse_total"] / max(1, steps))

    norm_entropy, cov = _compute_trajectory_diversity(all_drugs, env.num_drugs)
    total_wins = max(1, int(win_counts.sum()))
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_hit_rate": float(np.mean(hit_rates)),
        "mean_adverse_rate": float(np.mean(adv_rates)),
        "mean_diversity": norm_entropy,
        "catalog_coverage": cov,
        "content_share": float(win_counts[0] / total_wins),
        "collaborative_share": float(win_counts[1] / total_wins),
        "context_share": float(win_counts[2] / total_wins),
    }


def evaluate_single_policy(
    env: ClinicalTreatmentEnv,
    policy_fn: Any,
    num_episodes: int = 300,
    seed: int = 999,
) -> dict[str, float]:
    """Evalúa una política individual (agente único o baseline T1) sobre `env`."""
    returns, hit_rates, adv_rates, all_drugs = [], [], [], []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        steps = 0
        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            all_drugs.append(int(info["drug_id"]))
            ep_ret += reward
            steps += 1
            done = terminated or truncated

        returns.append(ep_ret)
        hit_rates.append(info["hits_total"] / max(1, steps))
        adv_rates.append(info["adverse_total"] / max(1, steps))

    norm_entropy, cov = _compute_trajectory_diversity(all_drugs, env.num_drugs)
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_hit_rate": float(np.mean(hit_rates)),
        "mean_adverse_rate": float(np.mean(adv_rates)),
        "mean_diversity": norm_entropy,
        "catalog_coverage": cov,
    }


def generate_figures(
    history_path: Path,
    eval_results: dict[str, dict[str, float]],
    fig_dir: Path,
) -> None:
    """Genera las figuras de curvas de aprendizaje, especialización y comparación T1."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figura 1 y 2: Curvas de entrenamiento y especialización emergente
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            hist_data = json.load(f)
        tr = hist_data.get("train_history", [])
        if tr:
            eps = [row["episode"] for row in tr]
            rets = np.array([row["return"] for row in tr], dtype=float)
            hits = np.array([row["hit_rate"] for row in tr], dtype=float)
            advs = np.array([row["adverse_rate"] for row in tr], dtype=float)

            win = max(1, min(25, len(rets) // 5))
            kernel = np.ones(win) / win
            smooth_ret = np.convolve(rets, kernel, mode="same")
            smooth_hit = np.convolve(hits, kernel, mode="same")
            smooth_adv = np.convolve(advs, kernel, mode="same")

            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            axes[0].plot(eps, smooth_ret, color="#2563eb", lw=2)
            axes[0].set_title("Retorno Promedio por Episodio")
            axes[0].set_xlabel("Episodio")
            axes[0].set_ylabel("Retorno")
            axes[0].grid(alpha=0.3)

            axes[1].plot(eps, smooth_hit, color="#16a34a", lw=2)
            axes[1].set_title("Tasa de Eficacia Clínica (Hit Rate)")
            axes[1].set_xlabel("Episodio")
            axes[1].grid(alpha=0.3)

            axes[2].plot(eps, smooth_adv, color="#dc2626", lw=2)
            axes[2].set_title("Tasa de Riesgo Adverso")
            axes[2].set_xlabel("Episodio")
            axes[2].grid(alpha=0.3)

            fig.tight_layout()
            fig.savefig(fig_dir / "fig1_learning_curves.png", dpi=150)
            plt.close(fig)

            # Figura 2: Especialización emergente (cuota de selección por agente)
            c_sh = np.convolve([r["content_share"] for r in tr], kernel, mode="same")
            cf_sh = np.convolve([r["collaborative_share"] for r in tr], kernel, mode="same")
            ctx_sh = np.convolve([r["context_share"] for r in tr], kernel, mode="same")

            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.stackplot(
                eps,
                c_sh,
                cf_sh,
                ctx_sh,
                labels=["Agente Contenido (AE+DQN)", "Agente Colaborativo (CF+DQN)", "Agente Contexto (A2C)"],
                colors=["#3b82f6", "#10b981", "#f59e0b"],
                alpha=0.85,
            )
            ax.set_title("Especialización Emergente de Agentes (Evaluador de Calidad)")
            ax.set_xlabel("Episodio")
            ax.set_ylabel("Proporción de Selección")
            ax.legend(loc="upper right", frameon=True)
            ax.set_ylim(0, 1)
            fig.tight_layout()
            fig.savefig(fig_dir / "fig2_agent_specialization.png", dpi=150)
            plt.close(fig)

    # Figura 3: Comparación en Test vs Baselines T1 y Agentes Individuales
    names = list(eval_results.keys())
    means = [eval_results[k]["mean_return"] for k in names]
    colors = ["#1d4ed8" if k == "MultiAgent_Ecosystem" else "#64748b" for k in names]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(names, means, color=colors)
    ax.set_title("Desempeño en Test Reservado: Ecosistema Multiagente vs Baselines T1")
    ax.set_xlabel("Retorno Clínico Promedio")
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, means):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_baseline_comparison.png", dpi=150)
    plt.close(fig)


def run_evaluation(
    checkpoint_path: Path | None = None,
    eval_episodes: int = 300,
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
) -> dict[str, Any]:
    ckpt_file = checkpoint_path or (CHECKPOINTS_DIR / "multiagent_best.pt")
    if not ckpt_file.exists():
        raise FileNotFoundError(
            f"No se encontró el checkpoint en {ckpt_file}. Ejecuta `python -m src.train` primero."
        )

    device = get_device()
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    cfg = ProjectConfig(**ckpt["config"])
    if max_train_rows is not None:
        cfg.max_train_rows = max_train_rows
    if max_test_rows is not None:
        cfg.max_test_rows = max_test_rows
    set_global_seed(cfg.seed)

    bundle = prepare_medical_datasets(
        val_fraction=cfg.val_fraction,
        max_train_rows=cfg.max_train_rows,
        max_test_rows=cfg.max_test_rows,
        seed=cfg.seed,
    )

    test_env = ClinicalTreatmentEnv.from_medical_bundle(
        bundle,
        split="test",
        num_candidates=cfg.num_candidates,
        horizon=cfg.episode_horizon,
        abandon_after_misses=cfg.abandon_after_misses,
        adverse_penalty=cfg.adverse_penalty,
        repeat_penalty=cfg.repeat_penalty,
        miss_reward=cfg.miss_reward,
        diversity_weight=cfg.diversity_weight,
        novelty_weight=cfg.novelty_weight,
        seed=cfg.seed + 777,
    )

    ae = StandardAutoencoder(
        input_dim=cfg.feature_dim, hidden_dims=(128, 64), z_dim=cfg.latent_dim
    ).to(device)
    ae.load_state_dict(ckpt["autoencoder"])

    cgan_gen = ConditionalGenerator(
        noise_dim=cfg.gan_noise_dim, data_dim=cfg.feature_dim, n_classes=2, hidden=256
    ).to(device)
    cgan_gen.load_state_dict(ckpt["cgan_generator"])

    content_agent = ContentRecommenderAgent(
        autoencoder=ae, num_candidates=test_env.num_candidates, hidden_dim=cfg.hidden_dim, device=device
    )
    content_agent.load_state_dict(ckpt["content_agent"])

    collab_agent = CollaborativeRecommenderAgent(
        num_candidates=test_env.num_candidates, hidden_dim=cfg.hidden_dim, device=device
    )
    collab_agent.load_state_dict(ckpt["collaborative_agent"])

    context_agent = ContextAwareRecommenderAgent(
        patient_dim=cfg.feature_dim, num_candidates=test_env.num_candidates, hidden_dim=cfg.hidden_dim, device=device
    )
    context_agent.load_state_dict(ckpt["context_agent"])

    evaluator = QualityEvaluatorAgent(num_agents=3, hidden_dim=128, device=device)
    evaluator.load_state_dict(ckpt["quality_evaluator"])

    agents = [content_agent, collab_agent, context_agent]

    results: dict[str, dict[str, float]] = {}
    results["MultiAgent_Ecosystem"] = _evaluate_multiagent_test(
        test_env, agents, evaluator, num_episodes=eval_episodes, seed=cfg.seed + 1000
    )
    results["Agent_Content_Only"] = evaluate_single_policy(
        test_env, lambda o: content_agent.act(o, deterministic=True)[0], eval_episodes, cfg.seed + 1000
    )
    results["Agent_Collaborative_Only"] = evaluate_single_policy(
        test_env, lambda o: collab_agent.act(o, deterministic=True)[0], eval_episodes, cfg.seed + 1000
    )
    results["Agent_Context_Only"] = evaluate_single_policy(
        test_env, lambda o: context_agent.act(o, deterministic=True)[0], eval_episodes, cfg.seed + 1000
    )

    rand_b = RandomPolicyBaseline(seed=cfg.seed)
    pop_b = ClinicalPopularityBaseline()
    mf_b = MatrixFactorizationBaseline()
    results["T1_Random"] = evaluate_single_policy(
        test_env, lambda o: rand_b.select_action(o, o["valid_mask"]), eval_episodes, cfg.seed + 1000
    )
    results["T1_Popularity"] = evaluate_single_policy(
        test_env, lambda o: pop_b.select_action(o, o["valid_mask"]), eval_episodes, cfg.seed + 1000
    )
    results["T1_MatrixFactorization"] = evaluate_single_policy(
        test_env, lambda o: mf_b.select_action(o, o["valid_mask"]), eval_episodes, cfg.seed + 1000
    )

    # Prueba de robustez T5: evaluar sobre pacientes sintéticos de riesgo adverso (cGAN)
    lo, span = fit_gan_minmax(bundle["X_train"])
    syn_gan = cgan_gen.sample(min(500, eval_episodes * 2), label=1, device=device).cpu().numpy()
    syn_X = unscale_from_gan(syn_gan, lo, span).astype(np.float32)
    stress_env = ClinicalTreatmentEnv.from_medical_bundle(
        bundle,
        split="train",
        num_candidates=cfg.num_candidates,
        horizon=cfg.episode_horizon,
        seed=cfg.seed + 2026,
        synthetic_X=syn_X,
        synthetic_y_adverse=np.ones(len(syn_X), dtype=np.int8),
    )
    # Evaluar específicamente sobre los últimos `len(syn_X)` índices sintéticos
    stress_metrics = _evaluate_multiagent_test(
        stress_env, agents, evaluator, num_episodes=min(200, eval_episodes), seed=cfg.seed + 2026
    )

    summary = {
        "test_comparison": results,
        "gan_robustness_stress_test": stress_metrics,
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    generate_figures(RUNS_DIR / "training_history.json", results, RUNS_DIR / "figures")

    print("\n=== Resultados Comparativos en Test Reservado ===")
    for k, v in results.items():
        print(
            f"  {k:28s} | Return: {v['mean_return']:6.3f} | "
            f"Hit: {v['mean_hit_rate']:.3f} | Adv: {v['mean_adverse_rate']:.3f} | "
            f"H_norm: {v['mean_diversity']:.3f} | Cov: {v['catalog_coverage']:.3f}"
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación Multiagente — Equipo 7")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ckpt_p = Path(args.checkpoint) if args.checkpoint else None
    run_evaluation(
        checkpoint_path=ckpt_p,
        eval_episodes=args.episodes,
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
    )
