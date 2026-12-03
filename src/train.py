"""Ciclo de entrenamiento Multiagente (Proyecto Final — Equipo 7, T1–T6).

Integra de forma secuencial y reproducible:
  1. Preprocesamiento clínico 64-D sin fuga de datos (T6, UCI Drug Review).
  2. Autoencoder tabular (T4) para representaciones latentes de pacientes/fármacos.
  3. Conditional GAN (T5) para generación de perfiles sintéticos de riesgo adverso.
  4. Entrenamiento simultáneo de 3 agentes recomendadores en competencia
     (Contenido, Colaborativo, Contexto) + 1 Agente Evaluador de Calidad (T2 + T3).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.agents.collaborative_agent import CollaborativeRecommenderAgent
from src.agents.content_agent import ContentRecommenderAgent
from src.agents.context_agent import ContextAwareRecommenderAgent
from src.agents.quality_evaluator_agent import QualityEvaluatorAgent
from src.config import (
    CHECKPOINTS_DIR,
    RUNS_DIR,
    ProjectConfig,
    get_device,
    set_global_seed,
)
from src.data.medical_preprocessing import (
    fit_gan_minmax,
    prepare_medical_datasets,
    scale_to_gan,
    unscale_from_gan,
)
from src.environment.clinical_rec_env import ClinicalTreatmentEnv
from src.models.autoencoder import StandardAutoencoder
from src.models.gan import ConditionalDiscriminator, ConditionalGenerator


def pretrain_autoencoder(
    X_train: np.ndarray,
    X_val: np.ndarray,
    cfg: ProjectConfig,
    device: torch.device,
) -> tuple[StandardAutoencoder, dict[str, float]]:
    """Pre-entrena el Autoencoder del Taller 4 sobre perfiles clínicos 64-D."""
    ae = StandardAutoencoder(
        input_dim=cfg.feature_dim,
        hidden_dims=(128, 64),
        z_dim=cfg.latent_dim,
        dropout_rate=0.10,
    ).to(device)
    optimizer = torch.optim.Adam(ae.parameters(), lr=cfg.ae_lr)
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X_train, dtype=torch.float32)),
        batch_size=cfg.ae_batch_size,
        shuffle=True,
    )

    best_val_mse = float("inf")
    best_state = None
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=device)

    for epoch in range(1, cfg.ae_epochs + 1):
        ae.train()
        for (xb,) in loader:
            xb = xb.to(device)
            x_hat, _ = ae(xb, noise_std=0.05)
            loss = nn.functional.mse_loss(x_hat, xb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_mse = float(ae.reconstruction_mse(X_val_t).mean().item())
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.cpu().clone() for k, v in ae.state_dict().items()}
        if epoch % max(1, cfg.ae_epochs // 4) == 0 or epoch == cfg.ae_epochs:
            print(f"[T4 Autoencoder] Época {epoch:02d}/{cfg.ae_epochs} | Val MSE: {val_mse:.5f}")

    if best_state is not None:
        ae.load_state_dict(best_state)
    return ae, {"ae_best_val_mse": best_val_mse}


def pretrain_cgan(
    X_train: np.ndarray,
    y_adv_train: np.ndarray,
    cfg: ProjectConfig,
    device: torch.device,
) -> tuple[ConditionalGenerator, np.ndarray, np.ndarray]:
    """Pre-entrena la cGAN del Taller 5 y genera muestras sintéticas de riesgo adverso."""
    lo, span = fit_gan_minmax(X_train)
    X_gan = scale_to_gan(X_train, lo, span)

    gen = ConditionalGenerator(
        noise_dim=cfg.gan_noise_dim,
        data_dim=cfg.feature_dim,
        n_classes=2,
        hidden=256,
    ).to(device)
    disc = ConditionalDiscriminator(
        data_dim=cfg.feature_dim,
        n_classes=2,
        hidden=256,
    ).to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.gan_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.gan_lr, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    loader = DataLoader(
        TensorDataset(
            torch.as_tensor(X_gan, dtype=torch.float32),
            torch.as_tensor(y_adv_train, dtype=torch.long),
        ),
        batch_size=cfg.gan_batch_size,
        shuffle=True,
    )

    for epoch in range(1, cfg.gan_epochs + 1):
        gen.train()
        disc.train()
        d_losses, g_losses = [], []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            bs = xb.size(0)
            real_lbl = torch.full((bs,), 0.9, device=device)
            fake_lbl = torch.zeros(bs, device=device)

            # Actualizar Discriminador
            z = torch.randn(bs, cfg.gan_noise_dim, device=device)
            fake_x = gen(z, yb).detach()
            d_loss = bce(disc(xb, yb), real_lbl) + bce(disc(fake_x, yb), fake_lbl)
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # Actualizar Generador
            z = torch.randn(bs, cfg.gan_noise_dim, device=device)
            gen_x = gen(z, yb)
            g_loss = bce(disc(gen_x, yb), torch.ones(bs, device=device))
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            d_losses.append(float(d_loss.item()))
            g_losses.append(float(g_loss.item()))

        if epoch % max(1, cfg.gan_epochs // 3) == 0 or epoch == cfg.gan_epochs:
            print(
                f"[T5 cGAN] Época {epoch:02d}/{cfg.gan_epochs} | "
                f"D_loss: {np.mean(d_losses):.4f} | G_loss: {np.mean(g_losses):.4f}"
            )

    n_syn = int(len(X_train) * cfg.gan_augment_ratio)
    if n_syn > 0:
        syn_gan = gen.sample(n_syn, label=1, device=device).cpu().numpy()
        syn_X = unscale_from_gan(syn_gan, lo, span).astype(np.float32)
        syn_y = np.ones(n_syn, dtype=np.int8)
    else:
        syn_X = np.zeros((0, cfg.feature_dim), dtype=np.float32)
        syn_y = np.zeros((0,), dtype=np.int8)

    return gen, syn_X, syn_y


@torch.no_grad()
def evaluate_multiagent_episodes(
    env: ClinicalTreatmentEnv,
    agents: list[Any],
    evaluator: QualityEvaluatorAgent,
    num_episodes: int,
    seed: int = 123,
) -> dict[str, float]:
    """Evalúa el ecosistema multiagente completo en modo determinista (sin exploración)."""
    returns, hit_rates, adv_rates, diversities = [], [], [], []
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
            chosen_idx = evaluator.select_agent(eval_state, epsilon=0.0, deterministic=True)
            win_counts[chosen_idx] += 1
            action = proposals[chosen_idx]

            obs, reward, terminated, truncated, info = env.step(action, chosen_agent_idx=chosen_idx)
            ep_ret += reward
            steps += 1
            done = terminated or truncated

        returns.append(ep_ret)
        hit_rates.append(info["hits_total"] / max(1, steps))
        adv_rates.append(info["adverse_total"] / max(1, steps))
        diversities.append(info["unique_drugs"] / max(1, steps))

    total_wins = max(1, int(win_counts.sum()))
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_hit_rate": float(np.mean(hit_rates)),
        "mean_adverse_rate": float(np.mean(adv_rates)),
        "mean_diversity": float(np.mean(diversities)),
        "content_share": float(win_counts[0] / total_wins),
        "collaborative_share": float(win_counts[1] / total_wins),
        "context_share": float(win_counts[2] / total_wins),
    }


def train_multiagent_system(
    cfg: ProjectConfig,
    use_gan_augmentation: bool = True,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo de entrenamiento multiagente (T1–T6)."""
    t0 = time.time()
    set_global_seed(cfg.seed)
    device = get_device()
    print(f"=== Iniciando Entrenamiento Multiagente | Dispositivo: {device} | Seed: {cfg.seed} ===")

    bundle = prepare_medical_datasets(
        val_fraction=cfg.val_fraction,
        max_train_rows=cfg.max_train_rows,
        max_test_rows=cfg.max_test_rows,
        seed=cfg.seed,
    )
    X_tr = bundle["X_train"]
    X_va = bundle["X_val"]
    y_adv_tr = bundle["y_adv_train"]

    # 1. Pre-entrenamiento T4 (Autoencoder)
    ae, ae_stats = pretrain_autoencoder(X_tr, X_va, cfg, device)

    # 2. Pre-entrenamiento T5 (cGAN)
    if use_gan_augmentation:
        cgan_gen, syn_X, syn_y = pretrain_cgan(X_tr, y_adv_tr, cfg, device)
    else:
        cgan_gen = ConditionalGenerator(
            noise_dim=cfg.gan_noise_dim, data_dim=cfg.feature_dim, n_classes=2, hidden=256
        ).to(device)
        syn_X, syn_y = None, None

    # 3. Entornos Multiagente (train con aumento GAN opcional, val puro)
    train_env = ClinicalTreatmentEnv.from_medical_bundle(
        bundle,
        split="train",
        num_candidates=cfg.num_candidates,
        horizon=cfg.episode_horizon,
        abandon_after_misses=cfg.abandon_after_misses,
        adverse_penalty=cfg.adverse_penalty,
        repeat_penalty=cfg.repeat_penalty,
        miss_reward=cfg.miss_reward,
        diversity_weight=cfg.diversity_weight,
        novelty_weight=cfg.novelty_weight,
        seed=cfg.seed,
        synthetic_X=syn_X,
        synthetic_y_adverse=syn_y,
    )
    val_env = ClinicalTreatmentEnv.from_medical_bundle(
        bundle,
        split="val",
        num_candidates=cfg.num_candidates,
        horizon=cfg.episode_horizon,
        abandon_after_misses=cfg.abandon_after_misses,
        adverse_penalty=cfg.adverse_penalty,
        repeat_penalty=cfg.repeat_penalty,
        miss_reward=cfg.miss_reward,
        diversity_weight=cfg.diversity_weight,
        novelty_weight=cfg.novelty_weight,
        seed=cfg.seed + 100,
    )

    # 4. Instanciar los 4 agentes
    content_agent = ContentRecommenderAgent(
        autoencoder=ae,
        num_candidates=train_env.num_candidates,
        hidden_dim=cfg.hidden_dim,
        lr=cfg.lr_dqn,
        gamma=cfg.gamma,
        tau=cfg.tau_target,
        buffer_capacity=cfg.replay_capacity,
        batch_size=cfg.batch_size,
        seed=cfg.seed + 1,
        device=device,
    )
    collab_agent = CollaborativeRecommenderAgent(
        num_candidates=train_env.num_candidates,
        hidden_dim=cfg.hidden_dim,
        lr=cfg.lr_dqn,
        gamma=cfg.gamma,
        tau=cfg.tau_target,
        buffer_capacity=cfg.replay_capacity,
        batch_size=cfg.batch_size,
        seed=cfg.seed + 2,
        device=device,
    )
    context_agent = ContextAwareRecommenderAgent(
        patient_dim=cfg.feature_dim,
        num_candidates=train_env.num_candidates,
        hidden_dim=cfg.hidden_dim,
        lr=cfg.lr_actor_critic,
        gamma=cfg.gamma,
        entropy_coef=cfg.entropy_coef,
        seed=cfg.seed + 3,
        device=device,
    )
    evaluator = QualityEvaluatorAgent(
        num_agents=3,
        hidden_dim=128,
        lr=cfg.lr_evaluator,
        gamma=cfg.gamma,
        tau=cfg.tau_target,
        buffer_capacity=cfg.replay_capacity,
        batch_size=cfg.batch_size,
        seed=cfg.seed + 4,
        device=device,
    )
    agents = [content_agent, collab_agent, context_agent]

    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    best_val_return = -float("inf")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_out = checkpoint_path or (CHECKPOINTS_DIR / "multiagent_best.pt")

    for ep in range(1, cfg.num_episodes + 1):
        frac = min(1.0, ep / max(1, cfg.eps_decay_episodes))
        eps = cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
        eps_router = max(cfg.eps_end, 0.50 * (1.0 - frac))

        obs, _ = train_env.reset()
        done = False
        ep_return = 0.0
        steps = 0
        ep_wins = np.zeros(3, dtype=np.int32)

        while not done:
            # Cada agente codifica su observación y propone un tratamiento + scores
            agent_states = [ag.encode_observation(obs) for ag in agents]
            acts_and_scores = [ag.act(obs, epsilon=eps, deterministic=False) for ag in agents]
            proposals = [a for a, _ in acts_and_scores]
            agent_scores = [s for _, s in acts_and_scores]

            eval_state = evaluator.encode_proposals(obs, proposals, agent_scores=agent_scores)
            chosen_idx = evaluator.select_agent(eval_state, epsilon=eps_router, deterministic=False)
            ep_wins[chosen_idx] += 1
            chosen_action = proposals[chosen_idx]

            next_obs, reward, terminated, truncated, info = train_env.step(
                chosen_action, chosen_agent_idx=chosen_idx
            )
            done = terminated or truncated
            ep_return += reward
            steps += 1

            # Transiciones para DQN (Agentes 1 y 2)
            for idx, ag in enumerate((content_agent, collab_agent)):
                next_s = ag.encode_observation(next_obs)
                # Señal de competencia: el ganador recibe recompensa completa; los demás señal de alineación
                ag_reward = reward + (0.08 if idx == chosen_idx else (-0.05 if proposals[idx] == chosen_action and reward < 0 else 0.02))
                ag.store_transition(
                    agent_states[idx],
                    proposals[idx],
                    ag_reward,
                    next_s,
                    done,
                    obs["valid_mask"],
                    next_obs["valid_mask"],
                )
                ag.update()

            # Transición para Actor-Critic (Agente 3)
            ctx_reward = reward + (0.08 if chosen_idx == 2 else 0.0)
            context_agent.store_transition(reward=ctx_reward)

            # Transición para Evaluador de Calidad (Agente 4)
            next_acts = [ag.act(next_obs, epsilon=0.0, deterministic=True) for ag in agents]
            next_proposals = [a for a, _ in next_acts]
            next_scores = [s for _, s in next_acts]
            next_eval_state = evaluator.encode_proposals(next_obs, next_proposals, agent_scores=next_scores)
            eval_reward = reward + (0.05 if not info["adverse"] else -0.10)
            evaluator.store_transition(eval_state, chosen_idx, eval_reward, next_eval_state, done)
            evaluator.update()

            obs = next_obs

        # Actualizar Actor-Critic al final del episodio
        context_agent.update()

        win_tot = max(1, int(ep_wins.sum()))
        history.append(
            {
                "episode": ep,
                "epsilon": float(eps),
                "return": float(ep_return),
                "hit_rate": float(info["hits_total"] / max(1, steps)),
                "adverse_rate": float(info["adverse_total"] / max(1, steps)),
                "diversity": float(info["unique_drugs"] / max(1, steps)),
                "content_share": float(ep_wins[0] / win_tot),
                "collaborative_share": float(ep_wins[1] / win_tot),
                "context_share": float(ep_wins[2] / win_tot),
            }
        )

        if ep % cfg.eval_interval == 0 or ep == cfg.num_episodes:
            val_metrics = evaluate_multiagent_episodes(
                val_env, agents, evaluator, num_episodes=cfg.eval_episodes, seed=cfg.seed + 500
            )
            val_metrics["episode"] = ep
            val_history.append(val_metrics)
            print(
                f"[Episodio {ep:04d}/{cfg.num_episodes}] "
                f"Val Return: {val_metrics['mean_return']:.3f} | "
                f"Hit: {val_metrics['mean_hit_rate']:.3f} | "
                f"Adv: {val_metrics['mean_adverse_rate']:.3f} | "
                f"Div: {val_metrics['mean_diversity']:.3f} | "
                f"Shares(C/CF/Ctx): {val_metrics['content_share']:.2f}/"
                f"{val_metrics['collaborative_share']:.2f}/{val_metrics['context_share']:.2f}"
            )

            if val_metrics["mean_return"] >= best_val_return:
                best_val_return = val_metrics["mean_return"]
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "autoencoder": ae.state_dict(),
                        "cgan_generator": cgan_gen.state_dict(),
                        "content_agent": content_agent.state_dict(),
                        "collaborative_agent": collab_agent.state_dict(),
                        "context_agent": context_agent.state_dict(),
                        "quality_evaluator": evaluator.state_dict(),
                        "best_val_metrics": val_metrics,
                    },
                    ckpt_out,
                )

    wall_time = time.time() - t0
    summary = {
        "wall_time_sec": round(wall_time, 2),
        "ae_stats": ae_stats,
        "best_val_return": best_val_return,
        "val_history": val_history,
        "train_history": history,
    }
    with open(RUNS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(RUNS_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    print(f"=== Entrenamiento finalizado en {wall_time:.1f}s | Mejor Val Return: {best_val_return:.3f} ===")
    print(f"Checkpoint guardado en: {ckpt_out}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento Multiagente — Equipo 7")
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--ae-epochs", type=int, default=12)
    parser.add_argument("--gan-epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gan", action="store_true", help="Desactivar aumento sintético cGAN (ablación)")
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = ProjectConfig(
        seed=args.seed,
        num_episodes=args.episodes,
        ae_epochs=args.ae_epochs,
        gan_epochs=args.gan_epochs,
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
    )
    train_multiagent_system(config, use_gan_augmentation=not args.no_gan)
