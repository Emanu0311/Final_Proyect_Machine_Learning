"""Agente 3: Recomendador Consciente del Contexto (MLP Clínico T2 + Actor-Critic T3).

Procesa el vector clínico del paciente (64-D), los escalares de trayectoria
(adherencia, fallos consecutivos, eventos adversos, diversidad) y las características
de los candidatos mediante una arquitectura Actor-Critic estocástica con regularización
de entropía para equilibrar exploración, seguridad clínica y adherencia.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.agents.base_agent import BaseRecommenderAgent


class ContextActorCriticNet(nn.Module):
    """Red Actor-Critic compartida por candidato sobre contexto clínico del paciente."""

    def __init__(
        self,
        patient_dim: int = 64,
        slot_feat_dim: int = 6,
        context_dim: int = 6,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.patient_dim = int(patient_dim)
        self.slot_feat_dim = int(slot_feat_dim)
        self.context_dim = int(context_dim)

        ctx_h = max(32, hidden_dim // 2)
        self.context_encoder = nn.Sequential(
            nn.Linear(self.patient_dim + self.context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, ctx_h),
            nn.GELU(),
        )
        self.actor_slot = nn.Sequential(
            nn.Linear(self.slot_feat_dim + ctx_h, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(ctx_h, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        patient_ctx: torch.Tensor,
        cand_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze = patient_ctx.dim() == 1
        if squeeze:
            patient_ctx = patient_ctx.unsqueeze(0)
            cand_feats = cand_feats.unsqueeze(0)
        b, m, _ = cand_feats.shape
        h_ctx = self.context_encoder(patient_ctx)
        h_exp = h_ctx.unsqueeze(1).expand(b, m, -1)
        logits = self.actor_slot(torch.cat([cand_feats, h_exp], dim=-1)).squeeze(-1)
        value = self.critic_head(h_ctx).squeeze(-1)
        if squeeze:
            return logits.squeeze(0), value.squeeze(0)
        return logits, value


class ContextAwareRecommenderAgent(BaseRecommenderAgent):
    """Recomendador consciente del contexto clínico con Actor-Critic (A2C)."""

    name = "context_actor_critic"

    def __init__(
        self,
        patient_dim: int = 64,
        num_candidates: int = 20,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.90,
        entropy_coef: float = 0.02,
        seed: int = 44,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.patient_dim = int(patient_dim)
        self.num_candidates = int(num_candidates)
        self.gamma = float(gamma)
        self.entropy_coef = float(entropy_coef)
        self.rng = np.random.default_rng(seed)

        self.net = ContextActorCriticNet(
            patient_dim=self.patient_dim,
            slot_feat_dim=6,
            context_dim=6,
            hidden_dim=hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self._episode_steps: list[tuple[torch.Tensor, torch.Tensor, float]] = []

    def encode_observation(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([obs["patient_vec"], obs["context_scalars"]]).astype(np.float32)

    def act(
        self,
        obs: dict[str, np.ndarray],
        epsilon: float = 0.0,
        deterministic: bool = False,
    ) -> tuple[int, np.ndarray]:
        p_ctx = torch.as_tensor(
            self.encode_observation(obs), dtype=torch.float32, device=self.device
        )
        c_feats = torch.as_tensor(obs["cand_features"], dtype=torch.float32, device=self.device)
        valid_mask = torch.as_tensor(obs["valid_mask"], dtype=torch.float32, device=self.device)

        if deterministic:
            self.net.eval()
            with torch.no_grad():
                logits, _ = self.net(p_ctx, c_feats)
                masked_logits = logits.masked_fill(valid_mask < 0.5, -1e9)
                probs = F.softmax(masked_logits, dim=-1)
                action = int(torch.argmax(probs).item())
                return action, probs.cpu().numpy().astype(np.float32)

        self.net.train()
        logits, value = self.net(p_ctx, c_feats)
        masked_logits = logits.masked_fill(valid_mask < 0.5, -1e9)
        dist = Categorical(logits=masked_logits)
        if self.rng.random() < epsilon * 0.25:
            valid_idx = np.flatnonzero(obs["valid_mask"] > 0.5)
            act_int = int(self.rng.choice(valid_idx)) if len(valid_idx) > 0 else 0
            action_t = torch.tensor(act_int, device=self.device)
        else:
            action_t = dist.sample()

        log_prob = dist.log_prob(action_t)
        entropy = dist.entropy()
        self._last_step_cache = (log_prob, value, entropy)
        return int(action_t.item()), dist.probs.detach().cpu().numpy().astype(np.float32)

    def store_transition(self, reward: float, **kwargs: Any) -> None:
        if hasattr(self, "_last_step_cache"):
            log_prob, value, entropy = self._last_step_cache
            self._episode_steps.append((log_prob, value, float(reward)))
            if not hasattr(self, "_entropies"):
                self._entropies: list[torch.Tensor] = []
            self._entropies.append(entropy)

    def update(self) -> float | None:
        if not self._episode_steps:
            return None

        returns: list[float] = []
        g = 0.0
        for _, _, r in reversed(self._episode_steps):
            g = r + self.gamma * g
            returns.insert(0, g)

        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
        log_probs = torch.stack([s[0] for s in self._episode_steps])
        values = torch.stack([s[1] for s in self._episode_steps])
        entropies = torch.stack(self._entropies)

        advantages = returns_t - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        actor_loss = -(log_probs * advantages).mean()
        critic_loss = F.smooth_l1_loss(values, returns_t)
        entropy_loss = -self.entropy_coef * entropies.mean()
        loss = actor_loss + 0.5 * critic_loss + entropy_loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.optimizer.step()

        self._episode_steps.clear()
        self._entropies.clear()
        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {"net": self.net.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.net.load_state_dict(state["net"])
