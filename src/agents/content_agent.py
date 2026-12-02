"""Agente 1: Recomendador Basado en Contenido (Autoencoder T4 + Dueling Double DQN T3).

Usa el Autoencoder (o VAE) del Taller 4 para proyectar tanto el perfil del paciente
como los perfiles de los fármacos candidatos al espacio latente compacto `z_dim`,
calcula similitud coseno en espacio latente y entrena una red Dueling Double DQN
para optimizar la satisfacción y diversidad terapéutica.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base_agent import BaseRecommenderAgent, ReplayBuffer, soft_update


class SlotScorerDuelingNet(nn.Module):
    """Red Dueling Q compartida por slot (adaptada de Taller 3 `SlotDuelingQNetwork`)."""

    def __init__(self, slot_feat_dim: int, context_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.slot_feat_dim = int(slot_feat_dim)
        self.context_dim = int(context_dim)
        ctx_h = max(16, hidden_dim // 2)

        self.context_net = nn.Sequential(
            nn.Linear(self.context_dim, ctx_h),
            nn.LayerNorm(ctx_h),
            nn.ReLU(),
        )
        self.slot_net = nn.Sequential(
            nn.Linear(self.slot_feat_dim + ctx_h, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.adv_head = nn.Linear(hidden_dim // 2, 1)
        self.val_head = nn.Sequential(
            nn.Linear(ctx_h + hidden_dim // 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, state: torch.Tensor, num_candidates: int) -> torch.Tensor:
        squeeze = state.dim() == 1
        if squeeze:
            state = state.unsqueeze(0)
        b = state.shape[0]
        slot_end = num_candidates * self.slot_feat_dim
        x_slots = state[:, :slot_end].reshape(b, num_candidates, self.slot_feat_dim)
        ctx = self.context_net(state[:, slot_end:])
        ctx_exp = ctx.unsqueeze(1).expand(b, num_candidates, -1)
        h_slots = self.slot_net(torch.cat([x_slots, ctx_exp], dim=-1))
        adv = self.adv_head(h_slots).squeeze(-1)
        pooled = h_slots.mean(dim=1)
        val = self.val_head(torch.cat([ctx, pooled], dim=-1))
        q = val + (adv - adv.mean(dim=-1, keepdim=True))
        return q.squeeze(0) if squeeze else q


class ContentRecommenderAgent(BaseRecommenderAgent):
    """Recomendador basado en contenido con Autoencoder (T4) + Dueling Double DQN (T3)."""

    name = "content_ae_dqn"

    def __init__(
        self,
        autoencoder: nn.Module,
        num_candidates: int = 20,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.90,
        tau: float = 0.01,
        buffer_capacity: int = 20_000,
        batch_size: int = 64,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.autoencoder = autoencoder.to(self.device)
        self.autoencoder.eval()
        self.num_candidates = int(num_candidates)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)

        # Por cada candidato: [sim_latente_AE, novelty, drug_prior, adverse_prior, visited] -> 5 features
        self.slot_feat_dim = 5
        self.context_dim = 6  # context_scalars
        self.state_dim = self.num_candidates * self.slot_feat_dim + self.context_dim

        self.online_net = SlotScorerDuelingNet(
            self.slot_feat_dim, self.context_dim, hidden_dim
        ).to(self.device)
        self.target_net = SlotScorerDuelingNet(
            self.slot_feat_dim, self.context_dim, hidden_dim
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity, self.state_dim, self.num_candidates)

    @torch.no_grad()
    def _latent_similarity(self, patient_vec: np.ndarray, cand_profiles: np.ndarray) -> np.ndarray:
        self.autoencoder.eval()
        p_t = torch.as_tensor(patient_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        c_t = torch.as_tensor(cand_profiles, dtype=torch.float32, device=self.device)
        enc_p = self.autoencoder.encode(p_t)
        enc_c = self.autoencoder.encode(c_t)
        z_p = enc_p[0] if isinstance(enc_p, tuple) else enc_p
        z_c = enc_c[0] if isinstance(enc_c, tuple) else enc_c
        sim = F.cosine_similarity(z_p.expand_as(z_c), z_c, dim=-1)
        return sim.cpu().numpy().astype(np.float32)

    def encode_observation(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        sim_ae = self._latent_similarity(obs["patient_vec"], obs["cand_profiles"])
        cf = obs["cand_features"]
        # [sim_ae, novelty, prior, adverse_prior, visited]
        slot_feats = np.stack(
            [sim_ae, cf[:, 3], cf[:, 0], cf[:, 4], cf[:, 5]],
            axis=1,
        ).astype(np.float32)
        return np.concatenate([slot_feats.reshape(-1), obs["context_scalars"]]).astype(np.float32)

    @torch.no_grad()
    def act(
        self,
        obs: dict[str, np.ndarray],
        epsilon: float = 0.0,
        deterministic: bool = False,
    ) -> tuple[int, np.ndarray]:
        state = self.encode_observation(obs)
        valid_mask = obs["valid_mask"]
        s_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        self.online_net.eval()
        q_vals = self.online_net(s_t, self.num_candidates).cpu().numpy()

        valid_idx = np.flatnonzero(valid_mask > 0.5)
        if not deterministic and len(valid_idx) > 0 and self.rng.random() < epsilon:
            action = int(self.rng.choice(valid_idx))
        else:
            masked_q = np.where(valid_mask > 0.5, q_vals, -1e9)
            action = int(np.argmax(masked_q))
        return action, q_vals.astype(np.float32)

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid_mask: np.ndarray,
        next_valid_mask: np.ndarray,
    ) -> None:
        self.buffer.add(state, action, reward, next_state, done, valid_mask, next_valid_mask)

    def update(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones, _, next_masks = self.buffer.sample(
            self.batch_size, self.rng, self.device
        )
        self.online_net.train()
        q_all = self.online_net(states, self.num_candidates)
        q_sa = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_online = self.online_net(next_states, self.num_candidates)
            next_q_online = next_q_online.masked_fill(next_masks < 0.5, -1e9)
            best_next_actions = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target = self.target_net(next_states, self.num_candidates)
            next_val = next_q_target.gather(1, best_next_actions).squeeze(1)
            target = rewards + self.gamma * (1.0 - dones) * next_val

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
        self.optimizer.step()
        soft_update(self.target_net, self.online_net, self.tau)
        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.online_net.load_state_dict(state["online_net"])
        self.target_net.load_state_dict(state["target_net"])
