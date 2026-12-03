"""Agente 4: Evaluador de Calidad / Meta-Agente Router (Dueling Double DQN T3).

Juzga en tiempo real las propuestas de los 3 agentes recomendadores en competencia
(Content, Collaborative, Context-Aware), incorporando su confianza (z-score y margen),
consenso inter-agente, riesgo adverso y contexto clínico para seleccionar la mejor
recomendación en cada turno.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordinatorDuelingQNet(nn.Module):
    """Red Dueling Q para el Meta-Agente Router sobre los K=3 agentes."""

    def __init__(self, state_dim: int, num_agents: int = 3, hidden_dim: int = 128) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        half = max(32, hidden_dim // 2)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, half),
            nn.GELU(),
            nn.Linear(half, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, half),
            nn.GELU(),
            nn.Linear(half, num_agents),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        h = self.trunk(state)
        val = self.value_stream(h)
        adv = self.advantage_stream(h)
        return val + (adv - adv.mean(dim=-1, keepdim=True))


class QualityEvaluatorAgent:
    """Meta-Agente Router / Evaluador de Calidad con Dueling Double DQN."""

    name = "quality_evaluator"

    def __init__(
        self,
        num_agents: int = 3,
        hidden_dim: int = 128,
        lr: float = 5e-4,
        gamma: float = 0.90,
        tau: float = 0.02,
        buffer_capacity: int = 25_000,
        batch_size: int = 128,
        seed: int = 45,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.num_agents = int(num_agents)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)

        # Estado 33-D:
        #   6 context_scalars
        # + 3 * 8 features por propuesta ([prior, pop, svd_sim, novelty, adv_prior, net_clinical, z_score, margin])
        # + 3 indicadores de consenso por pares (p0==p1, p0==p2, p1==p2)
        self.state_dim = 6 + self.num_agents * 8 + 3

        self.q_net = CoordinatorDuelingQNet(self.state_dim, self.num_agents, hidden_dim).to(self.device)
        self.target_net = CoordinatorDuelingQNet(self.state_dim, self.num_agents, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

        self.capacity = int(buffer_capacity)
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def encode_proposals(
        self,
        obs: dict[str, np.ndarray],
        proposed_slots: list[int],
        agent_scores: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Construye el vector de estado 33-D con señales clínicas, confianza y consenso."""
        cf = obs["cand_features"]
        valid_mask = obs["valid_mask"] > 0.5
        prop_feats: list[np.ndarray] = []

        for idx, slot in enumerate(proposed_slots):
            base = cf[slot, :5]  # [prior, pop, svd_sim, novelty, adverse_prior]
            net_clinical = np.float32(base[0] - base[4])

            if agent_scores is not None and idx < len(agent_scores):
                sc = np.asarray(agent_scores[idx], dtype=np.float32)
                valid_sc = sc[valid_mask] if np.any(valid_mask) else sc
                mean_sc = float(np.mean(valid_sc))
                std_sc = float(np.std(valid_sc)) + 1e-6
                z_score = np.float32(np.clip((float(sc[slot]) - mean_sc) / std_sc, -3.0, 3.0))
                if len(valid_sc) >= 2:
                    top2 = np.partition(valid_sc, -2)[-2:]
                    margin = np.float32(np.clip((top2[1] - top2[0]) / std_sc, 0.0, 3.0))
                else:
                    margin = np.float32(0.0)
            else:
                z_score = np.float32(0.0)
                margin = np.float32(0.0)

            prop_feats.append(
                np.concatenate([base, np.array([net_clinical, z_score, margin], dtype=np.float32)])
            )

        p0, p1, p2 = proposed_slots[0], proposed_slots[1], proposed_slots[2]
        consensus = np.array(
            [float(p0 == p1), float(p0 == p2), float(p1 == p2)],
            dtype=np.float32,
        )
        return np.concatenate([obs["context_scalars"], *prop_feats, consensus]).astype(np.float32)

    @torch.no_grad()
    def select_agent(
        self,
        state: np.ndarray,
        epsilon: float = 0.0,
        deterministic: bool = False,
    ) -> int:
        if not deterministic and self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.num_agents))
        self.q_net.eval()
        s_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_vals = self.q_net(s_t).squeeze(0).cpu().numpy()
        return int(np.argmax(q_vals))

    @torch.no_grad()
    def route_ensemble_action(
        self,
        obs: dict[str, np.ndarray],
        state: np.ndarray,
        agent_scores: list[np.ndarray],
        temperature: float = 0.25,
    ) -> tuple[int, int]:
        """Combina los 2 agentes mejor puntuados por el Router (Top-2 Gating)."""
        self.q_net.eval()
        s_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_router = self.q_net(s_t).squeeze(0)

        top2_idx = torch.topk(q_router, min(2, self.num_agents)).indices
        masked_q = torch.full_like(q_router, -1e9)
        masked_q[top2_idx] = q_router[top2_idx]
        weights = F.softmax(masked_q / max(1e-4, temperature), dim=-1).cpu().numpy()

        valid_mask = obs["valid_mask"] > 0.5
        combined = np.zeros_like(obs["valid_mask"], dtype=np.float32)
        for idx, sc in enumerate(agent_scores):
            if weights[idx] <= 0.0:
                continue
            sc_arr = np.asarray(sc, dtype=np.float32)
            valid_sc = sc_arr[valid_mask] if np.any(valid_mask) else sc_arr
            z = (sc_arr - float(np.mean(valid_sc))) / (float(np.std(valid_sc)) + 1e-6)
            combined += float(weights[idx]) * z

        masked = np.where(valid_mask, combined, -1e9)
        action = int(np.argmax(masked))
        dominant_agent = int(np.argmax(weights))
        return action, dominant_agent

    def store_transition(
        self,
        state: np.ndarray,
        agent_idx: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        i = self.ptr
        self.states[i] = state
        self.actions[i] = int(agent_idx)
        self.rewards[i] = float(reward)
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self) -> float | None:
        if self.size < self.batch_size:
            return None
        idx = self.rng.integers(0, self.size, size=self.batch_size)
        s = torch.as_tensor(self.states[idx], device=self.device)
        a = torch.as_tensor(self.actions[idx], device=self.device)
        r = torch.as_tensor(self.rewards[idx], device=self.device)
        ns = torch.as_tensor(self.next_states[idx], device=self.device)
        d = torch.as_tensor(self.dones[idx], device=self.device)

        self.q_net.train()
        q_sa = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_best = self.q_net(ns).argmax(dim=1, keepdim=True)
            next_q = self.target_net(ns).gather(1, next_best).squeeze(1)
            target = r + self.gamma * (1.0 - d) * next_q

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.optimizer.step()

        with torch.no_grad():
            for tp, op in zip(self.target_net.parameters(), self.q_net.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(op.data, alpha=self.tau)

        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.q_net.load_state_dict(state["q_net"])
        self.target_net.load_state_dict(state["target_net"])
