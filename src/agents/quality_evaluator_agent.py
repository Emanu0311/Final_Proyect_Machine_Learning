"""Agente 4: Evaluador de Calidad & Coordinador Multiagente (Q-Learning Neuronal T3).

Juzga en tiempo real las propuestas de los 3 agentes recomendadores en competencia
(Content, Collaborative, Context-Aware) y decide qué recomendación servir al paciente
para maximizar la utilidad clínica, diversidad terapéutica y seguridad (T6).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordinatorQNet(nn.Module):
    """Red neuronal que puntúa cuál de los K=3 agentes debe liderar el turno actual."""

    def __init__(self, state_dim: int, num_agents: int = 3, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_agents),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class QualityEvaluatorAgent:
    """Agente Evaluador de Calidad: coordina a los 3 recomendadores con RL."""

    name = "quality_evaluator"

    def __init__(
        self,
        num_agents: int = 3,
        hidden_dim: int = 64,
        lr: float = 5e-4,
        gamma: float = 0.90,
        buffer_capacity: int = 20_000,
        batch_size: int = 64,
        seed: int = 45,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.num_agents = int(num_agents)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)

        # Estado: 6 context_scalars + 3 * 5 features de la propuesta de cada agente = 21-D
        # Por cada propuesta: [prior, pop, svd_sim, novelty, adverse_prior]
        self.state_dim = 6 + self.num_agents * 5

        self.q_net = CoordinatorQNet(self.state_dim, self.num_agents, hidden_dim).to(self.device)
        self.target_net = CoordinatorQNet(self.state_dim, self.num_agents, hidden_dim).to(self.device)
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
    ) -> np.ndarray:
        """Construye el vector de estado 21-D a partir del contexto y las 3 propuestas."""
        cf = obs["cand_features"]
        prop_feats = []
        for slot in proposed_slots:
            # [prior, pop, svd_sim, novelty, adverse_prior]
            prop_feats.append(cf[slot, :5])
        return np.concatenate([obs["context_scalars"], *prop_feats]).astype(np.float32)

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
                tp.data.mul_(0.99).add_(op.data, alpha=0.01)

        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.q_net.load_state_dict(state["q_net"])
        self.target_net.load_state_dict(state["target_net"])
