"""Shared base class and ReplayBuffer for the ecosystem's RL agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class ReplayBuffer:
    """Circular experience replay buffer for DQN agents (reused from Workshop 3)."""

    def __init__(self, capacity: int, state_dim: int, num_candidates: int) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.num_candidates = int(num_candidates)

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.valid_masks = np.zeros((self.capacity, self.num_candidates), dtype=np.float32)
        self.next_valid_masks = np.zeros((self.capacity, self.num_candidates), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid_mask: np.ndarray,
        next_valid_mask: np.ndarray,
    ) -> None:
        idx = self.ptr
        self.states[idx] = state
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        self.valid_masks[idx] = valid_mask
        self.next_valid_masks[idx] = next_valid_mask

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: torch.device
    ) -> tuple[torch.Tensor, ...]:
        indices = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.states[indices], device=device),
            torch.as_tensor(self.actions[indices], device=device),
            torch.as_tensor(self.rewards[indices], device=device),
            torch.as_tensor(self.next_states[indices], device=device),
            torch.as_tensor(self.dones[indices], device=device),
            torch.as_tensor(self.valid_masks[indices], device=device),
            torch.as_tensor(self.next_valid_masks[indices], device=device),
        )

    def __len__(self) -> int:
        return self.size


def soft_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """Soft target network update: target = tau * online + (1 - tau) * target."""
    with torch.no_grad():
        for t_param, o_param in zip(target.parameters(), online.parameters()):
            t_param.data.mul_(1.0 - tau).add_(o_param.data, alpha=tau)


class BaseRecommenderAgent(ABC):
    """Common interface for recommender agents (Neural Network + RL)."""

    name: str = "base"

    @abstractmethod
    def encode_observation(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Build the agent-specific state vector from `obs`."""

    @abstractmethod
    def act(
        self,
        obs: dict[str, np.ndarray],
        epsilon: float = 0.0,
        deterministic: bool = False,
    ) -> tuple[int, np.ndarray]:
        """Return `(slot_action, per_candidate_scores)`."""

    @abstractmethod
    def store_transition(self, *args: Any, **kwargs: Any) -> None:
        """Store a transition for learning."""

    @abstractmethod
    def update(self) -> float | None:
        """Run one RL optimization step and return the loss."""

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Serialize agent weights."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load agent weights."""
