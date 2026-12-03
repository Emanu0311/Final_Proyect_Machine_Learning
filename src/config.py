"""Configuración centralizada, semillas aleatorias e hiperparámetros del Proyecto Final.

Equipo 7 — Ecosistema de Recomendación Multiagente (Aplicación Médica T6).
Garantiza reproducibilidad total entre ejecuciones locales y Google Colab.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATASET_DIR = REPO_ROOT / "dataSet"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
RUNS_DIR = REPO_ROOT / "runs"


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fija semillas en Python, NumPy y PyTorch para reproducibilidad total."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Devuelve el dispositivo de cómputo disponible (CUDA si hay GPU, si no CPU)."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class ProjectConfig:
    """Hiperparámetros documentados del ecosistema multiagente (T1–T6)."""

    # Reproducibilidad y datos (T6: UCI Drug Review)
    seed: int = 42
    val_fraction: float = 0.15
    feature_dim: int = 64
    latent_dim: int = 16
    max_train_rows: int | None = None
    max_test_rows: int | None = None

    # Entorno Multiagente (T3 + T6)
    num_candidates: int = 20
    episode_horizon: int = 6
    abandon_after_misses: int = 3
    positive_rating_threshold: float = 7.0
    adverse_rating_threshold: float = 3.0
    adverse_penalty: float = -1.2
    repeat_penalty: float = -1.0
    miss_reward: float = -0.35
    diversity_weight: float = 0.25
    novelty_weight: float = 0.15

    # Pre-entrenamiento T4 (Autoencoder / VAE) y T5 (cGAN)
    ae_epochs: int = 12
    ae_lr: float = 1e-3
    ae_batch_size: int = 512
    gan_noise_dim: int = 32
    gan_epochs: int = 15
    gan_lr: float = 2e-4
    gan_batch_size: int = 256
    gan_augment_ratio: float = 0.20

    # Entrenamiento Multiagente RL (T2 + T3)
    num_episodes: int = 1500
    eval_interval: int = 100
    eval_episodes: int = 200
    batch_size: int = 128
    replay_capacity: int = 25_000
    gamma: float = 0.90
    lr_dqn: float = 5e-4
    lr_actor_critic: float = 4e-4
    lr_evaluator: float = 5e-4
    hidden_dim: int = 128
    tau_target: float = 0.02
    eps_start: float = 1.0
    eps_end: float = 0.03
    eps_decay_episodes: int = 600
    entropy_coef: float = 0.02

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
