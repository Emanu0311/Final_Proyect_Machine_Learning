"""Workshop 5 — Generator, Discriminator, and Critic for tabular GAN (64-D interaction vectors).

Operates on the 64-dimensional continuous vectors from Workshop 4 (leak-free interaction
profiles). Therefore we use fully connected (MLP) layers as recommended for tabular data,
with Tanh at the generator output since input features are standardized/bounded.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch import nn

# data vector dimension (64-D from Workshop 4) and input noise dimension
DATA_DIM = 64
NOISE_DIM = 64


class Generator(nn.Module):
    """Generator G: maps a noise vector z to a synthetic 64-D vector."""

    def __init__(self, noise_dim: int = NOISE_DIM, data_dim: int = DATA_DIM, hidden: int = 256):
        super().__init__()
        self.noise_dim = int(noise_dim)
        self.data_dim = int(data_dim)
        # simple network: noise -> 256 -> 256 -> 64, with BatchNorm and ReLU (DCGAN guideline for G)
        self.net = nn.Sequential(
            nn.Linear(self.noise_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.data_dim),
            nn.Tanh(),  # output bounded in [-1, 1] for normalized data
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Generate n synthetic samples from Gaussian noise."""
        self.eval()
        z = torch.randn(n, self.noise_dim, device=device)
        return self.forward(z)


class Discriminator(nn.Module):
    """Discriminator D for vanilla GAN: classifies real (1) vs fake (0) with Sigmoid."""

    def __init__(self, data_dim: int = DATA_DIM, hidden: int = 256):
        super().__init__()
        self.data_dim = int(data_dim)
        # LeakyReLU in D (DCGAN guideline). Dropout to prevent D from winning too quickly.
        self.net = nn.Sequential(
            nn.Linear(self.data_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),  # probability of being real
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class Critic(nn.Module):
    """Critic for WGAN-GP: same architecture as D but WITHOUT Sigmoid (returns a real-valued score).

    BatchNorm is omitted here because it breaks the WGAN-GP gradient penalty
    (GP is computed per sample and BatchNorm mixes batch samples). LayerNorm is used instead.
    """

    def __init__(self, data_dim: int = DATA_DIM, hidden: int = 256):
        super().__init__()
        self.data_dim = int(data_dim)
        self.net = nn.Sequential(
            nn.Linear(self.data_dim, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),  # real-valued score, no final activation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ConditionalGenerator(nn.Module):
    """Conditional generator (cGAN): concatenates class label embedding to noise.

    In the clinical domain, the discrete label indicates adverse risk in {0, 1}.
    """

    def __init__(self, noise_dim: int = NOISE_DIM, data_dim: int = DATA_DIM, n_classes: int = 2, hidden: int = 256):
        super().__init__()
        self.noise_dim = int(noise_dim)
        self.data_dim = int(data_dim)
        self.n_classes = int(n_classes)
        # class embedding to concatenate with noise
        self.label_emb = nn.Embedding(self.n_classes, self.n_classes)
        self.net = nn.Sequential(
            nn.Linear(self.noise_dim + self.n_classes, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.data_dim),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = self.label_emb(labels)
        return self.net(torch.cat([z, c], dim=-1))

    @torch.no_grad()
    def sample(self, n: int, label: int, device: torch.device) -> torch.Tensor:
        """Generate n samples for a specific class (label)."""
        self.eval()
        z = torch.randn(n, self.noise_dim, device=device)
        labels = torch.full((n,), int(label), dtype=torch.long, device=device)
        return self.forward(z, labels)


class ConditionalDiscriminator(nn.Module):
    """Conditional discriminator: concatenates class label embedding to input features."""

    def __init__(self, data_dim: int = DATA_DIM, n_classes: int = 2, hidden: int = 256):
        super().__init__()
        self.data_dim = int(data_dim)
        self.n_classes = int(n_classes)
        self.label_emb = nn.Embedding(self.n_classes, self.n_classes)
        self.net = nn.Sequential(
            nn.Linear(self.data_dim + self.n_classes, hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = self.label_emb(labels)
        return self.net(torch.cat([x, c], dim=-1)).squeeze(-1)


if __name__ == "__main__":
    # quick sanity check of tensor shapes
    torch.manual_seed(42)
    g = Generator()
    d = Discriminator()
    c = Critic()
    z = torch.randn(8, NOISE_DIM)
    fake = g(z)
    print("Generator  ->", tuple(z.shape), "to", tuple(fake.shape))
    print("Discrim.   ->", tuple(d(fake).shape))
    print("Critic     ->", tuple(c(fake).shape))

    cg = ConditionalGenerator()
    cd = ConditionalDiscriminator()
    labels = torch.randint(0, 2, (8,))
    cfake = cg(z, labels)
    print("cGAN gen   ->", tuple(cfake.shape), "| cGAN disc ->", tuple(cd(cfake, labels).shape))
