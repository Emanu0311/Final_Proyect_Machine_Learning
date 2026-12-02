"""Standard Autoencoder (AE) and Variational Autoencoder (VAE) reciclados del Taller 4.

Aprenden representaciones latentes compactas de perfiles de pacientes/tratamientos (64-D -> z_dim).
"""

from __future__ import annotations

import torch
from torch import nn

FEATURE_DIM = 64
DEFAULT_Z_DIM = 16


class StandardAutoencoder(nn.Module):
    """Symmetric deep tabular Autoencoder with configurable bottleneck dimension z_dim."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dims: tuple[int, ...] = (128, 64),
        z_dim: int = DEFAULT_Z_DIM,
        dropout_rate: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.z_dim = int(z_dim)
        self.dropout_rate = float(dropout_rate)

        enc_layers: list[nn.Module] = []
        prev_dim = self.input_dim
        for h_dim in self.hidden_dims:
            enc_layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.GELU(),
                    nn.Dropout(self.dropout_rate),
                ]
            )
            prev_dim = h_dim
        enc_layers.append(nn.Linear(prev_dim, self.z_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        prev_dim = self.z_dim
        for h_dim in reversed(self.hidden_dims):
            dec_layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.GELU(),
                    nn.Dropout(self.dropout_rate),
                ]
            )
            prev_dim = h_dim
        dec_layers.append(nn.Linear(prev_dim, self.input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project input vector x into the bottleneck latent space z."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct input vector x_hat from latent code z."""
        return self.decoder(z)

    def forward(
        self, x: torch.Tensor, noise_std: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and noise_std > 0.0:
            x_in = x + noise_std * torch.randn_like(x)
        else:
            x_in = x
        z = self.encode(x_in)
        x_hat = self.decode(z)
        return x_hat, z

    @torch.no_grad()
    def reconstruction_mse(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-sample Mean Squared Error ||x - x_hat||^2 / D."""
        self.eval()
        x_hat, _ = self.forward(x, noise_std=0.0)
        return (x - x_hat).pow(2).mean(dim=-1)

    def get_config(self) -> dict:
        return {
            "model_type": "StandardAutoencoder",
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "z_dim": self.z_dim,
            "dropout_rate": self.dropout_rate,
        }


class VariationalAutoencoder(nn.Module):
    """Variational Autoencoder (beta-VAE) with reparameterization trick and ELBO objective."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dims: tuple[int, ...] = (128, 64),
        z_dim: int = DEFAULT_Z_DIM,
        beta: float = 1.0,
        dropout_rate: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.z_dim = int(z_dim)
        self.beta = float(beta)
        self.dropout_rate = float(dropout_rate)

        enc_layers: list[nn.Module] = []
        prev_dim = self.input_dim
        for h_dim in self.hidden_dims:
            enc_layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.GELU(),
                    nn.Dropout(self.dropout_rate),
                ]
            )
            prev_dim = h_dim
        self.encoder_trunk = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(prev_dim, self.z_dim)
        self.fc_logvar = nn.Linear(prev_dim, self.z_dim)

        dec_layers: list[nn.Module] = []
        prev_dim = self.z_dim
        for h_dim in reversed(self.hidden_dims):
            dec_layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.GELU(),
                    nn.Dropout(self.dropout_rate),
                ]
            )
            prev_dim = h_dim
        dec_layers.append(nn.Linear(prev_dim, self.input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.fc_mu.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc_logvar.weight, mean=0.0, std=0.02)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute latent Gaussian parameters (mu, logvar) for input x."""
        h = self.encoder_trunk(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(min=-8.0, max=6.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Differentiable sampling z = mu + sigma * epsilon, epsilon ~ N(0, I)."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct input vector x_hat from latent code z."""
        return self.decoder(z)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z

    @staticmethod
    def kl_divergence_per_sample(
        mu: torch.Tensor, logvar: torch.Tensor, normalize_by_dim: bool = True
    ) -> torch.Tensor:
        """Compute analytical KL(q(z|x) || N(0, I)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)."""
        kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        if normalize_by_dim:
            kl = kl / mu.shape[-1]
        return kl

    def compute_elbo_loss(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta_eff: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute total ELBO loss = L_recon + beta * L_KL."""
        if beta_eff is None:
            beta_eff = self.beta
        recon_per_sample = (x - x_hat).pow(2).mean(dim=-1)
        kl_per_sample = self.kl_divergence_per_sample(mu, logvar, normalize_by_dim=True)
        recon_loss = recon_per_sample.mean()
        kl_loss = kl_per_sample.mean()
        total_loss = recon_loss + float(beta_eff) * kl_loss
        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
        }

    @torch.no_grad()
    def anomaly_scores(
        self, x: torch.Tensor, beta_weight: float | None = None
    ) -> dict[str, torch.Tensor]:
        """Return both reconstruction MSE and combined ELBO (recon + beta * KL) anomaly scores."""
        self.eval()
        if beta_weight is None:
            beta_weight = self.beta
        mu, logvar = self.encode(x)
        x_hat = self.decode(mu)
        recon_mse = (x - x_hat).pow(2).mean(dim=-1)
        kl_div = self.kl_divergence_per_sample(mu, logvar, normalize_by_dim=True)
        elbo_score = recon_mse + float(beta_weight) * kl_div
        return {
            "recon_mse": recon_mse,
            "kl_div": kl_div,
            "elbo_score": elbo_score,
        }

    def get_config(self) -> dict:
        return {
            "model_type": "VariationalAutoencoder",
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "z_dim": self.z_dim,
            "beta": self.beta,
            "dropout_rate": self.dropout_rate,
        }
