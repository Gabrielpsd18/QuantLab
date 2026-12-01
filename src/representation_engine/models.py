"""
Arquitecturas de redes neuronales para el motor de representación del mercado (N1 y N2).
Implementa un autoencoder temporal CNN 1D / TCN para comprimir ventanas secuenciales
del mercado en una representación latente compacta z_t.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1DEncoder(nn.Module):
    """N1 / Codificador: comprime ventanas secuenciales (B, W, F) en el vector latente z (B, D)."""

    def __init__(
        self,
        num_features: int,
        latent_dim: int = 32,
        channels: list[int] | None = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        ch = channels or [64, 128, 128]

        self.net = nn.Sequential(
            # Bloque 1: reduce a la mitad la dimensión temporal.
            nn.Conv1d(num_features, ch[0], kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(ch[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=2, stride=2),

            # Bloque 2: vuelve a reducir a la mitad la dimensión temporal.
            nn.Conv1d(ch[0], ch[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(ch[1]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=2, stride=2),

            # Bloque 3: agrega patrones temporales antes del pooling adaptativo.
            nn.Conv1d(ch[1], ch[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(ch[2]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),  # (B, ch[2], 1)
        )

        self.fc_latent = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch[2], latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parámetros
        ----------
        x : torch.Tensor
            Tensor de entrada de forma (B, W, F).

        Devuelve
        -------
        torch.Tensor
            Representación latente z de forma (B, latent_dim).
        """
        # Permutar de (B, W, F) a (B, F, W) para Conv1d
        x_trans = x.transpose(1, 2)
        features = self.net(x_trans)
        z = self.fc_latent(features)
        return z


class CNN1DDecoder(nn.Module):
    """N2 Decodificador: reconstruye ventanas secuenciales (B, W, F) a partir del vector latente z."""

    def __init__(
        self,
        num_features: int,
        latent_dim: int = 32,
        window_size: int = 60,
        initial_channels: int = 128,
    ):
        super().__init__()
        if window_size <= 0:
            raise ValueError("window_size debe ser un entero positivo")
        self.window_size = window_size
        self.initial_length = math.ceil(window_size / 4)
        self.initial_channels = initial_channels

        self.fc_expand = nn.Sequential(
            nn.Linear(latent_dim, initial_channels * self.initial_length),
            nn.GELU(),
        )

        self.deconv_net = nn.Sequential(
            # Bloque 1: duplica la longitud temporal.
            nn.ConvTranspose1d(
                initial_channels,
                64,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm1d(64),
            nn.GELU(),

            # Bloque 2: duplica de nuevo; la salida se recorta a window_size.
            nn.ConvTranspose1d(
                64,
                num_features,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Parámetros
        ----------
        z : torch.Tensor
            Vector latente de forma (B, latent_dim).

        Devuelve
        -------
        torch.Tensor
            Ventana reconstruida x_hat de forma (B, W, F).
        """
        h = self.fc_expand(z)
        h = h.view(-1, self.initial_channels, self.initial_length)
        out_trans = self.deconv_net(h)
        out_trans = out_trans[..., : self.window_size]
        x_hat = out_trans.transpose(1, 2)
        return x_hat


class TemporalAutoencoder(nn.Module):
    """Autoencoder temporal completo que combina CNN1DEncoder y CNN1DDecoder."""

    def __init__(
        self,
        num_features: int,
        latent_dim: int = 32,
        dropout: float = 0.2,
        window_size: int = 60,
    ):
        super().__init__()
        self.encoder = CNN1DEncoder(num_features=num_features, latent_dim=latent_dim, dropout=dropout)
        self.decoder = CNN1DDecoder(
            num_features=num_features,
            latent_dim=latent_dim,
            window_size=window_size,
        )
        self.latent_dim = latent_dim
        self.window_size = window_size

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


class CausalResidualBlock(nn.Module):
    """Residual TCN block whose output at t only depends on inputs up to t."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int, dropout: float):
        super().__init__()
        self.dilation = dilation
        self.kernel_size = 3
        self.conv1 = nn.Conv1d(in_channels, out_channels, self.kernel_size, dilation=dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, self.kernel_size, dilation=dilation)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def _causal_conv(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        padding = self.dilation * (self.kernel_size - 1)
        return conv(F.pad(x, (padding, 0)))

    @staticmethod
    def _normalize(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = self._causal_conv(self.conv1, x)
        x = self.dropout(self.activation(self._normalize(self.norm1, x)))
        x = self._causal_conv(self.conv2, x)
        x = self.dropout(self._normalize(self.norm2, x))
        return self.activation(x + residual)


class V3TemporalAutoencoder(nn.Module):
    """Causal dilated TCN autoencoder used by the V3 representation engine."""

    def __init__(
        self,
        num_features: int,
        latent_dim: int,
        window_size: int,
        channels: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        if num_features <= 0 or latent_dim <= 0 or window_size <= 0:
            raise ValueError("num_features, latent_dim y window_size deben ser positivos")
        self.encoder = nn.Sequential(
            CausalResidualBlock(num_features, channels, dilation=1, dropout=dropout),
            CausalResidualBlock(channels, channels, dilation=2, dropout=dropout),
            CausalResidualBlock(channels, channels, dilation=4, dropout=dropout),
            CausalResidualBlock(channels, channels, dilation=8, dropout=dropout),
        )
        self.fc_latent = nn.Sequential(nn.Linear(channels, latent_dim), nn.LayerNorm(latent_dim))
        self.decoder = CNN1DDecoder(
            num_features=num_features,
            latent_dim=latent_dim,
            window_size=window_size,
        )
        self.latent_dim = latent_dim
        self.window_size = window_size

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x.transpose(1, 2))
        return self.fc_latent(encoded[:, :, -1])

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z
