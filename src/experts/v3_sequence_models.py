"""Temporal sequence models and causal episode-window alignment for V3 experts."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class CausalConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int, dropout: float):
        super().__init__()
        self.dilation = dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, dilation=dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _apply_conv(self, conv: nn.Conv1d, values: torch.Tensor) -> torch.Tensor:
        padding = self.dilation * (conv.kernel_size[0] - 1)
        return conv(F.pad(values, (padding, 0)))

    @staticmethod
    def _normalize(norm: nn.LayerNorm, values: torch.Tensor) -> torch.Tensor:
        return norm(values.transpose(1, 2)).transpose(1, 2)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.residual(values)
        values = self._apply_conv(self.conv1, values)
        values = self.dropout(F.gelu(self._normalize(self.norm1, values)))
        values = self._apply_conv(self.conv2, values)
        values = self.dropout(self._normalize(self.norm2, values))
        return F.gelu(values + residual)


class V3SequenceExpert(nn.Module):
    """TCN or GRU multi-head classifier and non-crossing return quantile model."""

    def __init__(
        self,
        input_size: int,
        architecture: str,
        hidden_size: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("input_size y hidden_size deben ser positivos")
        if architecture not in {"tcn", "gru"}:
            raise ValueError(f"Arquitectura secuencial no admitida: {architecture}")
        self.architecture = architecture
        if architecture == "tcn":
            self.encoder = nn.Sequential(
                CausalConvBlock(input_size, hidden_size, dilation=1, dropout=dropout),
                CausalConvBlock(hidden_size, hidden_size, dilation=2, dropout=dropout),
                CausalConvBlock(hidden_size, hidden_size, dilation=4, dropout=dropout),
            )
        else:
            self.encoder = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
            )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 4),
        )

    def forward(self, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if values.ndim != 3:
            raise ValueError("La entrada del experto secuencial debe tener forma (N, W, F)")
        if self.architecture == "tcn":
            encoded = self.encoder(values.transpose(1, 2))[:, :, -1]
        else:
            encoded, _ = self.encoder(values)
            encoded = encoded[:, -1]
        output = self.head(encoded)
        median = output[:, 1]
        quantiles = torch.stack(
            [
                median - F.softplus(output[:, 2]),
                median,
                median + F.softplus(output[:, 3]),
            ],
            dim=1,
        )
        return output[:, 0], quantiles


@dataclass
class SequenceScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train_windows: np.ndarray) -> "SequenceScaler":
        if train_windows.ndim != 3 or len(train_windows) == 0:
            raise ValueError("Se requieren ventanas train no vacías de forma (N, W, F)")
        flattened = train_windows.reshape(-1, train_windows.shape[-1]).astype(np.float64)
        mean = flattened.mean(axis=0)
        scale = flattened.std(axis=0)
        scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
        return cls(mean=mean, scale=scale)

    def transform(self, windows: np.ndarray) -> np.ndarray:
        normalized = (windows - self.mean.astype(np.float32)) / self.scale.astype(np.float32)
        return np.clip(normalized, -8.0, 8.0).astype(np.float32, copy=False)


def align_episode_sequences(
    episodes: pd.DataFrame,
    features: pd.DataFrame,
    feature_names: Sequence[str],
    window_size: int,
    interval: pd.Timedelta,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Align each episode to a complete, contiguous, causal feature window ending at entry."""
    required_episodes = {"symbol", "decision_date"}
    required_features = {"symbol", "date", *feature_names}
    if not required_episodes.issubset(episodes.columns):
        raise ValueError(f"Faltan columnas de episodios: {sorted(required_episodes - set(episodes.columns))}")
    if not required_features.issubset(features.columns):
        raise ValueError(f"Faltan columnas de features: {sorted(required_features - set(features.columns))}")
    if window_size < 1 or interval <= pd.Timedelta(0):
        raise ValueError("window_size e interval deben ser positivos")
    if features.duplicated(["symbol", "date"]).any():
        raise ValueError("Features duplicadas por símbolo y timestamp.")

    feature_frame = features[["symbol", "date", *feature_names]].copy()
    feature_frame["date"] = pd.to_datetime(feature_frame["date"], utc=True, errors="raise")
    feature_frame = feature_frame.sort_values(["symbol", "date"])
    groups: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for symbol, group in feature_frame.groupby("symbol", sort=False):
        dates = (
            group["date"]
            .dt.tz_localize(None)
            .to_numpy(dtype="datetime64[ns]")
            .astype(np.int64)
        )
        values = (
            group[list(feature_names)]
            .apply(pd.to_numeric, errors="raise")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )
        groups[str(symbol)] = (dates, values)

    interval_ns = interval.value
    valid_rows: List[int] = []
    windows: List[np.ndarray] = []
    decision_dates = pd.to_datetime(episodes["decision_date"], utc=True, errors="raise")
    for row_id, (symbol, decision_date) in enumerate(
        zip(episodes["symbol"].astype(str), decision_dates)
    ):
        group = groups.get(symbol)
        if group is None:
            continue
        dates, values = group
        end = int(np.searchsorted(dates, decision_date.value))
        if end >= len(dates) or dates[end] != decision_date.value or end + 1 < window_size:
            continue
        start = end + 1 - window_size
        if window_size > 1 and not np.all(np.diff(dates[start : end + 1]) == interval_ns):
            continue
        valid_rows.append(row_id)
        windows.append(values[start : end + 1])

    aligned = episodes.iloc[valid_rows].copy().reset_index(drop=True)
    if not windows:
        return aligned, np.empty((0, window_size, len(feature_names)), dtype=np.float32)
    return aligned, np.stack(windows).astype(np.float32, copy=False)


def _weighted_loss(
    logits: torch.Tensor,
    quantiles: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    binary_targets = (targets > 0).to(dtype=torch.float32)
    binary_loss = F.binary_cross_entropy_with_logits(logits, binary_targets, reduction="none")
    taus = torch.tensor([0.1, 0.5, 0.9], device=targets.device, dtype=targets.dtype)
    errors = targets[:, None] - quantiles
    pinball = torch.maximum(taus * errors, (taus - 1.0) * errors).mean(dim=1)
    per_sample = binary_loss + pinball
    return torch.sum(per_sample * weights) / torch.clamp(weights.sum(), min=1e-8)


def fit_sequence_expert(
    model: V3SequenceExpert,
    train_windows: np.ndarray,
    train_returns: np.ndarray,
    train_weights: np.ndarray,
    calibration_windows: np.ndarray,
    calibration_returns: np.ndarray,
    calibration_weights: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    patience: int = 5,
    learning_rate: float = 1e-3,
    random_state: int = 42,
) -> Dict[str, List[float] | int]:
    """Fit on train and early-stop on the purged calibration block."""
    if len(train_windows) == 0 or len(calibration_windows) == 0:
        raise ValueError("Train y calibración deben contener ventanas")
    if len(train_windows) != len(train_returns) or len(train_windows) != len(train_weights):
        raise ValueError("Las longitudes de ventanas, retornos y pesos train deben coincidir")
    if len(calibration_windows) != len(calibration_returns) or len(calibration_windows) != len(calibration_weights):
        raise ValueError("Las longitudes de ventanas, retornos y pesos de calibración deben coincidir")
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size y patience deben ser positivos")

    torch.manual_seed(random_state)
    np.random.seed(random_state)
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    train_tensors = TensorDataset(
        torch.as_tensor(train_windows, dtype=torch.float32),
        torch.as_tensor(train_returns, dtype=torch.float32),
        torch.as_tensor(train_weights, dtype=torch.float32),
    )
    loader = DataLoader(
        train_tensors,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(random_state),
    )
    val_x = torch.as_tensor(calibration_windows, dtype=torch.float32, device=device)
    val_y = torch.as_tensor(calibration_returns, dtype=torch.float32, device=device)
    val_w = torch.as_tensor(calibration_weights, dtype=torch.float32, device=device)

    history: Dict[str, List[float] | int] = {"train_loss": [], "calibration_loss": []}
    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    for epoch in range(epochs):
        model.train()
        batch_losses = []
        for batch_x, batch_y, batch_w in loader:
            optimizer.zero_grad()
            logits, quantiles = model(batch_x.to(device))
            loss = _weighted_loss(logits, quantiles, batch_y.to(device), batch_w.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            val_logits, val_quantiles = model(val_x)
            val_loss = float(_weighted_loss(val_logits, val_quantiles, val_y, val_w))
        train_loss = float(np.mean(batch_losses))
        history["train_loss"].append(train_loss)
        history["calibration_loss"].append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("El entrenamiento secuencial no produjo un checkpoint válido")
    model.load_state_dict(best_state)
    model.eval()
    history["best_epoch"] = int(np.argmin(history["calibration_loss"]) + 1)
    return history
