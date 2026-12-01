"""Joint selection of style/technique candidates with calibrated return uncertainty."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


ARTIFACT_VERSION = 1
DEFAULT_ARTIFACT_PATH = (
    Path(__file__).resolve().parents[2]
    / "experiments/v3/joint_style_technique/model.pt"
)
MARKET_FEATURES = (
    "market_rsi_14",
    "market_adx_14",
    "market_atr_relative",
    "market_roc_5",
    "market_volume_relative_20",
    "market_dist_to_sma_50",
)
SCENARIO_STATES = (0, 1, 2)
REGIME_STATES = (-1, 0, 1, 2)
MAX_EPOCHS = 80
PATIENCE = 10
BATCH_SIZE = 2048
UNCERTAINTY_QUANTILE = 0.8


class JointStyleTechniqueNetwork(nn.Module):
    def __init__(self, input_width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_width, 64),
            nn.ReLU(),
            nn.Dropout(.15),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.win_head = nn.Linear(32, 1)
        self.return_head = nn.Linear(32, 1)
        self.variance_head = nn.Linear(32, 1)

    def forward(self, features):
        hidden = self.encoder(features)
        return (
            self.win_head(hidden).squeeze(1),
            self.return_head(hidden).squeeze(1),
            self.variance_head(hidden).squeeze(1).clamp(-8, 6),
        )


def encode_candidates(candidates, styles, experts):
    required = {
        *MARKET_FEATURES,
        "style",
        "expert_name",
        "expert_probability",
        "scenario_id",
        "regime_state",
        "sign",
    }
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"Faltan campos para codificar candidatos: {sorted(missing)}")
    unknown_styles = set(candidates["style"]).difference(styles)
    unknown_experts = set(candidates["expert_name"]).difference(experts)
    if unknown_styles or unknown_experts:
        raise ValueError(
            "Hay estilos o técnicas fuera del vocabulario del modelo: "
            f"estilos={sorted(unknown_styles)}, técnicas={sorted(unknown_experts)}"
        )

    scenario = pd.to_numeric(candidates.scenario_id, errors="raise").to_numpy()
    if not np.isin(scenario, SCENARIO_STATES).all():
        raise ValueError("El modelo conjunto requiere escenarios 0, 1 o 2.")
    regime = pd.to_numeric(candidates.regime_state, errors="raise").to_numpy()
    if not np.isin(regime, REGIME_STATES).all():
        raise ValueError("El modelo conjunto recibió un régimen HMM no soportado.")

    parts = [
        candidates.loc[:, MARKET_FEATURES].to_numpy(dtype=np.float32),
        candidates[["expert_probability", "sign"]].to_numpy(dtype=np.float32),
        np.column_stack([
            candidates["style"].eq(style) for style in styles
        ]).astype(np.float32),
        np.column_stack([
            candidates["expert_name"].eq(expert) for expert in experts
        ]).astype(np.float32),
        np.eye(len(SCENARIO_STATES), dtype=np.float32)[scenario.astype(int)],
        np.eye(len(REGIME_STATES), dtype=np.float32)[
            np.asarray([REGIME_STATES.index(int(state)) for state in regime])
        ],
    ]
    features = np.concatenate(parts, axis=1)
    names = (
        list(MARKET_FEATURES)
        + ["expert_probability", "sign"]
        + [f"style_{style}" for style in styles]
        + [f"expert_{expert}" for expert in experts]
        + [f"scenario_{state}" for state in SCENARIO_STATES]
        + [f"regime_{state}" for state in REGIME_STATES]
    )
    if not np.isfinite(features).all():
        raise ValueError("Los candidatos contienen variables no finitas.")
    return features, names


def _style_weights(styles):
    counts = pd.Series(styles).value_counts()
    weights = np.asarray([1.0 / counts[style] for style in styles], dtype=np.float32)
    weights /= weights.mean()
    return weights


def _loss_parts(model, features, wins, returns, weights):
    logits, mean_return, log_variance = model(features)
    classification = nn.functional.binary_cross_entropy_with_logits(
        logits, wins, reduction="none"
    )
    regression = .5 * (
        log_variance + torch.square(returns - mean_return) * torch.exp(-log_variance)
    )
    return classification, regression


def _fingerprint(metadata, arrays):
    digest = hashlib.sha256(json.dumps(
        metadata, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))
    for array in arrays:
        values = np.ascontiguousarray(array)
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _fit_model(
    train_features,
    train_wins,
    train_returns,
    train_styles,
    validation_features,
    validation_wins,
    validation_returns,
    validation_styles,
    input_width,
):
    if len(train_features) < 10 or len(validation_features) < 10:
        raise ValueError("Muestra insuficiente para entrenar/validar el modelo conjunto.")
    return_scale = float(np.std(train_returns))
    if not np.isfinite(return_scale) or return_scale <= 1e-6:
        raise ValueError("La escala de retornos de entrenamiento debe ser positiva.")
    train_targets = np.clip(train_returns / return_scale, -8, 8).astype(np.float32)
    validation_targets = np.clip(
        validation_returns / return_scale, -8, 8
    ).astype(np.float32)
    train_weights = _style_weights(train_styles)
    validation_weights = _style_weights(validation_styles)
    x_train = torch.as_tensor(train_features, dtype=torch.float32)
    win_train = torch.as_tensor(train_wins, dtype=torch.float32)
    return_train = torch.as_tensor(train_targets, dtype=torch.float32)
    weight_train = torch.as_tensor(train_weights, dtype=torch.float32)
    x_validation = torch.as_tensor(validation_features, dtype=torch.float32)
    win_validation = torch.as_tensor(validation_wins, dtype=torch.float32)
    return_validation = torch.as_tensor(validation_targets, dtype=torch.float32)
    weight_validation = torch.as_tensor(validation_weights, dtype=torch.float32)

    torch.manual_seed(42)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(42)
    model = JointStyleTechniqueNetwork(input_width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            classification, regression = _loss_parts(
                model,
                x_train[batch],
                win_train[batch],
                return_train[batch],
                weight_train[batch],
            )
            loss = (
                (classification * weight_train[batch]).mean()
                + (regression * weight_train[batch]).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            classification, regression = _loss_parts(
                model,
                x_validation,
                win_validation,
                return_validation,
                weight_validation,
            )
            validation_loss = float(
                (classification * weight_validation).mean()
                + (regression * weight_validation).mean()
            )
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("El entrenamiento conjunto no produjo un checkpoint válido.")
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "return_scale": return_scale,
        "best_epoch": best_epoch,
        "validation_loss": best_loss,
    }


def fit_or_load_joint_model(
    train_features,
    train_wins,
    train_returns,
    train_styles,
    validation_features,
    validation_wins,
    validation_returns,
    validation_styles,
    calibration_features,
    calibration_wins,
    calibration_returns,
    calibration_styles,
    feature_names,
    styles,
    experts,
    artifact_path=DEFAULT_ARTIFACT_PATH,
):
    if not len(calibration_features):
        raise ValueError("No hay filas para calibrar la incertidumbre del modelo conjunto.")
    artifact_path = Path(artifact_path)
    metadata = {
        "version": ARTIFACT_VERSION,
        "feature_names": list(feature_names),
        "styles": list(styles),
        "experts": list(experts),
        "training_period": "2023 through 2024-06; non-reserved assets",
        "validation_period": "2024-07 through 2024-09; non-reserved assets",
        "calibration_period": "2024-10 through 2024-12; non-reserved assets",
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
    }
    fingerprint = _fingerprint(metadata, [
        train_features, train_wins, train_returns, np.asarray(train_styles, dtype="U"),
        validation_features, validation_wins, validation_returns,
        np.asarray(validation_styles, dtype="U"),
        calibration_features, calibration_wins, calibration_returns,
        np.asarray(calibration_styles, dtype="U"),
    ])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    stale_artifact = artifact_path.is_file()
    if stale_artifact:
        bundle = torch.load(artifact_path, map_location="cpu", weights_only=True)
        if (
            bundle.get("version") == ARTIFACT_VERSION
            and bundle.get("fingerprint") == fingerprint
            and bundle.get("feature_names") == list(feature_names)
            and bundle.get("styles") == list(styles)
            and bundle.get("experts") == list(experts)
        ):
            model = JointStyleTechniqueNetwork(len(feature_names))
            model.load_state_dict(bundle["state_dict"])
            model.eval()
            return model, {
                "status": "reused",
                "fingerprint": fingerprint,
                "artifact_path": str(artifact_path),
                "training_rows": bundle["training_rows"],
                "validation_rows": bundle["validation_rows"],
                "calibration_rows": bundle["calibration_rows"],
                "best_epoch": bundle["best_epoch"],
                "return_scale": bundle["return_scale"],
                "uncertainty_multiplier": bundle["uncertainty_multiplier"],
                "validation_loss": bundle["validation_loss"],
            }

    model, fit_summary = _fit_model(
        train_features,
        train_wins,
        train_returns,
        train_styles,
        validation_features,
        validation_wins,
        validation_returns,
        validation_styles,
        len(feature_names),
    )
    calibration_targets = np.clip(
        calibration_returns / fit_summary["return_scale"], -8, 8
    ).astype(np.float32)
    with torch.no_grad():
        logits, means, log_variances = model(torch.as_tensor(
            calibration_features, dtype=torch.float32
        ))
        standardized_errors = torch.abs(
            torch.as_tensor(calibration_targets) - means
        ) / torch.exp(.5 * log_variances)
    uncertainty_multiplier = float(np.quantile(
        standardized_errors.numpy(), UNCERTAINTY_QUANTILE
    ))
    if not np.isfinite(uncertainty_multiplier) or uncertainty_multiplier <= 0:
        raise ValueError("No se pudo calibrar la incertidumbre con el bloque de calibración.")
    fit_summary["uncertainty_multiplier"] = uncertainty_multiplier

    temporary_path = artifact_path.with_name(
        f"{artifact_path.name}.{os.getpid()}.tmp"
    )
    torch.save({
        **metadata,
        "fingerprint": fingerprint,
        "input_width": len(feature_names),
        "state_dict": {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        },
        "training_rows": int(len(train_features)),
        "validation_rows": int(len(validation_features)),
        "calibration_rows": int(len(calibration_features)),
        **fit_summary,
    }, temporary_path)
    temporary_path.replace(artifact_path)
    return model, {
        "status": "retrained" if stale_artifact else "trained",
        "fingerprint": fingerprint,
        "artifact_path": str(artifact_path),
        "training_rows": int(len(train_features)),
        "validation_rows": int(len(validation_features)),
        "calibration_rows": int(len(calibration_features)),
        **fit_summary,
    }


def predict_joint_model(model, features, return_scale, uncertainty_multiplier):
    model.eval()
    with torch.no_grad():
        logits, means, log_variances = model(torch.as_tensor(
            features, dtype=torch.float32
        ))
        probabilities = torch.sigmoid(logits).numpy()
        expected_returns = means.numpy() * return_scale
        uncertainty = (
            torch.exp(.5 * log_variances).numpy()
            * return_scale
            * uncertainty_multiplier
        )
    return probabilities, expected_returns, uncertainty


def classification_and_return_metrics(frame):
    if frame.empty:
        raise ValueError("No hay predicciones para medir.")
    y = frame.win.to_numpy(dtype=float)
    p = np.clip(frame.p_win.to_numpy(dtype=float), 1e-8, 1 - 1e-8)
    actual = frame.net_R.to_numpy(dtype=float)
    predicted = frame.expected_net_R.to_numpy(dtype=float)
    baseline = frame.baseline_net_R.to_numpy(dtype=float)
    absolute_error = np.abs(actual - predicted).sum()
    baseline_error = np.abs(actual - baseline).sum()
    return {
        "rows": int(len(frame)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        "mae_net_R": float(np.mean(np.abs(actual - predicted))),
        "rae_net_R": (
            float(absolute_error / baseline_error)
            if baseline_error > 0 else None
        ),
        "interval_coverage_80_pct": float(frame.within_interval.mean() * 100),
    }
