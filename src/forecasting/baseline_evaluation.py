"""Exploratory walk-forward evaluation for the V2 forecast baseline provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.feature_engine.baseline import KEY_FEATURES
from src.data_engine.reserved_assets import load_reserved_assets
from src.forecasting.baseline_provider import (
    ForecastBaselineProvider,
    build_forecast_target_frame,
)
from src.forecasting.forecast_engine import CLASS_KEYS, FINAL_TEST_YEAR, QUANTILE_KEYS
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS, WalkForwardFold


_QUANTILE_LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
_CLASS_LABELS = (1, -1, 0)
_TARGET_RETURN = "target_log_return"
_TARGET_CLASS = "target_class"
_TARGET_END = "target_end_date"


def _pinball_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    quantile: float,
) -> float:
    errors = actual - predicted
    return float(np.mean(np.maximum(quantile * errors, (quantile - 1.0) * errors)))


def _aligned_baseline_probabilities(
    classes: pd.Series,
    count: int,
) -> np.ndarray:
    frequencies = classes.value_counts(normalize=True)
    probabilities = np.array(
        [frequencies.get(label, 0.0) for label in _CLASS_LABELS],
        dtype=float,
    )
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    probabilities /= probabilities.sum()
    return np.tile(probabilities, (count, 1))


def _usable_training_rows(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    data = frame.copy()
    features = data.loc[:, feature_cols].apply(pd.to_numeric, errors="coerce")
    returns = pd.to_numeric(data[_TARGET_RETURN], errors="coerce")
    classes = pd.to_numeric(data[_TARGET_CLASS], errors="coerce")
    valid = (
        np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
        & np.isfinite(returns.to_numpy(dtype=float))
        & classes.isin(_CLASS_LABELS).to_numpy()
    )
    return data.loc[valid].copy()


def _brier_score(actual: np.ndarray, probabilities: np.ndarray) -> float:
    actual_indexes = np.array(
        [_CLASS_LABELS.index(int(label)) for label in actual],
        dtype=int,
    )
    observed = np.eye(len(_CLASS_LABELS), dtype=float)[actual_indexes]
    return float(np.mean(np.sum((probabilities - observed) ** 2, axis=1)))


def _probability_calibration_error(
    actual: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    errors = []
    for class_index, label in enumerate(_CLASS_LABELS):
        observed = (actual == label).astype(float)
        class_probabilities = probabilities[:, class_index]
        weighted_error = 0.0
        for index in range(bins):
            in_bin = (class_probabilities >= edges[index]) & (
                class_probabilities
                <= edges[index + 1]
                if index == bins - 1
                else class_probabilities < edges[index + 1]
            )
            if in_bin.any():
                weighted_error += (
                    float(in_bin.mean())
                    * abs(
                        float(class_probabilities[in_bin].mean())
                        - float(observed[in_bin].mean())
                    )
                )
        errors.append(weighted_error)
    return float(np.mean(errors))


def _evaluate_predictions(
    actual_returns: np.ndarray,
    actual_classes: np.ndarray,
    predictions: pd.DataFrame,
    baseline_quantiles: np.ndarray,
    baseline_probabilities: np.ndarray,
) -> dict[str, float]:
    model_quantiles = np.log1p(
        predictions.loc[:, QUANTILE_KEYS].to_numpy(dtype=float)
    )
    model_probabilities = predictions.loc[:, CLASS_KEYS].to_numpy(dtype=float)
    actual_indexes = np.array(
        [_CLASS_LABELS.index(int(label)) for label in actual_classes],
        dtype=int,
    )
    rows: dict[str, float] = {}
    coverage_errors = []
    for index, (key, level) in enumerate(zip(QUANTILE_KEYS, _QUANTILE_LEVELS)):
        model_coverage = float(
            np.mean(actual_returns <= model_quantiles[:, index])
        )
        baseline_coverage = float(
            np.mean(actual_returns <= baseline_quantiles[index])
        )
        rows[f"coverage_{key}"] = model_coverage
        rows[f"baseline_coverage_{key}"] = baseline_coverage
        rows[f"pinball_{key}"] = _pinball_loss(
            actual_returns,
            model_quantiles[:, index],
            level,
        )
        rows[f"baseline_pinball_{key}"] = _pinball_loss(
            actual_returns,
            np.full(len(actual_returns), baseline_quantiles[index]),
            level,
        )
        coverage_errors.append(abs(model_coverage - level))
    rows["mean_quantile_coverage_error"] = float(np.mean(coverage_errors))

    model_probabilities = np.clip(model_probabilities, 1e-12, 1.0)
    model_probabilities /= model_probabilities.sum(axis=1, keepdims=True)
    rows["brier_score"] = _brier_score(actual_classes, model_probabilities)
    rows["baseline_brier_score"] = _brier_score(
        actual_classes,
        baseline_probabilities,
    )
    rows["log_loss"] = float(
        log_loss(
            actual_indexes,
            model_probabilities,
            labels=np.arange(len(_CLASS_LABELS)),
        )
    )
    rows["baseline_log_loss"] = float(
        log_loss(
            actual_indexes,
            baseline_probabilities,
            labels=np.arange(len(_CLASS_LABELS)),
        )
    )
    rows["class_calibration_error"] = _probability_calibration_error(
        actual_classes,
        model_probabilities,
    )
    rows["baseline_class_calibration_error"] = _probability_calibration_error(
        actual_classes,
        baseline_probabilities,
    )
    return rows


def evaluate_forecast_provider(
    frame: pd.DataFrame,
    *,
    horizons: Sequence[int] = (7, 14),
    folds: Sequence[WalkForwardFold] = DEFAULT_WALK_FORWARD_FOLDS,
    feature_cols: Optional[Sequence[str]] = None,
    calibration_days: int = 365,
    reserved_assets: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Evaluate only chronological validation windows; the reserved 2025 test is rejected."""
    if calibration_days < 180:
        raise ValueError("calibration_days debe permitir al menos 6 bloques de 30 días")
    data = frame.copy()
    missing = {"date", "symbol", "close"}.difference(data.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="raise")
    if (data["date"].dt.year >= FINAL_TEST_YEAR).any():
        raise ValueError("La evaluación no admite datos de 2025 o posteriores")

    requested_features = list(feature_cols or KEY_FEATURES)
    available_features = [name for name in requested_features if name in data.columns]
    if not available_features:
        raise ValueError("No hay features disponibles para evaluar")
    reserved = set(
        load_reserved_assets() if reserved_assets is None else reserved_assets
    )
    if not reserved:
        raise ValueError("Se requiere una lista de activos reservados")
    present_reserved = reserved.intersection(set(data["symbol"].astype(str)))
    if not present_reserved:
        raise ValueError("Ningún activo reservado aparece en los datos")

    rows = []
    for horizon in horizons:
        labeled = build_forecast_target_frame(
            data,
            int(horizon),
            feature_cols=available_features,
        )
        for fold in folds:
            train_end = pd.Timestamp(fold.train_end, tz="UTC")
            calibration_start = train_end - pd.Timedelta(
                days=calibration_days - 1
            )
            validation_start = pd.Timestamp(fold.validation_start, tz="UTC")
            validation_end = (
                pd.Timestamp(fold.validation_end, tz="UTC")
                + pd.Timedelta(days=1)
                - pd.Timedelta(nanoseconds=1)
            )

            eligible_assets = ~labeled["symbol"].astype(str).isin(reserved)
            training = labeled.loc[
                eligible_assets
                & (labeled["date"] < calibration_start)
                & (labeled[_TARGET_END] < calibration_start)
            ].copy()
            calibration = labeled.loc[
                eligible_assets
                & (labeled["date"] >= calibration_start)
                & (labeled["date"] <= train_end)
                & (labeled[_TARGET_END] <= train_end)
            ].copy()
            validation_window = labeled.loc[
                (labeled["date"] >= validation_start)
                & (labeled["date"] <= validation_end)
                & (labeled[_TARGET_END] <= validation_end)
                & labeled[_TARGET_RETURN].notna()
                & labeled[_TARGET_CLASS].notna()
            ].copy()
            if training.empty or calibration.empty or validation_window.empty:
                raise ValueError(
                    f"Muestra insuficiente en {fold.fold_id}/{horizon}d: "
                    f"train={len(training)}, calibration={len(calibration)}, "
                    f"validation={len(validation_window)}"
                )

            training_usable = _usable_training_rows(training, available_features)
            provider = ForecastBaselineProvider(
                horizon_days=int(horizon),
                feature_cols=available_features,
            ).fit(training, calibration)
            baseline_quantiles = np.quantile(
                training_usable[_TARGET_RETURN].to_numpy(dtype=float),
                _QUANTILE_LEVELS,
            )
            validation_partitions = (
                ("validation", ~validation_window["symbol"].astype(str).isin(reserved)),
                ("reserved_validation", validation_window["symbol"].astype(str).isin(reserved)),
            )
            for partition_name, partition_mask in validation_partitions:
                validation = validation_window.loc[partition_mask].copy()
                if validation.empty:
                    continue
                predictions = provider.predict_batch(
                    validation.loc[:, available_features]
                )
                actual_returns = validation[_TARGET_RETURN].to_numpy(dtype=float)
                actual_classes = validation[_TARGET_CLASS].to_numpy(dtype=int)
                baseline_probabilities = _aligned_baseline_probabilities(
                    training_usable[_TARGET_CLASS].astype(int),
                    len(validation),
                )
                metrics = _evaluate_predictions(
                    actual_returns,
                    actual_classes,
                    predictions,
                    baseline_quantiles,
                    baseline_probabilities,
                )
                rows.append({
                    "fold": fold.fold_id,
                    "partition": partition_name,
                    "horizon_days": int(horizon),
                    "n_train": int(len(training_usable)),
                    "n_calibration": provider.calibration_observations_,
                    "n_calibration_blocks": provider.calibration_date_blocks_,
                    "n_validation": int(len(validation)),
                    "validation_start": validation["date"].min().date().isoformat(),
                    "validation_end": validation["date"].max().date().isoformat(),
                    "training_data_end": provider.training_data_end_.date().isoformat(),
                    "calibration_data_end": provider.calibration_data_end_.date().isoformat(),
                    "quantiles_calibrated": provider.quantiles_calibrated_,
                    "probabilities_calibrated": provider.probabilities_calibrated_,
                    **metrics,
                })

    metrics_frame = pd.DataFrame(rows)
    if metrics_frame.empty:
        raise ValueError("Ninguna fila de validación fue evaluable")
    return {
        "metrics": metrics_frame,
        "features_used": available_features,
        "horizons": [int(horizon) for horizon in horizons],
        "folds": [fold.fold_id for fold in folds],
        "calibration_days": int(calibration_days),
        "reserved_assets": sorted(present_reserved),
    }


def write_forecast_evaluation(
    result: dict[str, Any],
    csv_path: str | Path,
    report_path: str | Path,
) -> str:
    """Write fold-level metrics and an explicit exploratory-status report."""
    csv_file = Path(csv_path)
    report_file = Path(report_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    result["metrics"].to_csv(csv_file, index=False)

    metrics = result["metrics"]
    lines = [
        "# Evaluación exploratoria del proveedor probabilístico V2",
        "",
        "Se evaluó un proveedor pooled de regresión cuantílica (P10–P90) y clasificación logística multiclase. Los cuantiles se ajustan mediante residuos de un bloque cronológico de calibración; las probabilidades se calibran con temperature scaling. El baseline es la distribución incondicional del bloque de entrenamiento. Los activos reservados se excluyen de train/calibración y se reportan aparte.",
        "",
        "**No es una evaluación confirmatoria ni evidencia de rentabilidad.** Los folds F1–F4 ya fueron consultados anteriormente. El test final 2025 no se incluyó: los datos se filtran antes de construir targets y la evaluación rechaza filas de 2025 o posteriores.",
        "",
        f"- Horizontes: {', '.join(f'{h}d' for h in result['horizons'])}.",
        f"- Folds: {', '.join(result['folds'])}.",
        f"- Calibración: últimos {result['calibration_days']} días de train, con purga por fin del target.",
        f"- Activos reservados para evaluación: {', '.join(result['reserved_assets'])}.",
        f"- Features: {', '.join(result['features_used'])}.",
        "- Métricas: cobertura y pinball por cuantil; error medio de cobertura; Brier, log loss y error de calibración multiclase.",
        "",
        "## Resumen comparativo",
        "",
    ]
    for partition, group in metrics.groupby("partition", sort=True):
        count = len(group)
        p50_wins = int(
            (group["pinball_p50"] < group["baseline_pinball_p50"]).sum()
        )
        brier_wins = int(
            (group["brier_score"] < group["baseline_brier_score"]).sum()
        )
        log_loss_wins = int(
            (group["log_loss"] < group["baseline_log_loss"]).sum()
        )
        calibration_wins = int(
            (
                group["class_calibration_error"]
                < group["baseline_class_calibration_error"]
            ).sum()
        )
        lines.append(
            f"- **{partition}:** pinball P50 mejor en {p50_wins}/{count}; "
            f"Brier en {brier_wins}/{count}; log loss en {log_loss_wins}/{count}; "
            f"error de calibración de clases en {calibration_wins}/{count}."
        )
    lines.extend([
        "",
        "No se observa una mejora consistente frente al baseline incondicional. No se deben ajustar hiperparámetros contra estos folds ya consultados ni conectar este proveedor al flujo operativo.",
        "",
        "## Resultados por fold y horizonte",
        "",
        "| Fold | Partición | H | N train/cal/val | Bloques cal. | Cobertura P10/P50/P90 | Pinball P50 (base) | Brier (base) | Log loss (base) | Error cal. clases (base) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in metrics.itertuples():
        lines.append(
            f"| {row.fold} | {row.partition} | {row.horizon_days}d "
            f"| {row.n_train:,}/{row.n_calibration:,}/{row.n_validation:,} "
            f"| {row.n_calibration_blocks} "
            f"| {row.coverage_p10:.3f}/{row.coverage_p50:.3f}/{row.coverage_p90:.3f} "
            f"| {row.pinball_p50:.4f} ({row.baseline_pinball_p50:.4f}) "
            f"| {row.brier_score:.4f} ({row.baseline_brier_score:.4f}) "
            f"| {row.log_loss:.4f} ({row.baseline_log_loss:.4f}) "
            f"| {row.class_calibration_error:.4f} "
            f"({row.baseline_class_calibration_error:.4f}) |"
        )
    lines.extend([
        "",
        "Las métricas de calibración se calculan en los bloques de validación posteriores a la calibración; no son las métricas de ajuste del bloque usado para calibrar. Las observaciones de distintos activos comparten fechas y no son independientes; los resultados se interpretan como exploratorios.",
        "",
        f"Las métricas completas por cuantil están en `{csv_file.name}`.",
    ])
    report_file.write_text("\n".join(lines), encoding="utf-8")
    return str(report_file)


def run_forecast_baseline_evaluation(
    features_path: str | Path,
    csv_path: str | Path = "reports/evaluation/v2_forecast_baseline.csv",
    report_path: str | Path = "reports/evaluation/v2_forecast_baseline.md",
    horizons: Sequence[int] = (7, 14),
    folds: Sequence[WalkForwardFold] = DEFAULT_WALK_FORWARD_FOLDS,
) -> dict[str, Any]:
    """Load causal features, exclude the reserved test year, and persist OOF metrics."""
    header = pd.read_csv(features_path, nrows=0).columns
    requested = ["date", "symbol", "close", "log_return", *KEY_FEATURES]
    if "is_imputed_gap" in header:
        requested.append("is_imputed_gap")
    usecols = [name for name in dict.fromkeys(requested) if name in header]
    frame = pd.read_csv(
        features_path,
        usecols=usecols,
        parse_dates=["date"],
        low_memory=False,
    )
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="raise")
    frame = frame.loc[frame["date"].dt.year < FINAL_TEST_YEAR].copy()
    if frame.empty:
        raise ValueError("No hay datos previos al test final para evaluar")

    result = evaluate_forecast_provider(
        frame,
        horizons=horizons,
        folds=folds,
    )
    result["csv_path"] = str(csv_path)
    result["report_path"] = write_forecast_evaluation(
        result,
        csv_path=csv_path,
        report_path=report_path,
    )
    return result
