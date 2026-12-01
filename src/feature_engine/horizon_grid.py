"""Out-of-sample confirmation analysis for candidate forecast horizons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
)
from sklearn.preprocessing import StandardScaler

from .baseline import KEY_FEATURES
from .labels import HORIZON_GRID, HORIZONS, adaptive_threshold, forward_return_class

CLASS_ORDER = np.array([-1, 0, 1])


def _build_horizon_targets(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    targets = pd.DataFrame(index=frame.index)
    targets["target_end_date"] = frame["date"] + pd.Timedelta(days=horizon)
    targets["forward_return"] = np.nan
    targets["threshold"] = np.nan
    targets["target_class"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")

    for _, group in frame.groupby("symbol", sort=False):
        closes = pd.to_numeric(group["close"], errors="coerce")
        returns = (
            pd.to_numeric(group["log_return"], errors="coerce")
            if "log_return" in group.columns
            else np.log(closes / closes.shift(1))
        )
        future_close = group.set_index("date")["close"]
        end_dates = group["date"] + pd.Timedelta(days=horizon)
        future_values = end_dates.map(future_close)
        forward = np.log(pd.to_numeric(future_values, errors="coerce") / closes)
        threshold = adaptive_threshold(returns, horizon, k=1.0, cost_threshold=0.003)
        classes = forward_return_class(forward, threshold)

        targets.loc[group.index, "forward_return"] = forward.to_numpy()
        targets.loc[group.index, "threshold"] = threshold.to_numpy()
        targets.loc[group.index, "target_class"] = classes.to_numpy()

    return targets


def _split_bounds(
    dates: pd.Series,
    train_fraction: float,
    validation_fraction: float,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    unique_dates = pd.DatetimeIndex(dates.dropna().unique()).sort_values()
    if len(unique_dates) < 10:
        raise ValueError("La rejilla requiere al menos 10 fechas distintas")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Las fracciones de train y validación deben estar entre 0 y 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("La suma de train y validación debe ser menor que 1")

    train_idx = max(1, int(len(unique_dates) * train_fraction)) - 1
    val_idx = max(train_idx + 1, int(len(unique_dates) * (train_fraction + validation_fraction)) - 1)
    if val_idx >= len(unique_dates) - 1:
        raise ValueError("No quedan fechas suficientes para el conjunto de prueba")
    return unique_dates[train_idx], unique_dates[val_idx], unique_dates[-1]


def _aligned_probabilities(
    model: LogisticRegression,
    X: np.ndarray,
) -> np.ndarray:
    model_probabilities = model.predict_proba(X)
    aligned = np.zeros((len(X), len(CLASS_ORDER)), dtype=float)
    for idx, label in enumerate(model.classes_):
        aligned[:, np.where(CLASS_ORDER == label)[0][0]] = model_probabilities[:, idx]
    aligned = np.clip(aligned, 1e-12, 1.0)
    return aligned / aligned.sum(axis=1, keepdims=True)


def _classification_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
) -> dict[str, float]:
    predictions = CLASS_ORDER[probabilities.argmax(axis=1)]
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, probabilities, labels=CLASS_ORDER)),
    }


def evaluate_horizon_grid(
    frame: pd.DataFrame,
    feature_cols: Optional[Sequence[str]] = None,
    horizons: Sequence[int] = HORIZON_GRID,
    duplicate_correlation_threshold: float = 0.95,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> dict[str, Any]:
    """Evaluate direction and absolute-return magnitude over the v2 horizon grid.

    Validation selects horizons and removes highly correlated candidates. The
    final chronological test set is reported only as a last, untouched check.
    Target windows that cross a split boundary are purged.
    """
    required = {"date", "symbol", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas para la rejilla: {sorted(missing)}")
    if not 0 <= duplicate_correlation_threshold < 1:
        raise ValueError("duplicate_correlation_threshold debe estar en [0, 1)")
    horizon_values = tuple(int(h) for h in horizons)
    if not horizon_values or len(set(horizon_values)) != len(horizon_values) or any(h < 1 for h in horizon_values):
        raise ValueError("La rejilla debe contener horizontes positivos y únicos")

    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="raise")
    if data.duplicated(["symbol", "date"]).any():
        raise ValueError("La rejilla requiere una fila única por símbolo y fecha")

    requested_features = list(feature_cols or KEY_FEATURES)
    available_features = [name for name in requested_features if name in data.columns]
    if not available_features:
        raise ValueError("No hay features disponibles para evaluar la rejilla")
    if any(name.startswith(("fwd_", "target_")) for name in available_features):
        raise ValueError("Las columnas objetivo no pueden ser features de entrada")

    train_end, validation_end, dataset_end = _split_bounds(
        data["date"], train_fraction, validation_fraction
    )
    metric_rows = []
    validation_returns = {}

    for horizon in horizon_values:
        targets = _build_horizon_targets(data, horizon)
        valid_target = (
            targets["forward_return"].notna()
            & targets["threshold"].notna()
            & targets["target_class"].notna()
        )
        split_masks = {
            "train": (
                (data["date"] <= train_end)
                & (targets["target_end_date"] <= train_end)
            ),
            "validation": (
                (data["date"] > train_end)
                & (data["date"] <= validation_end)
                & (targets["target_end_date"] <= validation_end)
            ),
            "test": (
                (data["date"] > validation_end)
                & (targets["target_end_date"] <= dataset_end)
            ),
        }

        split_data = {}
        for split_name, split_mask in split_masks.items():
            idx = data.index[split_mask & valid_target]
            X = data.loc[idx, available_features].apply(pd.to_numeric, errors="coerce")
            finite = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
            idx = idx[finite]
            split_data[split_name] = {
                "X": data.loc[idx, available_features].astype(float),
                "class": targets.loc[idx, "target_class"].astype(int),
                "return": targets.loc[idx, "forward_return"].astype(float),
            }

        train = split_data["train"]
        validation = split_data["validation"]
        test = split_data["test"]
        if len(train["X"]) < 20 or len(validation["X"]) < 5 or len(test["X"]) < 5:
            raise ValueError(
                f"Muestra insuficiente para {h}d tras purga: "
                f"train={len(train['X'])}, validation={len(validation['X'])}, test={len(test['X'])}"
            )
        if train["class"].nunique() < 2:
            raise ValueError(f"El horizonte {h}d solo tiene una clase en train")

        scaler = StandardScaler().fit(train["X"])
        X_train = scaler.transform(train["X"])
        X_validation = scaler.transform(validation["X"])
        X_test = scaler.transform(test["X"])

        classifier = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
        classifier.fit(X_train, train["class"])
        train_class_probs = (
            train["class"].value_counts(normalize=True).reindex(CLASS_ORDER, fill_value=0.0).to_numpy()
        )
        baseline_probabilities = np.tile(train_class_probs, (len(validation["X"]), 1))
        baseline_test_probabilities = np.tile(train_class_probs, (len(test["X"]), 1))
        validation_probabilities = _aligned_probabilities(classifier, X_validation)
        test_probabilities = _aligned_probabilities(classifier, X_test)
        direction_val = _classification_metrics(validation["class"], validation_probabilities)
        direction_val_baseline = _classification_metrics(validation["class"], baseline_probabilities)
        direction_test = _classification_metrics(test["class"], test_probabilities)
        direction_test_baseline = _classification_metrics(test["class"], baseline_test_probabilities)

        train_magnitude = train["return"].abs()
        validation_magnitude = validation["return"].abs()
        test_magnitude = test["return"].abs()
        regressor = Ridge(alpha=1.0)
        regressor.fit(X_train, train_magnitude)
        validation_magnitude_prediction = np.maximum(regressor.predict(X_validation), 0.0)
        test_magnitude_prediction = np.maximum(regressor.predict(X_test), 0.0)
        naive_magnitude = float(train_magnitude.median())
        val_magnitude_mae = mean_absolute_error(validation_magnitude, validation_magnitude_prediction)
        val_magnitude_baseline_mae = mean_absolute_error(
            validation_magnitude, np.full(len(validation_magnitude), naive_magnitude)
        )
        test_magnitude_mae = mean_absolute_error(test_magnitude, test_magnitude_prediction)
        test_magnitude_baseline_mae = mean_absolute_error(
            test_magnitude, np.full(len(test_magnitude), naive_magnitude)
        )
        val_magnitude_skill = (
            1.0 - val_magnitude_mae / val_magnitude_baseline_mae
            if val_magnitude_baseline_mae > 0 else float("nan")
        )
        test_magnitude_skill = (
            1.0 - test_magnitude_mae / test_magnitude_baseline_mae
            if test_magnitude_baseline_mae > 0 else float("nan")
        )

        direction_advantage = (
            direction_val["balanced_accuracy"] > direction_val_baseline["balanced_accuracy"]
            and direction_val["log_loss"] < direction_val_baseline["log_loss"]
        )
        magnitude_advantage = val_magnitude_mae < val_magnitude_baseline_mae
        metric_rows.append({
            "horizon_days": horizon,
            "current_horizon": horizon in HORIZONS,
            "n_train": len(train["X"]),
            "n_validation": len(validation["X"]),
            "n_test": len(test["X"]),
            "train_down_share": float((train["class"] == -1).mean()),
            "train_lateral_share": float((train["class"] == 0).mean()),
            "train_up_share": float((train["class"] == 1).mean()),
            "validation_balanced_accuracy": direction_val["balanced_accuracy"],
            "validation_baseline_balanced_accuracy": direction_val_baseline["balanced_accuracy"],
            "validation_macro_f1": direction_val["macro_f1"],
            "validation_log_loss": direction_val["log_loss"],
            "validation_baseline_log_loss": direction_val_baseline["log_loss"],
            "test_balanced_accuracy": direction_test["balanced_accuracy"],
            "test_baseline_balanced_accuracy": direction_test_baseline["balanced_accuracy"],
            "test_macro_f1": direction_test["macro_f1"],
            "test_log_loss": direction_test["log_loss"],
            "test_baseline_log_loss": direction_test_baseline["log_loss"],
            "validation_abs_return_mae": float(val_magnitude_mae),
            "validation_magnitude_baseline_mae": float(val_magnitude_baseline_mae),
            "validation_magnitude_skill": float(val_magnitude_skill),
            "test_abs_return_mae": float(test_magnitude_mae),
            "test_magnitude_baseline_mae": float(test_magnitude_baseline_mae),
            "test_magnitude_skill": float(test_magnitude_skill),
            "validation_direction_advantage": bool(direction_advantage),
            "validation_magnitude_advantage": bool(magnitude_advantage),
            "validation_advantage": bool(direction_advantage or magnitude_advantage),
            "kept_by_grid": False,
            "near_duplicate_of": "",
        })

        validation_idx = data.index[split_masks["validation"] & valid_target]
        returns = targets.loc[validation_idx, "forward_return"].copy()
        keys = pd.MultiIndex.from_frame(data.loc[validation_idx, ["symbol", "date"]])
        returns.index = keys
        validation_returns[horizon] = returns

    metrics = pd.DataFrame(metric_rows)
    return_correlations = pd.concat(validation_returns, axis=1).corr(method="pearson")
    eligible = metrics[metrics["validation_advantage"]].copy()
    eligible["selection_score"] = np.maximum(
        eligible["validation_balanced_accuracy"] - eligible["validation_baseline_balanced_accuracy"],
        eligible["validation_magnitude_skill"].fillna(-np.inf),
    )
    eligible = eligible.sort_values(
        ["selection_score", "horizon_days"], ascending=[False, True]
    )

    selected = []
    rejected_as_duplicate = {}
    for row in eligible.itertuples():
        duplicate_of = next(
            (
                selected_horizon
                for selected_horizon in selected
                if abs(return_correlations.loc[row.horizon_days, selected_horizon])
                >= duplicate_correlation_threshold
            ),
            None,
        )
        if duplicate_of is None:
            selected.append(row.horizon_days)
        else:
            rejected_as_duplicate[row.horizon_days] = duplicate_of

    metrics.loc[metrics["horizon_days"].isin(selected), "kept_by_grid"] = True
    for horizon, duplicate_of in rejected_as_duplicate.items():
        metrics.loc[metrics["horizon_days"] == horizon, "near_duplicate_of"] = str(duplicate_of)

    return {
        "metrics": metrics.sort_values("horizon_days").reset_index(drop=True),
        "validation_return_correlations": return_correlations,
        "selected_horizons": sorted(selected),
        "confirmed_current_horizons": sorted(set(selected).intersection(HORIZONS)),
        "train_end": train_end,
        "validation_end": validation_end,
        "test_end": dataset_end,
        "features_used": available_features,
        "duplicate_correlation_threshold": duplicate_correlation_threshold,
    }


def write_horizon_grid_report(
    result: dict[str, Any],
    csv_path: Union[str, Path],
    report_path: Union[str, Path],
) -> Path:
    """Persist the grid metrics and a methodology/results report."""
    csv_file = Path(csv_path)
    markdown_file = Path(report_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    result["metrics"].to_csv(csv_file, index=False)
    correlation_file = csv_file.with_name(
        f"{csv_file.stem}_validation_return_correlations.csv"
    )
    result["validation_return_correlations"].to_csv(correlation_file)

    selected = result["selected_horizons"]
    selected_text = ", ".join(f"{h}d" for h in selected) if selected else "ninguno"
    confirmed = result["confirmed_current_horizons"]
    confirmed_text = ", ".join(f"{h}d" for h in confirmed) if confirmed else "ninguno"
    rows = [
        "# Evaluación de rejilla de horizontes (3–90 días)",
        "",
        "Se evaluó la rejilla v2 con una regresión logística para dirección y Ridge para magnitud absoluta del retorno. El conjunto de prueba se reporta como comprobación final; la selección y eliminación de horizontes redundantes usan solo validación.",
        "",
        f"- Train termina: {result['train_end'].date()} (ventanas que cruzan el corte se purgan).",
        f"- Validación termina: {result['validation_end'].date()} (ventanas que cruzan el corte se purgan).",
        f"- Test termina: {result['test_end'].date()}; sin ajuste ni selección con sus resultados.",
        f"- Features (escalador ajustado solo en train): {', '.join(result['features_used'])}.",
        "- Dirección: balanced accuracy y log loss comparados con baseline incondicional de frecuencia de clases de train.",
        "- Magnitud: MAE del valor absoluto del retorno logarítmico comparado con la mediana de magnitud de train.",
        f"- Umbral operativo de redundancia: |correlación de retornos en validación| ≥ {result['duplicate_correlation_threshold']:.2f}. Es una regla de trabajo, no un umbral calibrado.",
        "",
        "## Resultado de la rejilla",
        "",
        "| Horizonte | N train/val/test | BA val (base) | LogLoss val (base) | Skill magnitud val | BA test (base) | LogLoss test (base) | Skill magnitud test | Ventaja val | Conservado | Redundante con |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|",
    ]
    for row in result["metrics"].itertuples():
        rows.append(
            f"| {row.horizon_days}d | {row.n_train:,}/{row.n_validation:,}/{row.n_test:,} "
            f"| {row.validation_balanced_accuracy:.3f} ({row.validation_baseline_balanced_accuracy:.3f}) "
            f"| {row.validation_log_loss:.3f} ({row.validation_baseline_log_loss:.3f}) "
            f"| {row.validation_magnitude_skill:+.3f} "
            f"| {row.test_balanced_accuracy:.3f} ({row.test_baseline_balanced_accuracy:.3f}) "
            f"| {row.test_log_loss:.3f} ({row.test_baseline_log_loss:.3f}) "
            f"| {row.test_magnitude_skill:+.3f} "
            f"| {'sí' if row.validation_advantage else 'no'} "
            f"| {'sí' if row.kept_by_grid else 'no'} "
            f"| {row.near_duplicate_of or '—'} |"
        )
    rows.extend([
        "",
        "## Correlación entre retornos de validación",
        "",
        "| Horizonte | " + " | ".join(f"{h}d" for h in result["validation_return_correlations"].columns) + " |",
        "|---|" + ":---:|" * len(result["validation_return_correlations"].columns),
    ])
    for horizon, correlation_row in result["validation_return_correlations"].iterrows():
        rows.append(
            f"| {horizon}d | "
            + " | ".join(f"{value:.3f}" if pd.notna(value) else "N/A" for value in correlation_row)
            + " |"
        )
    rows.extend([
        "",
        f"- Horizontes conservados según validación: **{selected_text}**.",
        f"- De los horizontes actuales 7/14/30/90, conservados: **{confirmed_text}**.",
        "",
        "La rejilla no cambia automáticamente la configuración de targets del proyecto. Si no conserva un horizonte actual, debe tratarse como no confirmado y revisarse antes de congelar el diseño. Las métricas son exploratorias, no evidencia de rentabilidad ni un backtest con costos.",
        "",
        f"Métricas guardadas en `{csv_file.name}`; correlaciones en `{correlation_file.name}`.",
    ])
    markdown_file.write_text("\n".join(rows), encoding="utf-8")
    return markdown_file


def run_horizon_grid(
    features_path: Union[str, Path],
    csv_path: Union[str, Path] = "reports/baseline/horizon_grid_3_90.csv",
    report_path: Union[str, Path] = "reports/baseline/horizon_grid_3_90_report.md",
    feature_cols: Optional[Sequence[str]] = None,
    horizons: Sequence[int] = HORIZON_GRID,
    duplicate_correlation_threshold: float = 0.95,
) -> dict[str, Any]:
    """Load consolidated features, evaluate the v2 grid, and save its artifacts."""
    frame = pd.read_csv(features_path, parse_dates=["date"], low_memory=False)
    result = evaluate_horizon_grid(
        frame,
        feature_cols=feature_cols,
        horizons=horizons,
        duplicate_correlation_threshold=duplicate_correlation_threshold,
    )
    result["report_path"] = str(
        write_horizon_grid_report(result, csv_path=csv_path, report_path=report_path)
    )
    result["csv_path"] = str(csv_path)
    result["correlation_csv_path"] = str(
        Path(csv_path).with_name(
            f"{Path(csv_path).stem}_validation_return_correlations.csv"
        )
    )
    return result
