"""Exploratory pooled baseline provider for calibrated V2 return forecasts."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.feature_engine.baseline import KEY_FEATURES
from src.feature_engine.labels import adaptive_threshold, forward_return_class
from src.forecasting.forecast_engine import (
    CLASS_KEYS,
    FINAL_TEST_YEAR,
    MIN_CALIBRATION_DATE_BLOCKS,
    MIN_CALIBRATION_OBSERVATIONS,
    QUANTILE_KEYS,
    ForecastEstimate,
)


_QUANTILE_LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
_CLASS_LABELS = (1, -1, 0)
_TARGET_RETURN = "target_log_return"
_TARGET_CLASS = "target_class"
_TARGET_END = "target_end_date"
_DATE_BLOCK_DAYS = 30


def _utc_dates(values: pd.Series, column: str) -> pd.Series:
    try:
        return pd.to_datetime(values, utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} debe contener fechas válidas") from exc


def _imputed_mask(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(values.dtype):
        return values.fillna(0).ne(0)
    normalized = values.fillna("").astype(str).str.strip().str.lower()
    parsed = normalized.map({
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "": False,
    })
    if parsed.isna().any():
        raise ValueError("is_imputed_gap debe contener valores booleanos")
    return parsed.astype(bool)


def build_forecast_target_frame(
    frame: pd.DataFrame,
    horizon_days: int,
    feature_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Create point-in-time targets using only source rows before the reserved test."""
    if horizon_days not in (7, 14, 30, 90):
        raise ValueError("horizon_days debe ser 7, 14, 30 o 90")
    required = {"date", "symbol", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")

    requested_features = list(feature_cols or KEY_FEATURES)
    available_features = [name for name in requested_features if name in frame.columns]
    if not available_features:
        raise ValueError("No hay features disponibles para el proveedor baseline")
    if any(name.startswith(("fwd_", "target_")) for name in available_features):
        raise ValueError("Las columnas objetivo no pueden ser features de entrada")

    data = frame.copy()
    data["date"] = _utc_dates(data["date"], "date")
    if (data["date"].dt.year >= FINAL_TEST_YEAR).any():
        raise ValueError("No se admiten datos de 2025 o posteriores en el proveedor")
    if data.duplicated(["symbol", "date"]).any():
        raise ValueError("Se requiere una fila única por símbolo y fecha")
    data = data.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    if "log_return" in data.columns:
        data["log_return"] = pd.to_numeric(data["log_return"], errors="coerce")
    else:
        data["log_return"] = np.nan

    base_columns = list(
        dict.fromkeys(["date", "symbol", "close", "log_return", *available_features])
    )
    result = data[base_columns].copy()
    for name in available_features:
        result[name] = pd.to_numeric(result[name], errors="coerce")
    feature_finite = pd.Series(
        np.isfinite(result.loc[:, available_features].to_numpy(dtype=float)).all(axis=1),
        index=result.index,
    )
    if "is_imputed_gap" in data.columns:
        result["is_imputed_gap"] = _imputed_mask(data["is_imputed_gap"])
    else:
        result["is_imputed_gap"] = False
    result[_TARGET_END] = result["date"] + pd.Timedelta(days=horizon_days)
    result[_TARGET_RETURN] = np.nan
    result[_TARGET_CLASS] = pd.Series(pd.NA, index=result.index, dtype="Int64")

    for _, group in result.groupby("symbol", sort=False):
        indexes = group.index
        closes = pd.to_numeric(group["close"], errors="coerce")
        returns = group["log_return"].copy()
        if returns.isna().all():
            returns = np.log(closes / closes.shift(1))
        else:
            returns = returns.fillna(np.log(closes / closes.shift(1)))
        prices_by_date = pd.Series(closes.to_numpy(), index=group["date"])
        target_dates = group["date"] + pd.Timedelta(days=horizon_days)
        future_close = target_dates.map(prices_by_date).to_numpy(dtype=float)
        forward = pd.Series(
            np.log(future_close / closes.to_numpy(dtype=float)),
            index=indexes,
            dtype=float,
        )
        thresholds = adaptive_threshold(
            returns.reset_index(drop=True),
            horizon_days,
            k=1.0,
            cost_threshold=0.003,
        )
        thresholds.index = indexes
        classes = forward_return_class(forward, thresholds)

        future_is_imputed = target_dates.map(
            pd.Series(group["is_imputed_gap"].to_numpy(), index=group["date"])
        ).fillna(True)
        usable = (
            forward.notna()
            & thresholds.notna()
            & ~group["is_imputed_gap"]
            & ~future_is_imputed.to_numpy(dtype=bool)
            & feature_finite.loc[indexes].to_numpy(dtype=bool)
        )
        result.loc[indexes[usable.to_numpy()], _TARGET_RETURN] = forward.loc[usable]
        result.loc[indexes[usable.to_numpy()], _TARGET_CLASS] = classes.loc[usable]

    result["symbol"] = result["symbol"].astype(str)
    return result


class ForecastBaselineProvider:
    """Quantile regressors plus temperature-scaled logistic class probabilities."""

    def __init__(
        self,
        horizon_days: int,
        feature_cols: Optional[Sequence[str]] = None,
        random_state: int = 42,
    ) -> None:
        if horizon_days not in (7, 14, 30, 90):
            raise ValueError("horizon_days debe ser 7, 14, 30 o 90")
        self.horizon_days = int(horizon_days)
        self.feature_cols = tuple(feature_cols or KEY_FEATURES)
        self.random_state = int(random_state)
        if not self.feature_cols or any(
            name.startswith(("fwd_", "target_")) for name in self.feature_cols
        ):
            raise ValueError("feature_cols debe contener solo features causales")
        self._fitted = False

    def fit(
        self,
        training: pd.DataFrame,
        calibration: pd.DataFrame,
    ) -> "ForecastBaselineProvider":
        train = self._prepare_labeled_frame(training, "training")
        calibrate = self._prepare_labeled_frame(calibration, "calibration")
        if train.empty or calibrate.empty:
            raise ValueError("Train y calibración deben contener muestras utilizables")
        if train[_TARGET_END].max() >= calibrate["date"].min():
            raise ValueError("Los outcomes de train deben terminar antes de calibración")
        if calibrate["date"].min() <= train["date"].max():
            raise ValueError("El bloque de calibración debe ser posterior a train")
        if train[_TARGET_CLASS].nunique() < 2:
            raise ValueError("Train requiere al menos dos clases para el clasificador")

        X_train = train.loc[:, self.feature_cols].to_numpy(dtype=float)
        y_train = train[_TARGET_RETURN].to_numpy(dtype=float)
        X_calibration = calibrate.loc[:, self.feature_cols].to_numpy(dtype=float)
        y_calibration = calibrate[_TARGET_RETURN].to_numpy(dtype=float)
        self.scaler_ = StandardScaler().fit(X_train)
        scaled_train = self.scaler_.transform(X_train)
        scaled_calibration = self.scaler_.transform(X_calibration)

        self.quantile_models_ = {}
        self.quantile_offsets_ = {}
        min_leaf = min(40, max(5, len(train) // 100))
        for key, level in zip(QUANTILE_KEYS, _QUANTILE_LEVELS):
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=level,
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=min_leaf,
                l2_regularization=1.0,
                random_state=self.random_state,
            )
            model.fit(X_train, y_train)
            calibration_residual = (
                y_calibration - model.predict(X_calibration)
            )
            self.quantile_models_[key] = model
            self.quantile_offsets_[key] = float(
                np.quantile(calibration_residual, level)
            )

        self.classifier_ = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=self.random_state,
        )
        self.classifier_.fit(scaled_train, train[_TARGET_CLASS].to_numpy(dtype=int))
        raw_calibration_probabilities = self._aligned_probabilities(
            scaled_calibration
        )
        self.temperature_ = self._fit_temperature(
            raw_calibration_probabilities,
            calibrate[_TARGET_CLASS].to_numpy(dtype=int),
        )

        self.calibration_observations_ = int(len(calibrate))
        date_blocks = calibrate["date"].dt.floor(
            f"{_DATE_BLOCK_DAYS}D"
        )
        self.calibration_date_blocks_ = int(date_blocks.nunique())
        enough_support = (
            self.calibration_observations_ >= MIN_CALIBRATION_OBSERVATIONS
            and self.calibration_date_blocks_ >= MIN_CALIBRATION_DATE_BLOCKS
        )
        self.quantiles_calibrated_ = bool(enough_support)
        self.probabilities_calibrated_ = bool(
            enough_support
            and set(self.classifier_.classes_) == set(_CLASS_LABELS)
            and set(calibrate[_TARGET_CLASS].astype(int).unique())
            == set(_CLASS_LABELS)
        )
        self.training_data_end_ = _utc_dates(
            train[_TARGET_END], _TARGET_END
        ).max()
        self.calibration_data_end_ = _utc_dates(
            calibrate[_TARGET_END], _TARGET_END
        ).max()
        self._fitted = True
        return self

    def predict_batch(self, features: pd.DataFrame) -> pd.DataFrame:
        self._require_fitted()
        missing = set(self.feature_cols).difference(features.columns)
        if missing:
            raise ValueError(f"Faltan features para predecir: {sorted(missing)}")
        X = features.loc[:, self.feature_cols].apply(
            pd.to_numeric, errors="coerce"
        )
        values = X.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Las features de predicción deben ser finitas")

        quantile_values = {}
        for key in QUANTILE_KEYS:
            quantile_values[key] = (
                self.quantile_models_[key].predict(values)
                + self.quantile_offsets_[key]
            )
        ordered = np.maximum.accumulate(
            np.column_stack([quantile_values[key] for key in QUANTILE_KEYS]),
            axis=1,
        )
        simple_returns = np.expm1(ordered)
        if not np.isfinite(simple_returns).all():
            raise ValueError("El proveedor produjo cuantiles no finitos")

        raw_probabilities = self._aligned_probabilities(
            self.scaler_.transform(values)
        )
        calibrated_probabilities = softmax(
            np.log(np.clip(raw_probabilities, 1e-12, 1.0))
            / self.temperature_,
            axis=1,
        )
        output = pd.DataFrame(
            simple_returns,
            index=features.index,
            columns=QUANTILE_KEYS,
        )
        for index, key in enumerate(CLASS_KEYS):
            output[key] = calibrated_probabilities[:, index]
        return output

    def estimate(
        self,
        *,
        symbol: str,
        decision_date: object,
        spot_price: float,
        features: Mapping[str, float],
    ) -> ForecastEstimate:
        self._require_fitted()
        date = pd.Timestamp(decision_date)
        if date.tzinfo is None:
            raise ValueError("decision_date debe incluir zona horaria")
        date = date.tz_convert("UTC")
        if date <= self.calibration_data_end_:
            raise ValueError("decision_date debe ser posterior a calibración")
        if date.year == FINAL_TEST_YEAR:
            raise ValueError("El test final 2025 está reservado")
        if not np.isfinite(float(spot_price)) or float(spot_price) <= 0:
            raise ValueError("spot_price debe ser positivo y finito")
        missing = set(self.feature_cols).difference(features)
        if missing:
            raise ValueError(f"Faltan features para predecir: {sorted(missing)}")

        prediction = self.predict_batch(
            pd.DataFrame([{name: features[name] for name in self.feature_cols}])
        ).iloc[0]
        return ForecastEstimate(
            horizon_days=self.horizon_days,
            source="hist_gradient_boosting_quantiles+temperature_scaled_logistic",
            distribution_kind="conditional",
            return_quantiles={
                key: float(prediction[key]) for key in QUANTILE_KEYS
            },
            class_probabilities={
                key: float(prediction[key]) for key in CLASS_KEYS
            },
            quantiles_calibrated=self.quantiles_calibrated_,
            probabilities_calibrated=self.probabilities_calibrated_,
            calibration_observations=self.calibration_observations_,
            calibration_date_blocks=self.calibration_date_blocks_,
            training_data_end=self.training_data_end_,
            calibration_data_end=self.calibration_data_end_,
        )

    def _prepare_labeled_frame(
        self,
        frame: pd.DataFrame,
        split_name: str,
    ) -> pd.DataFrame:
        required = {
            "date",
            _TARGET_END,
            _TARGET_RETURN,
            _TARGET_CLASS,
            *self.feature_cols,
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"Faltan columnas de {split_name}: {sorted(missing)}"
            )
        data = frame.copy()
        data["date"] = _utc_dates(data["date"], f"{split_name}.date")
        data[_TARGET_END] = _utc_dates(
            data[_TARGET_END], f"{split_name}.{_TARGET_END}"
        )
        if (
            (data["date"].dt.year >= FINAL_TEST_YEAR).any()
            or (data[_TARGET_END].dt.year >= FINAL_TEST_YEAR).any()
        ):
            raise ValueError("El proveedor no acepta train/calibración de 2025 o posterior")
        for name in self.feature_cols:
            data[name] = pd.to_numeric(data[name], errors="coerce")
        data[_TARGET_RETURN] = pd.to_numeric(
            data[_TARGET_RETURN], errors="coerce"
        )
        data[_TARGET_CLASS] = pd.to_numeric(
            data[_TARGET_CLASS], errors="coerce"
        ).astype(float)
        finite = np.isfinite(
            data.loc[
                :, [*self.feature_cols, _TARGET_RETURN, _TARGET_CLASS]
            ].to_numpy(dtype=float)
        ).all(axis=1)
        valid = (
            finite
            & data[_TARGET_CLASS].isin(_CLASS_LABELS)
            & (data[_TARGET_END] > data["date"])
        )
        data = data.loc[valid].copy()
        data[_TARGET_CLASS] = data[_TARGET_CLASS].astype(int)
        return data

    def _aligned_probabilities(self, scaled_features: np.ndarray) -> np.ndarray:
        model_probabilities = self.classifier_.predict_proba(scaled_features)
        aligned = np.full(
            (len(scaled_features), len(_CLASS_LABELS)),
            1e-12,
            dtype=float,
        )
        for index, label in enumerate(self.classifier_.classes_):
            aligned[:, _CLASS_LABELS.index(int(label))] = model_probabilities[
                :, index
            ]
        aligned /= aligned.sum(axis=1, keepdims=True)
        return aligned

    @staticmethod
    def _fit_temperature(
        probabilities: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        if len(np.unique(labels)) < 2:
            return 1.0
        logits = np.log(np.clip(probabilities, 1e-12, 1.0))
        label_indexes = np.array(
            [_CLASS_LABELS.index(int(label)) for label in labels],
            dtype=int,
        )

        def loss(log_temperature: float) -> float:
            calibrated = softmax(logits / np.exp(log_temperature), axis=1)
            return float(
                -np.log(
                    np.clip(
                        calibrated[np.arange(len(labels)), label_indexes],
                        1e-12,
                        1.0,
                    )
                ).mean()
            )

        result = minimize_scalar(
            loss,
            bounds=(np.log(0.05), np.log(20.0)),
            method="bounded",
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError("No se pudo ajustar la temperatura de calibración")
        return float(np.exp(result.x))

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("El proveedor debe ajustarse antes de predecir")
