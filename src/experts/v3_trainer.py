"""Entrenador de especialistas V3 con Curriculum Learning y Pesos de Unicidad.

Implementa (Módulo 05 V3 / Hipótesis H3):
1. Ponderación estricta por pesos de unicidad muestral de López de Prado (sample_weight).
2. Curriculum Learning en dos fases:
   - Fase 1: Entrenamiento inicial sobre casos claros (|R neto| >= 1.0).
   - Fase 2: Refinamiento con el dataset completo (incluyendo casos marginales).
3. Meta-labeling con clasificadores y regresores cuantílicos (P10, P50, P90).
4. Calibración de probabilidad de éxito en bloque cronológico de validación.
5. Evaluación comparativa formal frente a líneas base (Hipótesis H3).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

logger = logging.getLogger(__name__)


@dataclass
class SpecialistV3Model:
    """Contenedor de modelos ajustados para un especialista V3."""

    expert_name: str
    style: str
    feature_names: List[str]
    classifier: Any
    regressor_p10: Any
    regressor_p50: Any
    regressor_p90: Any
    metrics: Dict[str, float]
    calibrator: Any = None
    curriculum_phase_completed: int = 2


class SpecialistV3Trainer:
    """Pipeline de entrenamiento curricular y calibración de especialistas V3."""

    def __init__(
        self,
        random_state: int = 42,
        min_samples: int = 30,
    ):
        self.random_state = random_state
        self.min_samples = min_samples

    def train_expert(
        self,
        expert_name: str,
        style: str,
        episodes_df: pd.DataFrame,
        features_df: pd.DataFrame,
        feature_names: List[str],
        use_curriculum: bool = True,
        clear_case_threshold_R: float = 0.8,
        calibration_df: Optional[pd.DataFrame] = None,
    ) -> Optional[SpecialistV3Model]:
        """Entrena un especialista usando curriculum learning y pesos de unicidad."""
        # 1. Filtrar episodios resueltos para este experto
        mask = (episodes_df["expert_name"] == expert_name) if "expert_name" in episodes_df.columns else (episodes_df["expert"] == expert_name)
        if "style" in episodes_df.columns:
            mask = mask & (episodes_df["style"] == style)

        ep_sub = episodes_df[
            mask
            & episodes_df["outcome_status"].eq("resolved")
            & pd.to_numeric(episodes_df["episode_return_R_net"], errors="coerce").notna()
        ].copy()
        if len(ep_sub) < self.min_samples:
            logger.warning(f"Muestras insuficientes para {expert_name} ({len(ep_sub)} < {self.min_samples})")
            return None

        merged = self._align_features(ep_sub, features_df, feature_names)

        if len(merged) < self.min_samples:
            logger.warning(f"Muestras insuficientes tras alineación de features ({len(merged)})")
            return None

        available_features = list(feature_names)
        X = self._feature_matrix(merged, available_features)
        y_r_net = merged["episode_return_R_net"].values.astype(float)
        y_binary = (y_r_net > 0).astype(int)
        if len(np.unique(y_binary)) < 2:
            logger.warning(f"Una sola clase para {expert_name}; no se entrena el modelo.")
            return None

        weights = self._sample_weights(merged)

        # 3. Curriculum: warm-start the full-data fit from clear cases.
        clf = HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.05,
            random_state=self.random_state,
            min_samples_leaf=10,
            warm_start=use_curriculum,
        )
        if use_curriculum:
            clear_mask = np.abs(y_r_net) >= clear_case_threshold_R
            if np.sum(clear_mask) >= 20 and len(np.unique(y_binary[clear_mask])) == 2:
                clf.set_params(max_iter=40, min_samples_leaf=5)
                clf.fit(X[clear_mask], y_binary[clear_mask], sample_weight=weights[clear_mask])
                clf.set_params(max_iter=80, min_samples_leaf=10)
                clf.fit(X, y_binary, sample_weight=weights)
            else:
                clf.set_params(warm_start=False)
                clf.fit(X, y_binary, sample_weight=weights)
        else:
            clf.set_params(warm_start=False)
            clf.fit(X, y_binary, sample_weight=weights)

        # Regresores cuantílicos para R neto (P10, P50, P90)
        reg_p10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, random_state=self.random_state)
        reg_p50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, random_state=self.random_state)
        reg_p90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, random_state=self.random_state)

        reg_p10.fit(X, y_r_net, sample_weight=weights)
        reg_p50.fit(X, y_r_net, sample_weight=weights)
        reg_p90.fit(X, y_r_net, sample_weight=weights)

        calibrator = None
        if calibration_df is not None:
            calibration_rows = self._select_rows(calibration_df, expert_name, style)
            if len(calibration_rows) > 0:
                calibration_merged = self._align_features(
                    calibration_rows, features_df, available_features
                )
                calibration_targets = (
                    calibration_merged["episode_return_R_net"].to_numpy(dtype=float) > 0
                ).astype(int)
                if len(calibration_merged) >= self.min_samples and len(np.unique(calibration_targets)) == 2:
                    calibration_X = self._feature_matrix(calibration_merged, available_features)
                    calibrator = IsotonicRegression(out_of_bounds="clip").fit(
                        clf.predict_proba(calibration_X)[:, 1],
                        calibration_targets,
                    )

        # Training metrics are diagnostic only; final performance must use a later split.
        proba_pred = clf.predict_proba(X)[:, 1]
        auc = (
            float(roc_auc_score(y_binary, proba_pred, sample_weight=weights))
            if len(np.unique(y_binary)) == 2 else float("nan")
        )
        brier = float(brier_score_loss(y_binary, proba_pred, sample_weight=weights))
        mean_r_net = float(np.average(y_r_net, weights=weights))

        metrics = {
            "auc": round(auc, 4),
            "brier": round(brier, 4),
            "mean_R_net": round(mean_r_net, 4),
            "n_samples": int(len(merged)),
            "win_rate": round(float(np.mean(y_binary)), 4),
        }

        return SpecialistV3Model(
            expert_name=expert_name,
            style=style,
            feature_names=available_features,
            classifier=clf,
            regressor_p10=reg_p10,
            regressor_p50=reg_p50,
            regressor_p90=reg_p90,
            metrics=metrics,
            calibrator=calibrator,
        )

    @staticmethod
    def _select_rows(episodes: pd.DataFrame, expert_name: str, style: str) -> pd.DataFrame:
        expert_col = "expert_name" if "expert_name" in episodes.columns else "expert"
        required = {expert_col, "style", "outcome_status", "episode_return_R_net"}
        missing = required.difference(episodes.columns)
        if missing:
            raise ValueError(f"Faltan columnas de entrenamiento V3: {sorted(missing)}")
        return episodes.loc[
            episodes[expert_col].eq(expert_name)
            & episodes["style"].eq(style)
            & episodes["outcome_status"].eq("resolved")
            & pd.to_numeric(episodes["episode_return_R_net"], errors="coerce").notna()
        ].copy()

    @staticmethod
    def _align_features(
        episodes: pd.DataFrame,
        features_df: pd.DataFrame,
        feature_names: List[str],
    ) -> pd.DataFrame:
        required_features = {"symbol", "date", *feature_names}
        missing_features = required_features.difference(features_df.columns)
        if missing_features:
            raise ValueError(f"Faltan features V3 requeridas: {sorted(missing_features)}")
        if features_df.duplicated(["symbol", "date"]).any():
            raise ValueError("Features duplicadas por símbolo y timestamp.")
        rows = episodes.copy()
        rows["decision_dt"] = pd.to_datetime(rows["decision_date"], utc=True, errors="raise")
        features = features_df[["symbol", "date", *feature_names]].copy()
        features["feat_dt"] = pd.to_datetime(features["date"], utc=True, errors="raise")
        return rows.merge(
            features.drop(columns="date"),
            left_on=["symbol", "decision_dt"],
            right_on=["symbol", "feat_dt"],
            how="inner",
            validate="many_to_one",
        )

    @staticmethod
    def _feature_matrix(rows: pd.DataFrame, feature_names: List[str]) -> np.ndarray:
        values = (
            rows[feature_names]
            .apply(pd.to_numeric, errors="raise")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        if not np.isfinite(values).all():
            raise ValueError("La matriz de features del especialista contiene valores no finitos.")
        return values

    @staticmethod
    def _sample_weights(rows: pd.DataFrame) -> np.ndarray:
        if "uniqueness_score" not in rows:
            raise ValueError("Los episodios V3 deben contener uniqueness_score.")
        weights = pd.to_numeric(rows["uniqueness_score"], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("uniqueness_score debe contener pesos finitos no negativos.")
        return weights / weights.sum()

    def evaluate_expert(
        self,
        model: SpecialistV3Model,
        episodes_df: pd.DataFrame,
        features_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Evaluate a fitted expert on resolved outcomes held out chronologically."""
        selected = self._select_rows(episodes_df, model.expert_name, model.style)
        merged = self._align_features(selected, features_df, model.feature_names)
        if merged.empty:
            return {"n_samples": 0, "auc": None, "brier": None, "mean_R_net": None}

        X = self._feature_matrix(merged, model.feature_names)
        returns = merged["episode_return_R_net"].to_numpy(dtype=float)
        target = (returns > 0).astype(int)
        probabilities = model.classifier.predict_proba(X)[:, 1]
        if model.calibrator is not None:
            probabilities = model.calibrator.predict(probabilities)
        metrics: Dict[str, Any] = {
            "n_samples": int(len(merged)),
            "win_rate": float(target.mean()),
            "mean_R_net": float(returns.mean()),
            "brier": float(brier_score_loss(target, probabilities)),
            "log_loss": float(log_loss(target, probabilities, labels=[0, 1])),
            "auc": (
                float(roc_auc_score(target, probabilities))
                if len(np.unique(target)) == 2 else None
            ),
            "calibrated": model.calibrator is not None,
        }
        return metrics
