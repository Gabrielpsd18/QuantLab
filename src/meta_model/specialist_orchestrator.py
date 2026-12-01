"""Inference path that connects trained V3 specialists to arbitration and forecasts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.data_engine.reserved_assets import load_reserved_assets
from src.experts import EXPERT_CLASSES
from src.forecasting.forecast_engine_v3 import ForecastEngineV3, ForecastV3Output
from src.meta_model.arbitration_v3 import ArbitrationV3Engine
from src.meta_model.scenario_preanalysis import (
    SCENARIO_FEATURES,
    load_or_build_preanalysis,
    scenario_mixture_weights,
)
from src.simulator.v3_episode_generator import STYLE_CONFIG

STYLE_TIMEFRAMES = {
    style: config["decision_tf"] for style, config in STYLE_CONFIG.items()
}


class SpecialistOrchestratorV3:
    """Run trained specialist models with causal scenario/regime context."""

    def __init__(
        self,
        models_dir: Path,
        representation_dir: Path,
        budget_top_n: int = 3,
        preanalysis_dir: Optional[Path] = None,
    ):
        self.models_dir = Path(models_dir)
        self.representation_dir = Path(representation_dir)
        self.preanalysis_dir = (
            Path(preanalysis_dir)
            if preanalysis_dir is not None
            else self.models_dir.parent / "scenario_preanalysis"
        )
        self.arbitrator = ArbitrationV3Engine()
        self.forecaster = ForecastEngineV3(weekly_budget_top_n=budget_top_n)
        self.reserved_assets = set(load_reserved_assets())

    def run_style(
        self,
        style: str,
        features: pd.DataFrame,
        episodes: pd.DataFrame,
        as_of: Optional[pd.Timestamp] = None,
    ) -> Tuple[List[ForecastV3Output], Dict[Tuple[str, str], Dict[str, float]], Dict[str, object]]:
        if style not in STYLE_CONFIG:
            raise ValueError(f"Estilo V3 no soportado: {style}")
        required_features = {"date", "symbol", "close", *SCENARIO_FEATURES}
        missing = required_features.difference(features.columns)
        if missing:
            raise ValueError(f"Faltan columnas de features para {style}: {sorted(missing)}")
        if features.duplicated(["symbol", "date"]).any():
            raise ValueError(f"Features duplicadas por símbolo y fecha para {style}.")

        interval = pd.Timedelta(hours=STYLE_CONFIG[style]["decision_interval_hours"])
        feature_history = features.copy()
        feature_history["date"] = pd.to_datetime(
            feature_history["date"], utc=True, errors="raise"
        )
        cutoff = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        frame = feature_history
        frame = frame.loc[frame["date"] + interval <= cutoff].sort_values(["symbol", "date"])
        latest = frame.groupby("symbol", sort=False).tail(1).copy()
        if latest.empty:
            raise ValueError(f"No hay velas de decisión cerradas para {style} al corte {cutoff}.")

        scenario_path = (
            self.representation_dir / "scenario_recheck" / style
            / f"scenario_assignments_{style}.parquet"
        )
        if not scenario_path.is_file():
            raise FileNotFoundError(f"Faltan asignaciones de escenarios para {style}: {scenario_path}")
        scenarios = pd.read_parquet(scenario_path)
        required_scenarios = {"symbol", "date", "primary_scenario", "scenario_models_eligible"}
        if not required_scenarios.issubset(scenarios.columns):
            raise ValueError(f"Esquema de escenarios incompleto para {style}: {scenario_path}")
        scenarios["date"] = pd.to_datetime(scenarios["date"], utc=True, errors="raise")
        latest = latest.merge(
            scenarios[list(required_scenarios)],
            on=["symbol", "date"],
            how="left",
            validate="one_to_one",
        )

        regime_path = (
            self.representation_dir / style / f"market_regime_hmm_{style}.joblib"
        )
        if not regime_path.is_file():
            raise FileNotFoundError(f"Falta el modelo de régimen para {style}: {regime_path}")
        regime_detector = joblib.load(regime_path)
        btc = frame.loc[frame["symbol"].eq("BTCUSDT")].sort_values("date")
        if btc.empty or "log_return" not in btc or "vol_realized_20d" not in btc:
            raise ValueError(f"Faltan retornos/volatilidad de BTC para clasificar el régimen {style}.")
        regime_values = pd.to_numeric(btc["log_return"], errors="coerce").to_numpy(dtype=float)
        valid_regime = np.isfinite(regime_values)
        regime_frame = btc.loc[valid_regime].copy()
        if regime_frame.empty:
            raise ValueError(f"No hay retornos válidos de BTC para el régimen {style}.")
        regime_probabilities = regime_detector.hmm.filter_proba(
            regime_frame["log_return"].to_numpy(dtype=float)
        )
        regime_frame["regime_state"] = regime_probabilities.argmax(axis=1)
        latest = latest.merge(
            regime_frame[["date", "regime_state"]],
            on="date",
            how="left",
            validate="many_to_one",
        )

        models = {}
        missing_models = []
        for expert_class in EXPERT_CLASSES:
            expert_name = expert_class(version="V1").name
            model_path = self.models_dir / style / f"{expert_name}.joblib"
            if not model_path.is_file():
                missing_models.append(expert_name)
                continue
            bundle = joblib.load(model_path)
            if bundle.get("style") != style or bundle.get("expert_name") != expert_name:
                raise ValueError(f"El artefacto no coincide con {style}/{expert_name}: {model_path}")
            models[expert_name] = bundle["model"]
        if not models:
            raise FileNotFoundError(f"No hay especialistas V3 entrenados disponibles para {style}.")

        boundaries = self._train_boundary(style)
        history = episodes.copy()
        required_episodes = {
            "symbol", "decision_date", "exit_date", "expert_name",
            "outcome_status", "episode_return_R_net",
        }
        missing = required_episodes.difference(history.columns)
        if missing:
            raise ValueError(f"Faltan columnas de episodios para la matriz de competencia: {sorted(missing)}")
        history["decision_dt"] = pd.to_datetime(history["decision_date"], utc=True, errors="raise")
        history["exit_dt"] = pd.to_datetime(history["exit_date"], utc=True, errors="coerce")
        history = history.loc[
            ~history["symbol"].isin(self.reserved_assets)
            & history["outcome_status"].eq("resolved")
            & history["decision_dt"].lt(boundaries)
            & history["exit_dt"].lt(boundaries)
            & pd.to_numeric(history["episode_return_R_net"], errors="coerce").notna()
        ].copy()
        history = history.merge(
            scenarios[
                ["symbol", "date", "primary_scenario", "scenario_models_eligible"]
            ].rename(
                columns={
                    "date": "decision_dt",
                    "primary_scenario": "scenario_id",
                }
            ),
            on=["symbol", "decision_dt"],
            how="left",
            validate="many_to_one",
        )
        regime_lookup = regime_frame.set_index("date")["regime_state"]
        history["regime_state"] = history["decision_dt"].map(regime_lookup)
        history = history.loc[
            history["scenario_models_eligible"].eq(True)
            & pd.to_numeric(history["scenario_id"], errors="coerce").ge(0)
        ].dropna(subset=["scenario_id", "regime_state"])
        if history.empty:
            raise ValueError(f"No hay episodios históricos etiquetados para ajustar competencia en {style}.")
        feature_rows = feature_history.loc[
            :, ["symbol", "date", *SCENARIO_FEATURES]
        ]
        scenario_contexts = scenarios.loc[
            scenarios["partition"].eq("train")
            & scenarios["scenario_models_eligible"].eq(True)
            & pd.to_numeric(scenarios["primary_scenario"], errors="coerce").ge(0)
            & scenarios["date"].lt(boundaries),
            ["symbol", "date", "primary_scenario"],
        ].merge(
            feature_rows,
            on=["symbol", "date"],
            how="inner",
            validate="one_to_one",
        ).merge(
            regime_frame[["date", "regime_state"]],
            on="date",
            how="left",
            validate="many_to_one",
        ).rename(columns={"primary_scenario": "scenario_id"})
        scenario_feature_columns = list(SCENARIO_FEATURES)
        context_values = scenario_contexts.loc[:, scenario_feature_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        valid_context = (
            scenario_contexts["regime_state"].notna()
            & np.isfinite(context_values.to_numpy(dtype=float)).all(axis=1)
        )
        scenario_contexts = scenario_contexts.loc[valid_context].copy()
        scenario_contexts.loc[:, scenario_feature_columns] = context_values.loc[valid_context]
        scenario_contexts["scenario_id"] = scenario_contexts["scenario_id"].astype(int)
        scenario_contexts["regime_state"] = scenario_contexts["regime_state"].astype(int)
        if scenario_contexts.empty:
            raise ValueError(f"No hay contextos de escenario de entrenamiento para {style}.")

        preanalysis_path = self.preanalysis_dir / f"{style}.joblib"
        preanalyzer, matrix, preanalysis_cache_hit = load_or_build_preanalysis(
            preanalysis_path,
            style,
            scenario_contexts,
            history,
            min_cell_samples=10,
        )

        forecasts = []
        candidate_plans: Dict[Tuple[str, str], Dict[str, float]] = {}
        diagnostics: Dict[str, object] = {
            "missing_models": missing_models,
            "active_specialists": 0,
            "scenario_abstentions": 0,
            "scenario_preanalysis_cache_hit": preanalysis_cache_hit,
            "scenario_preanalysis": [],
        }
        for row in latest.itertuples(index=False):
            scenario_id = getattr(row, "primary_scenario")
            eligible = getattr(row, "scenario_models_eligible")
            regime_state = getattr(row, "regime_state")
            symbol = str(getattr(row, "symbol"))
            volatility = float(getattr(row, "atr_relative"))
            if not np.isfinite(volatility) or volatility <= 0:
                raise ValueError(f"atr_relative inválido para {symbol} en {style}.")
            is_unrecognized_scenario = (
                pd.isna(scenario_id) or pd.isna(regime_state) or int(scenario_id) < 0
            )
            # El orquestador evalúa los planes de los especialistas;
            # solo se abstiene si el escenario está marcado explícitamente como no elegible
            # y no hay suficiente estabilidad. Si el escenario es desconocido (-1), se usa
            # competencia incondicional basada en régimen en lugar de descartar ciegamente.
            if pd.isna(regime_state):
                diagnostics["scenario_abstentions"] += 1
                diagnostics["scenario_preanalysis"].append({
                    "symbol": symbol,
                    "status": "missing_regime",
                    "detected_scenario": None if pd.isna(scenario_id) else int(scenario_id),
                    "regime_state": None,
                    "nearest_distance": None,
                    "training_radius": preanalyzer.training_radius,
                    "similar_scenarios": [],
                    "specialists": [],
                    "orchestrator_weights": [],
                    "recommended_specialist": None,
                })
                arbitration = self.arbitrator.arbitrate(symbol, [], {})
                forecasts.append(self.forecaster.generate_forecast(
                    symbol=symbol,
                    style=style,
                    horizon_hours=STYLE_CONFIG[style]["horizon_hours"],
                    arbitration=arbitration,
                    volatility_sigma=volatility,
                ))
                continue

            scenario_num = int(scenario_id) if (
                not pd.isna(scenario_id) and int(scenario_id) >= 0
            ) else -1
            analysis = preanalyzer.analyze(
                {name: getattr(row, name) for name in SCENARIO_FEATURES},
                int(regime_state),
                scenario_num,
            )
            analysis["symbol"] = symbol
            analysis["scenario_eligible"] = (
                bool(eligible) if not pd.isna(eligible) else False
            )
            analysis["orchestrator_weights"] = []
            analysis["recommended_specialist"] = None
            diagnostics["scenario_preanalysis"].append(analysis)

            series = pd.Series(row._asdict())
            expert_outputs = []
            specialist_data = {}
            for expert_class in EXPERT_CLASSES:
                expert_name = expert_class(version="V1").name
                model = models.get(expert_name)
                if model is None:
                    continue
                expert = expert_class(version="V1")
                plan = expert.evaluate_playbook(series)
                if plan.get("estado") not in ("setup", "disparado") or plan.get("direccion") not in ("largo", "corto"):
                    continue
                x = (
                    series.reindex(model.feature_names)
                    .apply(pd.to_numeric, errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                    .reshape(1, -1)
                )
                probability = float(model.classifier.predict_proba(x)[0, 1])
                if model.calibrator is not None:
                    probability = float(model.calibrator.predict([probability])[0])
                quantiles = np.sort(np.asarray([
                    model.regressor_p10.predict(x)[0],
                    model.regressor_p50.predict(x)[0],
                    model.regressor_p90.predict(x)[0],
                ], dtype=float))
                if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
                    raise ValueError(f"Probabilidad inválida para {symbol}/{expert_name}/{style}.")
                if not np.isfinite(quantiles).all():
                    raise ValueError(f"Cuantiles inválidos para {symbol}/{expert_name}/{style}.")
                if probability <= 0.5 or quantiles[1] <= 0.0:
                    continue
                specialist_data[expert_name] = (plan, probability, quantiles)
                expert_outputs.append({
                    "experto": expert_name,
                    "estado": plan["estado"],
                    "direccion": plan["direccion"],
                    "aplicabilidad": float(plan.get("aplicabilidad", 0.5)),
                    "plan": plan,
                })
            if not expert_outputs:
                arbitration = self.arbitrator.arbitrate(symbol, [], {})
                forecasts.append(self.forecaster.generate_forecast(
                    symbol=symbol,
                    style=style,
                    horizon_hours=STYLE_CONFIG[style]["horizon_hours"],
                    arbitration=arbitration,
                    volatility_sigma=volatility,
                ))
                continue

            competence = scenario_mixture_weights(
                matrix,
                list(specialist_data),
                analysis,
            )
            analysis["orchestrator_weights"] = [
                {"expert_name": name, "weight": float(weight)}
                for name, weight in sorted(
                    competence.items(), key=lambda item: (-item[1], item[0])
                )
            ]
            analysis["recommended_specialist"] = (
                analysis["orchestrator_weights"][0]["expert_name"]
                if analysis["orchestrator_weights"]
                else None
            )
            weighted = {}
            for name, (plan, probability, quantiles) in specialist_data.items():
                score = competence[name] * probability * max(float(quantiles[1]), 0.01)
                weighted[name] = score * max(float(plan.get("aplicabilidad", 0.5)), 0.0)
            total = sum(weighted.values())
            if total <= 0:
                arbitration = self.arbitrator.arbitrate(symbol, [], {})
                forecasts.append(self.forecaster.generate_forecast(
                    symbol=symbol,
                    style=style,
                    horizon_hours=STYLE_CONFIG[style]["horizon_hours"],
                    arbitration=arbitration,
                    volatility_sigma=volatility,
                ))
                continue
            weights = {name: score / total for name, score in weighted.items()}
            arbitration = self.arbitrator.arbitrate(
                symbol=symbol,
                expert_outputs=expert_outputs,
                weights_by_expert=weights,
                regime_label=str(int(regime_state)),
            )
            matched = [
                (name, value) for name, value in specialist_data.items()
                if value[0]["direccion"] == arbitration.chosen_direction
            ]
            calibrated_probability = None
            base_quantiles = None
            if matched:
                selected_weight = sum(weights[name] for name, _ in matched)
                calibrated_probability = sum(
                    weights[name] * value[1] for name, value in matched
                ) / selected_weight
                sign = 1.0 if arbitration.chosen_direction == "largo" else -1.0
                predicted = np.zeros(3)
                for name, (plan, _, quantiles) in matched:
                    stop_fraction = abs(float(plan.get("invalidacion", 0.0)))
                    predicted += (
                        weights[name] / selected_weight
                        * sign * stop_fraction * quantiles
                    )
                predicted.sort()
                base_quantiles = {
                    "p10": float(predicted[0]),
                    "p25": float((predicted[0] + predicted[1]) / 2),
                    "p50": float(predicted[1]),
                    "p75": float((predicted[1] + predicted[2]) / 2),
                    "p90": float(predicted[2]),
                }
            forecasts.append(self.forecaster.generate_forecast(
                symbol=symbol,
                style=style,
                horizon_hours=STYLE_CONFIG[style]["horizon_hours"],
                arbitration=arbitration,
                volatility_sigma=volatility,
                base_quantiles=base_quantiles,
                calibrated_p_win=calibrated_probability,
            ))
            diagnostics["active_specialists"] += len(specialist_data)
            if arbitration.consolidated_plan:
                candidate_plans[(symbol, style)] = arbitration.consolidated_plan

        return forecasts, candidate_plans, diagnostics

    def _train_boundary(self, style: str) -> pd.Timestamp:
        report_paths = (
            self.models_dir / "training_report_all.json",
            self.models_dir / f"training_report_{style}.json",
        )
        for report_path in report_paths:
            if not report_path.is_file():
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            record = report.get("styles", {}).get(style)
            if record and record.get("split_boundaries_utc", {}).get("train_end_exclusive"):
                return pd.Timestamp(record["split_boundaries_utc"]["train_end_exclusive"])
        raise FileNotFoundError(
            f"Falta el corte temporal del entrenamiento de {style}: {report_paths[-1]}"
        )
