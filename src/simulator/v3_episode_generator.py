"""Generador integral de episodios V3 guiado por CUSUM, costos de futuros y eventos.

Construye el dataset de entrenamiento y evaluación de episodios V3 a partir de:
1. Muestreo CUSUM para eventos discretos en la temporalidad de decisión.
2. Evaluación de playbooks de los 5 especialistas.
3. Filtro de ejecución de futuros (stop mínimo, p*, margen y funding).
4. Replay reactivo por eventos E1–E4 y resolución intravela.
5. Ponderación por unicidad (López de Prado) para corregir concurrencia temporal.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from src.experts import EXPERT_CLASSES
from .cost_model import FuturesExecutionCosts
from .cusum import cusum_filter, compute_concurrency_and_uniqueness, sample_weights_by_uniqueness
from .event_simulator import EventEpisodeSimulator, EventEpisodeOutcome


STYLE_CONFIG = {
    "tactical": {
        "decision_tf": "1h",
        "management_tf": "15m",
        "decision_interval_hours": 1.0,
        "horizon_hours": 24.0,
        "default_leverage": 4.0,
        "cusum_atr_multiplier": 2.0,
        "cusum_threshold_max": 0.08,
    },
    "swing_short": {
        "decision_tf": "4h",
        "management_tf": "1h",
        "decision_interval_hours": 4.0,
        "horizon_hours": 168.0, # 7 días
        "default_leverage": 3.0,
        "cusum_atr_multiplier": 2.4,
        "cusum_threshold_max": 0.08,
    },
    "swing_positional": {
        "decision_tf": "1d",
        "management_tf": "4h",
        "decision_interval_hours": 24.0,
        "horizon_hours": 720.0, # 30 días
        "default_leverage": 1.5,
        "cusum_atr_multiplier": 3.0,
        "cusum_threshold_max": 0.25,
    },
    "swing_3d": {
        "decision_tf": "3d",
        "management_tf": "4h",
        "decision_interval_hours": 72.0,
        "horizon_hours": 72.0,
        "default_leverage": 1.0,
        "cusum_atr_multiplier": 3.2,
        "cusum_threshold_max": 0.25,
    },
    "swing_7d": {
        "decision_tf": "1w",
        "management_tf": "4h",
        "decision_interval_hours": 168.0,
        "horizon_hours": 168.0,
        "default_leverage": 1.0,
        "cusum_atr_multiplier": 3.5,
        "cusum_threshold_max": 0.25,
    },
}


class V3EpisodeGenerator:
    """Generador y orquestador del dataset de episodios V3."""

    def __init__(
        self,
        costs: Optional[FuturesExecutionCosts] = None,
        styles: Optional[Sequence[str]] = None,
    ):
        self.costs = costs or FuturesExecutionCosts()
        self.styles = list(styles) if styles else list(STYLE_CONFIG)
        self.simulator = EventEpisodeSimulator(self.costs)

    def extract_cusum_decision_points(
        self,
        bars: pd.DataFrame,
        style: str = "swing_short",
    ) -> List[int]:
        """Detecta las barras candidatas a decisión usando el filtro CUSUM sobre volatilidad ATR."""
        if len(bars) < 25:
            return []

        config = STYLE_CONFIG.get(style, STYLE_CONFIG["swing_short"])
        mult = config["cusum_atr_multiplier"]

        close_prices = bars["close"].astype(float)
        
        # Calcular serie ATR(20) o proxy de rango si no viene en las columnas
        if "atr_relative" in bars.columns:
            threshold_series = bars["atr_relative"].astype(float) * mult
        else:
            high_low_range = (bars["high"].astype(float) - bars["low"].astype(float)) / close_prices
            threshold_series = high_low_range.rolling(20, min_periods=5).mean().fillna(0.015) * mult

        threshold_series = np.clip(
            threshold_series,
            0.005,
            config["cusum_threshold_max"],
        )

        # Aplicar filtro CUSUM
        indices = np.arange(len(bars))
        event_indices = cusum_filter(close_prices.values, threshold_series.values)

        # Retornar los índices como enteros válidos para decisión (dejando margen de entrada)
        return [int(idx) for idx in event_indices if 0 < idx < len(bars) - 2]

    def generate_episodes_for_series(
        self,
        symbol: str,
        features_df: pd.DataFrame,
        management_df: Optional[pd.DataFrame] = None,
        lower_tf_df: Optional[pd.DataFrame] = None,
        funding_df: Optional[pd.DataFrame] = None,
        style: str = "swing_short",
        apply_filter: bool = True,
        decision_dates: Optional[pd.DatetimeIndex] = None,
    ) -> pd.DataFrame:
        """Genera y simula todos los episodios para un activo y estilo específicos."""
        config = STYLE_CONFIG.get(style, STYLE_CONFIG["swing_short"])
        horizon_hours = config["horizon_hours"]
        leverage = config["default_leverage"]

        bars = features_df.copy()
        if "date" in bars.columns:
            bars["date"] = pd.to_datetime(bars["date"], utc=True)
            bars = bars.sort_values("date").reset_index(drop=True)

        mgmt_bars = management_df.copy() if management_df is not None else bars
        if "date" in mgmt_bars.columns:
            mgmt_bars["date"] = pd.to_datetime(mgmt_bars["date"], utc=True)
            mgmt_bars = mgmt_bars.sort_values("date").reset_index(drop=True)
            management_dates = pd.DatetimeIndex(mgmt_bars["date"])
        else:
            management_dates = None

        lower_bars = lower_tf_df.copy() if lower_tf_df is not None else None
        if lower_bars is not None and "date" in lower_bars.columns:
            lower_bars["date"] = pd.to_datetime(lower_bars["date"], utc=True)
            lower_bars = lower_bars.set_index("date").sort_index()

        funding_lookup = None
        if (
            funding_df is not None
            and not funding_df.empty
            and {"date", "funding_rate"}.issubset(funding_df.columns)
        ):
            funding_dates = pd.to_datetime(funding_df["date"], utc=True)
            funding_rates = pd.to_numeric(funding_df["funding_rate"], errors="raise")
            funding_lookup = dict(zip(funding_dates, funding_rates))

        if decision_dates is None:
            decision_indices = self.extract_cusum_decision_points(bars, style=style)
        else:
            decision_indices = np.flatnonzero(bars["date"].isin(decision_dates)).tolist()
        if decision_dates is None and not decision_indices:
            # Fallback espaciado si CUSUM no arroja puntos (poca historia)
            decision_indices = list(range(20, len(bars) - 2, 5))

        outcomes: List[EventEpisodeOutcome] = []

        # Instanciar expertos
        experts = [expert_cls(horizon_days=max(1, int(horizon_hours / 24)), version="V1") for expert_cls in EXPERT_CLASSES]

        candles = None
        decision_interval = pd.Timedelta(hours=config["decision_interval_hours"])
        horizon = pd.Timedelta(hours=horizon_hours)
        management_interval = pd.Timedelta(config["management_tf"]) if management_df is not None else decision_interval
        if management_dates is not None:
            candles = list(mgmt_bars[["date","open","high","low","close"]].itertuples(index=False,name=None))
        for d_idx in decision_indices:
            decision_row = bars.iloc[d_idx]
            decision_date = decision_row["date"] if "date" in decision_row else pd.Timestamp(decision_row.name)

            # Start only when management data is contiguous with the decision.
            if management_dates is not None:
                # Futures candles are labelled by open time. The playbook uses
                # their closing features, so execution starts after that close.
                decision_close = decision_date + decision_interval
                management_start = management_dates.searchsorted(decision_close, side="left")
                if management_start >= len(mgmt_bars):
                    continue
                entry_date = management_dates[management_start]
            else:
                sub_mgmt = mgmt_bars.iloc[d_idx + 1:].reset_index(drop=True)
                if sub_mgmt.empty:
                    continue
                entry_date = pd.Timestamp(
                    sub_mgmt.iloc[0]["date"] if "date" in sub_mgmt.columns else sub_mgmt.index[0]
                )

            if entry_date - pd.Timestamp(decision_date) > decision_interval * 1.5:
                continue
            window = None
            if candles is not None:
                management_end = management_dates.searchsorted(entry_date + horizon, side="right")
                window = candles[management_start:management_end]
                sub_mgmt = mgmt_bars
                entry_expected = window[0][1]
            else:
                entry_expected = float(sub_mgmt.iloc[0]["open"])
            for expert in experts:
                plan_eval = expert.evaluate_playbook(decision_row)
                estado = plan_eval.get("estado", "inactivo")
                if estado not in ("setup", "disparado"):
                    continue

                direction = plan_eval.get("direccion", "neutral")
                if direction not in ("largo", "corto"):
                    continue

                inv = abs(float(plan_eval.get("invalidacion", 0.02)))
                obj = abs(float(plan_eval.get("objetivo", 0.05)))

                outcome = self.simulator.simulate_plan(
                    symbol=symbol,
                    expert_name=expert.name,
                    style=style,
                    direction=direction,
                    decision_date=decision_date,
                    entry_price_expected=entry_expected,
                    stop_fraction=inv,
                    target_fraction=obj,
                    horizon_hours=horizon_hours,
                    management_bars=sub_mgmt,
                    lower_timeframe_bars=lower_bars,
                    prepared_candles=window,
                    management_interval=management_interval if window is not None else None,
                    funding_history=funding_df,
                    leverage=leverage,
                    p_win_calibrated=float(plan_eval.get("aplicabilidad", 0.50)),
                    apply_filter=apply_filter,
                    funding_rates_by_timestamp=funding_lookup,
                )
                outcomes.append(outcome)

        if not outcomes:
            return pd.DataFrame()

        # Convertir a DataFrame
        records = [asdict(out) for out in outcomes]
        df_out = pd.DataFrame(records)
        df_out["cusum_atr_multiplier"] = config["cusum_atr_multiplier"]
        df_out["cusum_threshold_floor"] = 0.005
        df_out["cusum_threshold_cap"] = config["cusum_threshold_max"]

        # Calcular concurrencia y pesos de unicidad para episodios con fechas válidas
        valid_mask = df_out["entry_date"].notna() & df_out["exit_date"].notna()
        if valid_mask.any():
            df_out["uniqueness_score"] = np.nan
            df_out["sample_weight"] = np.nan
            df_out["mean_dataset_uniqueness"] = np.nan
            valid_rows = df_out.loc[valid_mask]
            for _, expert_rows in valid_rows.groupby("expert_name", sort=False):
                row_indices = expert_rows.index
                intervals = list(zip(expert_rows["entry_date"], expert_rows["exit_date"]))
                uniqueness_scores, mean_uniq = compute_concurrency_and_uniqueness(intervals)
                weights = sample_weights_by_uniqueness(uniqueness_scores)
                df_out.loc[row_indices, "uniqueness_score"] = uniqueness_scores
                df_out.loc[row_indices, "sample_weight"] = weights
                df_out.loc[row_indices, "mean_dataset_uniqueness"] = mean_uniq
        else:
            df_out["uniqueness_score"] = 1.0
            df_out["sample_weight"] = 1.0 / len(df_out)
            df_out["mean_dataset_uniqueness"] = 1.0

        return df_out
