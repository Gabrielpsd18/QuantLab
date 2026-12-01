"""Forecast Engine Probabilístico y Asignador de Presupuesto Semanal V3 (Módulo 07 y 09).

Implementa:
1. Producción de distribuciones predictivas por estilo y horizonte (P10–P90, P(+), P(-), P(lateral)).
2. Priorización de magnitud y volatilidad esperada sobre dirección simple (Hipótesis H1).
3. Presupuesto Semanal de Operaciones (Top-N): selecciona las N mejores operaciones
   semanales ordenadas por esperanza neta E[R neto].
4. Control de correlación y concentración: limita la exposición conjunta a activos correlacionados con BTC.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from src.simulator.cost_model import FuturesExecutionCosts
from src.meta_model.arbitration_v3 import ArbitrationV3Decision


@dataclass
class ForecastV3Output:
    """Predicción probabilística formal y cuantiles por horizonte."""

    symbol: str
    style: str
    horizon_hours: float
    decision_type: str            # "concordancia", "conflicto", "abstencion"
    direction: Optional[str]      # "largo", "corto", o None
    p_positive: float
    p_negative: float
    p_lateral: float
    quantiles: Dict[str, float]   # {"p10": ..., "p25": ..., "p50": ..., "p75": ..., "p90": ...}
    expected_magnitude_pct: float
    expected_net_R: float
    cost_in_R: float
    is_actionable: bool
    filter_status: str            # "passed", "rejected", "abstained"
    dominant_expert: Optional[str]
    conditional_scenarios: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class BudgetedSignal:
    """Señal admitida dentro del presupuesto de cartera."""

    rank: int
    symbol: str
    style: str
    direction: str
    expected_net_R: float
    p_win: float
    correlation_with_btc: float
    plan: Optional[Dict[str, Any]]


class ForecastEngineV3:
    """Motor de pronóstico probabilístico y asignación de presupuesto para V3."""

    def __init__(
        self,
        costs: Optional[FuturesExecutionCosts] = None,
        lateral_threshold_sigma_factor: float = 0.50,
        weekly_budget_top_n: int = 3,
        max_btc_correlated_fraction: float = 0.40,
    ):
        self.costs = costs or FuturesExecutionCosts()
        self.lateral_factor = lateral_threshold_sigma_factor
        self.top_n = weekly_budget_top_n
        self.max_btc_corr_ratio = max_btc_correlated_fraction

    def generate_forecast(
        self,
        symbol: str,
        style: str,
        horizon_hours: float,
        arbitration: ArbitrationV3Decision,
        volatility_sigma: float,
        base_quantiles: Optional[Dict[str, float]] = None,
        calibrated_p_win: Optional[float] = None,
    ) -> ForecastV3Output:
        """Produce la salida probabilística estructurada a partir del arbitraje."""
        # Umbral dinámico de movimiento lateral: k * sigma * sqrt(h_normalizado)
        h_factor = np.sqrt(max(0.1, horizon_hours / 24.0))
        lateral_threshold = max(0.005, self.lateral_factor * volatility_sigma * h_factor)

        if arbitration.is_abstention:
            return ForecastV3Output(
                symbol=symbol,
                style=style,
                horizon_hours=horizon_hours,
                decision_type="abstencion",
                direction=None,
                p_positive=0.333,
                p_negative=0.333,
                p_lateral=0.334,
                quantiles={"p10": -0.03, "p25": -0.01, "p50": 0.0, "p75": +0.01, "p90": +0.03},
                expected_magnitude_pct=round(lateral_threshold * 2.0 * 100, 2),
                expected_net_R=0.0,
                cost_in_R=0.0,
                is_actionable=False,
                filter_status="abstained",
                dominant_expert=None,
            )

        direction = arbitration.chosen_direction
        conf = arbitration.confidence_score
        if calibrated_p_win is not None:
            if not np.isfinite(calibrated_p_win) or not 0.0 <= calibrated_p_win <= 1.0:
                raise ValueError("calibrated_p_win debe ser finito y pertenecer a [0, 1].")
            conf = float(calibrated_p_win)

        if direction == "largo":
            p_pos = float(np.clip(conf, 0.40, 0.85))
            p_lat = 0.15
            p_neg = float(np.clip(1.0 - p_pos - p_lat, 0.05, 0.45))
        elif direction == "corto":
            p_neg = float(np.clip(conf, 0.40, 0.85))
            p_lat = 0.15
            p_pos = float(np.clip(1.0 - p_neg - p_lat, 0.05, 0.45))
        else:
            # Conflicto: distribución simétrica ensanchada
            p_pos, p_neg, p_lat = 0.40, 0.40, 0.20

        # Cuantiles P10–P90: drift direccional, dispersión proporcional a vol y horizonte
        if base_quantiles:
            q = base_quantiles
        else:
            # Signo del drift según dirección ganadora
            dir_sign = 1.0 if direction == "largo" else -1.0
            confidence_magnitude = abs(p_pos - p_neg)
            drift = dir_sign * confidence_magnitude * volatility_sigma * h_factor
            spread = max(0.001, 1.645 * volatility_sigma * h_factor)  # ~90% intervalo normal
            q = {
                "p10": round(float(drift - spread), 4),
                "p25": round(float(drift - spread * 0.5), 4),
                "p50": round(float(drift), 4),
                "p75": round(float(drift + spread * 0.5), 4),
                "p90": round(float(drift + spread), 4),
            }

        # Asegurar orden monotónico no cruzado
        vals = sorted(q.values())
        q = {"p10": vals[0], "p25": vals[1], "p50": vals[2], "p75": vals[3], "p90": vals[4]}

        expected_mag = (q["p90"] - q["p10"]) / 2.0
        c_r = 0.05 # Costo base estimado en R
        p_win = p_pos if direction == "largo" else (p_neg if direction == "corto" else 0.50)
        e_net = self.costs.expected_net_R(p_win=p_win, R_ratio=2.0, c_R=c_r)

        is_actionable = (arbitration.decision == "concordancia") and (e_net >= self.costs.delta_min_R)

        return ForecastV3Output(
            symbol=symbol,
            style=style,
            horizon_hours=horizon_hours,
            decision_type=arbitration.decision,
            direction=direction,
            p_positive=round(p_pos, 4),
            p_negative=round(p_neg, 4),
            p_lateral=round(p_lat, 4),
            quantiles=q,
            expected_magnitude_pct=round(expected_mag * 100, 2),
            expected_net_R=round(e_net, 4),
            cost_in_R=c_r,
            is_actionable=is_actionable,
            filter_status="passed" if is_actionable else "rejected",
            dominant_expert=arbitration.dominant_expert,
            conditional_scenarios=arbitration.conditional_scenarios,
        )

    def select_budgeted_portfolio(
        self,
        candidate_forecasts: Sequence[ForecastV3Output],
        candidate_plans: Dict[Any, Dict[str, Any]],
        btc_correlations: Dict[str, float],
    ) -> List[BudgetedSignal]:
        """Aplica el presupuesto semanal (Top-N) respetando los límites de correlación con BTC."""
        # 1. Filtrar solo las señales accionables
        actionable = [f for f in candidate_forecasts if f.is_actionable and f.direction]
        if not actionable:
            return []

        # 2. Ordenar de mayor a menor por ventaja neta esperada
        sorted_candidates = sorted(actionable, key=lambda x: x.expected_net_R, reverse=True)

        selected: List[BudgetedSignal] = []
        btc_correlated_count = 0
        max_btc_slots = max(1, int(self.top_n * self.max_btc_corr_ratio))

        for candidate in sorted_candidates:
            if len(selected) >= self.top_n:
                break

            corr = btc_correlations.get(candidate.symbol, 0.50)
            is_high_btc_corr = corr > 0.70

            # Control de concentración: no exceder cupo de correlación alta con BTC
            if is_high_btc_corr and btc_correlated_count >= max_btc_slots:
                continue

            if is_high_btc_corr:
                btc_correlated_count += 1

            p_win = candidate.p_positive if candidate.direction == "largo" else candidate.p_negative
            plan = candidate_plans.get((candidate.symbol, candidate.style))
            if plan is None:
                plan = candidate_plans.get(candidate.symbol)

            signal = BudgetedSignal(
                rank=len(selected) + 1,
                symbol=candidate.symbol,
                style=candidate.style,
                direction=candidate.direction,
                expected_net_R=candidate.expected_net_R,
                p_win=p_win,
                correlation_with_btc=round(corr, 3),
                plan=plan,
            )
            selected.append(signal)

        return selected
