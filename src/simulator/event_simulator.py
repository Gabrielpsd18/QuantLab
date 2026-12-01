"""Motor de simulación por eventos para Binance USDT-M Futures (V3).

Implementa:
- Simulación reactiva orientada a eventos (E1 a E4)
- Manejo de cinco estilos: Táctico (1H/15m), Swing corto (4H/1H),
  posicional (1D/4H), 3D/4H y semanal/4H.
- Acarreo y devengo de funding rate real en horas de liquidación (00:00, 08:00, 16:00 UTC)
- Resolución cronológica de ambigüedad intravela mediante barras de temporalidad inferior
- Registro de contrafactuales, R bruto, R neto, MAE, MFE y distancias a liquidación
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from .cost_model import FuturesExecutionCosts
from .returns import gross_return


@dataclass
class EventEpisodeOutcome:
    """Resultado final estructurado de un episodio simulado por eventos."""

    episode_id: str
    symbol: str
    expert_name: str
    style: str
    direction: str
    decision_date: pd.Timestamp
    entry_date: Optional[pd.Timestamp]
    exit_date: Optional[pd.Timestamp]
    outcome_status: str              # "resolved", "censored", "filtered", "not_executable", "liquidated"
    close_reason: str                # "objetivo", "stop", "tiempo", "stop_intravela", "objetivo_intravela", etc.
    entry_price: Optional[float]
    exit_price: Optional[float]
    stop_price: Optional[float]
    target_price: Optional[float]
    liquidation_price: Optional[float]
    leverage: float
    duration_hours: Optional[float]
    funding_payments_count: int
    funding_accumulated_pct: float
    gross_return: Optional[float]
    net_return: Optional[float]
    episode_return_R_gross: Optional[float]
    episode_return_R_net: Optional[float]
    MAE_R: Optional[float]
    MFE_R: Optional[float]
    total_cost_pct: float
    cost_in_R: Optional[float]
    filter_passed: bool
    rejection_reason: Optional[str]
    revisions: List[Dict[str, Any]] = field(default_factory=list)
    funding_estimated_count: int = 0


class EventEpisodeSimulator:
    """Simulador reactivo de eventos para QuantLab ML V3."""

    def __init__(self, costs: Optional[FuturesExecutionCosts] = None):
        self.costs = costs or FuturesExecutionCosts()

    @staticmethod
    def generate_episode_id(symbol: str, expert: str, style: str, decision_date: Any) -> str:
        date_str = str(pd.Timestamp(decision_date).isoformat())
        identity = f"{symbol}|{expert}|{style}|{date_str}"
        return sha256(identity.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def _is_funding_timestamp(dt: pd.Timestamp) -> bool:
        """Determina si un timestamp UTC corresponde a una hora de corte de funding (00, 08, 16 UTC)."""
        return dt.hour in (0, 8, 16) and dt.minute == 0

    def resolve_intracandle(
        self,
        candle: pd.Series | Dict[str, Any],
        stop_price: float,
        target_price: float,
        is_long: bool,
        sub_bars: Optional[pd.DataFrame] = None,
    ) -> Tuple[float, str]:
        """Resuelve el orden cronológico cuando una vela toca stop y objetivo simultáneamente.
        
        Si hay sub_bars (temporalidad inferior), las recorre en orden cronológico.
        Si no hay sub_bars, aplica el criterio conservador (caso peor = stop).
        """
        if sub_bars is not None and not sub_bars.empty:
            for _, sub_candle in sub_bars.iterrows():
                sub_low = float(sub_candle["low"])
                sub_high = float(sub_candle["high"])

                sub_stop_hit = sub_low <= stop_price if is_long else sub_high >= stop_price
                sub_target_hit = sub_high >= target_price if is_long else sub_low <= target_price

                if sub_stop_hit and not sub_target_hit:
                    return stop_price, "stop_intravela_resuelto"
                elif sub_target_hit and not sub_stop_hit:
                    return target_price, "objetivo_intravela_resuelto"
                elif sub_stop_hit and sub_target_hit:
                    # En la sub-vela también coinciden: stop por criterio conservador
                    return stop_price, "stop_subvela_caso_peor"

        # Criterio conservador por defecto
        return stop_price, "stop_caso_peor"

    def simulate_plan(
        self,
        symbol: str,
        expert_name: str,
        style: str,
        direction: str,
        decision_date: pd.Timestamp,
        entry_price_expected: float,
        stop_fraction: float,
        target_fraction: float,
        horizon_hours: float,
        management_bars: pd.DataFrame,
        lower_timeframe_bars: Optional[pd.DataFrame] = None,
        funding_history: Optional[pd.DataFrame] = None,
        leverage: float = 3.0,
        p_win_calibrated: float = 0.50,
        entry_is_maker: bool = True,
        apply_filter: bool = True,
        funding_rates_by_timestamp: Optional[Dict[pd.Timestamp, float]] = None,
        prepared_candles: Optional[list] = None,
        management_interval: Optional[pd.Timedelta] = None,
    ) -> EventEpisodeOutcome:
        """Simula la ejecución completa de un plan condicional guiado por eventos E1–E4."""
        ep_id = self.generate_episode_id(symbol, expert_name, style, decision_date)
        is_long = direction.lower() in ("largo", "long")

        stop_price_plan = entry_price_expected * (1.0 - stop_fraction if is_long else 1.0 + stop_fraction)
        target_price_plan = entry_price_expected * (1.0 + target_fraction if is_long else 1.0 - target_fraction)

        # 1. Evaluación del filtro de ejecución (módulo 15 §5)
        filter_eval = self.costs.evaluate_filter(
            entry_price=entry_price_expected,
            stop_price=stop_price_plan,
            target_price=target_price_plan,
            direction=direction,
            p_win=p_win_calibrated,
            leverage=leverage,
            estimated_duration_hours=horizon_hours,
            entry_is_maker=entry_is_maker,
        )

        if apply_filter and not filter_eval["passed"]:
            return EventEpisodeOutcome(
                episode_id=ep_id,
                symbol=symbol,
                expert_name=expert_name,
                style=style,
                direction=direction,
                decision_date=decision_date,
                entry_date=None,
                exit_date=None,
                outcome_status="filtered",
                close_reason=filter_eval["rejection_reason"] or "filtrado",
                entry_price=None,
                exit_price=None,
                stop_price=stop_price_plan,
                target_price=target_price_plan,
                liquidation_price=filter_eval["details"].get("liquidation_price"),
                leverage=leverage,
                duration_hours=None,
                funding_payments_count=0,
                funding_accumulated_pct=0.0,
                gross_return=None,
                net_return=None,
                episode_return_R_gross=None,
                episode_return_R_net=None,
                MAE_R=None,
                MFE_R=None,
                total_cost_pct=0.0,
                cost_in_R=None,
                filter_passed=False,
                rejection_reason=filter_eval["rejection_reason"],
            )

        has_bars = bool(prepared_candles) if prepared_candles is not None else not management_bars.empty
        if not has_bars:
            return EventEpisodeOutcome(
                episode_id=ep_id,
                symbol=symbol,
                expert_name=expert_name,
                style=style,
                direction=direction,
                decision_date=decision_date,
                entry_date=None,
                exit_date=None,
                outcome_status="censored",
                close_reason="sin_datos_de_gestion",
                entry_price=None,
                exit_price=None,
                stop_price=stop_price_plan,
                target_price=target_price_plan,
                liquidation_price=None,
                leverage=leverage,
                duration_hours=None,
                funding_payments_count=0,
                funding_accumulated_pct=0.0,
                gross_return=None,
                net_return=None,
                episode_return_R_gross=None,
                episode_return_R_net=None,
                MAE_R=None,
                MFE_R=None,
                total_cost_pct=0.0,
                cost_in_R=None,
                filter_passed=True,
                rejection_reason=None,
            )

        # 2. Entrada: primera vela de gestión (apertura siguiente)
        candles = prepared_candles
        if candles is None:
            dated = management_bars if "date" in management_bars else management_bars.assign(date=management_bars.index)
            candles = list(dated[["date","open","high","low","close"]].itertuples(index=False,name=None))
        entry_date, entry_price = pd.Timestamp(candles[0][0]), float(candles[0][1])

        # Recalcular niveles exactos según precio de entrada real observado
        stop_price = entry_price * (1.0 - stop_fraction if is_long else 1.0 + stop_fraction)
        target_price = entry_price * (1.0 + target_fraction if is_long else 1.0 - target_fraction)
        liq_price = self.costs.liquidation_price(entry_price, leverage, direction)

        max_adverse_return = 0.0
        max_favorable_return = 0.0
        exit_price: Optional[float] = None
        exit_date = entry_date
        close_reason = "tiempo"
        estimated_count = 0
        funding_payments = 0
        funding_accumulated = 0.0
        exit_is_maker = False

        horizon_deadline = entry_date + pd.Timedelta(hours=horizon_hours)

        # Pre-procesar funding si existe DataFrame
        funding_lookup = funding_rates_by_timestamp
        if funding_lookup is None:
            funding_lookup = {}
        if funding_rates_by_timestamp is None and funding_history is not None and not funding_history.empty:
            if "date" in funding_history.columns and "funding_rate" in funding_history.columns:
                funding_dates = pd.to_datetime(funding_history["date"], utc=True)
                funding_rates = pd.to_numeric(funding_history["funding_rate"], errors="raise")
                funding_lookup = dict(zip(funding_dates, funding_rates))
        if management_interval is not None:
            management_delta = management_interval
        elif "date" in management_bars.columns:
            management_dates = pd.to_datetime(management_bars["date"], utc=True)
            management_delta = management_dates.diff().dropna().median()
        else:
            management_delta = pd.Timedelta(hours=1)
        if pd.isna(management_delta) or management_delta <= pd.Timedelta(0):
            raise ValueError("No se pudo determinar el intervalo de las velas de gestión.")
        lower_dates = (
            pd.DatetimeIndex(lower_timeframe_bars.index)
            if lower_timeframe_bars is not None
            else None
        )

        # 3. Bucle reactivo de eventos sobre las barras de gestión
        previous_date = None
        interior_hours = range(1, int(management_delta / pd.Timedelta(hours=1)))
        for c_date, c_open, c_high, c_low, c_close in candles:
            c_date = pd.Timestamp(c_date)
            if previous_date is not None and c_date - previous_date != management_delta:
                exit_price, exit_date, close_reason = previous_close, previous_date, "censurado_hueco"
                break
            if previous_date is not None:
                for hour in interior_hours:
                    rate = funding_lookup.get(previous_date + pd.Timedelta(hours=hour))
                    if rate is not None:
                        funding_payments += 1
                        funding_accumulated += rate if is_long else -rate
            previous_date, previous_close = c_date, c_close
            if c_date >= horizon_deadline:
                exit_price, exit_date, close_reason = c_open, c_date, "tiempo"
                if c_date in funding_lookup or self._is_funding_timestamp(c_date):
                    funding_payments += 1
                    estimated_count += int(c_date not in funding_lookup)
                    funding_accumulated += funding_lookup.get(c_date, .0001) * (1 if is_long else -1)
                break
            # A. Control de liquidación por margen (desastre)
            is_liquidated = (c_low <= liq_price) if is_long else (c_high >= liq_price)
            if is_liquidated:
                exit_price = liq_price
                exit_date = c_date
                close_reason = "liquidacion_margen"
                break

            # B. Devengo de funding si la vela cruza horario de liquidación (00, 08, 16 UTC)
            if c_date in funding_lookup or self._is_funding_timestamp(c_date):
                funding_payments += 1
                funding_date = c_date
                estimated_count += int(c_date not in funding_lookup)
                rate = funding_lookup.get(funding_date, 0.0001)  # 0.01% base si no está en histórico
                # Para largos: tasa positiva es costo; para cortos: tasa positiva es ingreso
                funding_accumulated += (rate if is_long else -rate)

            # C. E2: Toque de nivel de invalidación o toma de beneficios
            if is_long:
                stop_gap = c_open <= stop_price
                target_gap = c_open >= target_price
                stop_hit = c_low <= stop_price
                target_hit = c_high >= target_price
            else:
                stop_gap = c_open >= stop_price
                target_gap = c_open <= target_price
                stop_hit = c_high >= stop_price
                target_hit = c_low <= target_price

            if stop_gap:
                exit_price, close_reason = c_open, "stop_gap"
                exit_date = c_date
                gap_return = gross_return(entry_price, c_open, direction)
                max_adverse_return = min(max_adverse_return, gap_return)
            elif target_gap:
                exit_price, close_reason = c_open, "objetivo_gap"
                exit_date = c_date
                exit_is_maker = True
                gap_return = gross_return(entry_price, c_open, direction)
                max_favorable_return = max(max_favorable_return, gap_return)
            elif stop_hit and target_hit:
                # Ambigüedad intravela: resolver con barra inferior
                sub_slice = None
                if lower_timeframe_bars is not None and lower_dates is not None:
                    next_c_date = c_date + management_delta
                    lower_start = lower_dates.searchsorted(c_date, side="left")
                    lower_end = lower_dates.searchsorted(next_c_date, side="left")
                    sub_slice = lower_timeframe_bars.iloc[lower_start:lower_end]
                exit_price, close_reason = self.resolve_intracandle(
                    {}, stop_price, target_price, is_long, sub_slice
                )
                exit_date = c_date
            elif stop_hit:
                exit_price, close_reason = stop_price, "stop"
                exit_date = c_date
            elif target_hit:
                exit_price, close_reason = target_price, "objetivo"
                exit_date = c_date
                exit_is_maker = True

            # No incorporar high/low posteriores a una salida por apertura (gap).
            if close_reason not in ("stop_gap", "objetivo_gap"):
                fav_price = c_high if is_long else c_low
                adv_price = c_low if is_long else c_high
                max_favorable_return = max(max_favorable_return, gross_return(entry_price, fav_price, direction))
                max_adverse_return = min(max_adverse_return, gross_return(entry_price, adv_price, direction))

            if exit_price is not None:
                break

        if exit_price is None:
            exit_price = float(candles[-1][4])
            exit_date = pd.Timestamp(candles[-1][0])
            close_reason = "censurado_fin_datos"

        duration_hours = max(0.25, (exit_date - entry_date).total_seconds() / 3600.0)

        # 4. Cálculo final de costos y retornos en R
        fixed_cost = self.costs.round_trip_fixed_cost(entry_is_maker=entry_is_maker, exit_is_maker=exit_is_maker)
        total_cost_pct = fixed_cost + funding_accumulated

        ret_gross = gross_return(entry_price, exit_price, direction)
        ret_net = ret_gross - total_cost_pct

        r_gross = ret_gross / stop_fraction
        cost_in_R = total_cost_pct / stop_fraction
        r_net = r_gross - cost_in_R

        mae_r = max_adverse_return / stop_fraction
        mfe_r = max_favorable_return / stop_fraction

        outcome_status = "resolved" if close_reason in ("objetivo", "stop", "stop_gap", "objetivo_gap", "stop_intravela_resuelto", "objetivo_intravela_resuelto", "stop_caso_peor", "stop_subvela_caso_peor", "tiempo") else "censored"
        if close_reason == "liquidacion_margen":
            outcome_status = "liquidated"

        return EventEpisodeOutcome(
            episode_id=ep_id,
            symbol=symbol,
            expert_name=expert_name,
            style=style,
            direction=direction,
            decision_date=decision_date,
            entry_date=entry_date,
            exit_date=exit_date,
            outcome_status=outcome_status,
            close_reason=close_reason,
            entry_price=entry_price,
            exit_price=exit_price,
            stop_price=stop_price,
            target_price=target_price,
            liquidation_price=liq_price,
            leverage=leverage,
            duration_hours=duration_hours,
            funding_payments_count=funding_payments,
            funding_estimated_count=estimated_count,
            funding_accumulated_pct=funding_accumulated,
            gross_return=ret_gross,
            net_return=ret_net,
            episode_return_R_gross=r_gross,
            episode_return_R_net=r_net,
            MAE_R=mae_r,
            MFE_R=mfe_r,
            total_cost_pct=total_cost_pct,
            cost_in_R=cost_in_R,
            filter_passed=True,
            rejection_reason=None,
        )
