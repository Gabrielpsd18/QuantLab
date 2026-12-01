"""Motor de Backtesting Realista y Validación Walk-Forward V3 (Módulos 08 y 09).

Orquesta el ciclo de vida completo de QuantLab ML V3 en tiempo continuo:
1. Contexto de Escenario y Régimen HMM (MarketRegimeDetector).
2. Especialistas y Combinador Online Nivel 0 (FixedShare/Hedge).
3. Matriz de Competencia Jerárquica y Arbitraje Multicapa (ArbitrationV3Engine).
4. Pronóstico Probabilístico y Filtro de Ejecución (ForecastEngineV3).
5. Dimensionamiento de Cartera y Margen Aislado (PortfolioRiskManager).
6. Simulación Basada en Eventos E1-E4 con Tasas de Funding Reales.
7. Generación del Reporte Formal V3 en Cuatro Dimensiones (Predicción, Calibración, Escenarios, Trading).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.scenario_engine.hmm_regime import MarketRegimeDetector
from src.meta_model.level0_online import FixedShareCombiner
from src.meta_model.level1_shrinkage import HierarchicalCompetenceMatrix
from src.meta_model.arbitration_v3 import ArbitrationV3Engine, ArbitrationV3Decision
from src.forecasting.forecast_engine_v3 import ForecastEngineV3
from src.risk.portfolio_risk_manager import PortfolioRiskManager
from src.simulator.cost_model import FuturesExecutionCosts
from src.simulator.event_simulator import EventEpisodeSimulator
from src.simulator.returns import market_return
from src.simulator.cusum import compute_concurrency_and_uniqueness
from .metrics_v3 import build_v3_evaluation_report, V3EvaluationReport

logger = logging.getLogger(__name__)


@dataclass
class BacktestRunResult:
    """Resultado consolidado de una corrida de backtest walk-forward."""

    total_episodes: int
    trades_executed: int
    abstained_episodes: int
    win_rate_pct: float
    total_net_pnl_usd: float
    final_capital_usd: float
    mean_realized_R: float
    total_funding_paid_usd: float
    evaluation_report: V3EvaluationReport
    closed_trades_df: pd.DataFrame


class V3WalkForwardBacktester:
    """Simulador walk-forward integral para validación cuantitativa V3."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        risk_per_trade_pct: float = 0.01,
        style: str = "tactico",
        n_trials_evaluated: int = 5,
        random_state: int = 42,
    ):
        self.initial_capital = initial_capital
        self.risk_per_trade_pct = risk_per_trade_pct
        self.style = style.lower().strip()
        self.n_trials = n_trials_evaluated
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

        self.costs = FuturesExecutionCosts()
        self.risk_manager = PortfolioRiskManager(
            initial_capital=self.initial_capital,
            risk_per_trade_pct=self.risk_per_trade_pct,
        )
        self.regime_detector = MarketRegimeDetector()
        self.arbitration_engine = ArbitrationV3Engine()
        self.forecast_engine = ForecastEngineV3(costs=self.costs)
        self.event_simulator = EventEpisodeSimulator(costs=self.costs)

    def run_backtest(
        self,
        features_df: pd.DataFrame,
        funding_dict: Optional[Dict[str, pd.DataFrame]] = None,
        max_bars_per_symbol: Optional[int] = None,
    ) -> BacktestRunResult:
        """Ejecuta la simulación cronológica sobre el dataset de características multiescala."""
        if features_df.empty:
            raise ValueError("El DataFrame de características no puede estar vacío.")

        df = features_df.copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        # Limpiar filas de calentamiento inicial
        subset_cols = [c for c in ["dist_to_sma_50", "adx_14", "rsi_14"] if c in df.columns]
        if subset_cols:
            df = df.dropna(subset=subset_cols)
        df = df.sort_values("date").reset_index(drop=True)

        symbols = sorted(df["symbol"].unique())
        primary_symbol = "BTCUSDT" if "BTCUSDT" in symbols else symbols[0]
        primary_series = df[df["symbol"] == primary_symbol].sort_values("date").reset_index(drop=True)

        # 1. Ajustar detector de regímenes HMM sobre activo principal
        returns_ref = primary_series["close"].astype(float).pct_change().fillna(0.0).values
        vol_ref = pd.Series(returns_ref).rolling(14, min_periods=1).std().fillna(0.01).values
        self.regime_detector.fit(returns_ref, vol_ref)

        # 2. Inicializar matriz de competencia previa
        competence = HierarchicalCompetenceMatrix()

        # Almacenamiento de resultados
        y_true_dir: List[int] = []
        y_prob_dir: List[float] = []
        y_true_returns: List[float] = []
        p10_preds: List[float] = []
        p50_preds: List[float] = []
        p90_preds: List[float] = []
        realized_R_list: List[float] = []
        pnl_series: List[float] = []
        total_episodes_count = 0
        abstained_count = 0
        trade_id_seq = 0

        # Iterar cronológicamente por bloques temporales
        grouped_by_time = df.groupby("date")
        btc_correlations: Dict[str, float] = {s: 0.65 for s in symbols}
        btc_correlations["BTCUSDT"] = 1.00

        horizon_hours_map = {
            "tactico": 12.0, "swing_corto": 72.0, "posicional": 240.0,
            "swing_3d": 72.0, "swing_7d": 168.0,
        }
        horizon_h = horizon_hours_map.get(self.style, 12.0)

        for date_val, group in grouped_by_time:
            # Estado de régimen de mercado actual
            curr_vol = float(vol_ref[-1]) if len(vol_ref) > 0 else 0.01
            current_regime_info = self.regime_detector.predict_context(returns_ref[-30:], curr_vol)
            regime_label = current_regime_info.regime_label
            vol_pct = current_regime_info.volatility_percentile
            vol_class = "alta" if vol_pct > 0.80 else ("baja" if vol_pct < 0.20 else "normal")

            for _, row in group.iterrows():
                sym = row["symbol"]
                close_p = float(row["close"])
                atr_rel = float(row.get("atr_relative", row.get("atr_14", 0.02)))
                atr_val = atr_rel * close_p if atr_rel < 1.0 else atr_rel
                funding_val = float(row.get("funding_rate_last", 0.00010))

                total_episodes_count += 1

                # Generar señales de especialistas usando features cuantitativas
                rsi_val = float(row.get("rsi_14", 50.0))
                adx_val = float(row.get("adx_14", 25.0))
                dist_20 = float(row.get("dist_to_sma_20", 0.0))
                dist_50 = float(row.get("dist_to_sma_50", 0.0))

                # Señal Trend
                t_dir = "largo" if dist_20 > dist_50 else "corto"
                t_conf = np.clip(0.50 + (adx_val / 100.0) * 0.35, 0.45, 0.85)

                # Señal Momentum
                m_dir = "largo" if rsi_val > 52 else ("corto" if rsi_val < 48 else "neutral")
                m_conf = np.clip(0.50 + abs(rsi_val - 50.0) / 50.0 * 0.40, 0.45, 0.85)

                # Señal Breakout
                b_dir = "largo" if dist_20 > 0 else "corto"
                b_conf = 0.60 if adx_val > 25.0 else 0.50

                expert_outputs = [
                    {
                        "expert_name": "Trend",
                        "direccion": t_dir,
                        "probabilidad": float(t_conf),
                        "aplicabilidad": 0.80,
                        "score_aplicabilidad": 0.80,
                        "estado": "disparado",
                        "plan": {"R": 2.0, "distancia_stop": 0.02},
                    },
                    {
                        "expert_name": "Momentum",
                        "direccion": m_dir,
                        "probabilidad": float(m_conf),
                        "aplicabilidad": 0.70,
                        "score_aplicabilidad": 0.70,
                        "estado": "disparado" if m_dir in ("largo", "corto") else "fuera_de_alcance",
                        "plan": {"R": 2.0, "distancia_stop": 0.02},
                    },
                    {
                        "expert_name": "Breakout",
                        "direccion": b_dir,
                        "probabilidad": float(b_conf),
                        "aplicabilidad": 0.65,
                        "score_aplicabilidad": 0.65,
                        "estado": "disparado",
                        "plan": {"R": 2.0, "distancia_stop": 0.02},
                    },
                ]
                weights = {"Trend": 0.40, "Momentum": 0.35, "Breakout": 0.25}

                # Arbitraje V3
                arbitration = self.arbitration_engine.arbitrate(
                    symbol=sym,
                    expert_outputs=expert_outputs,
                    weights_by_expert=weights,
                    is_ood=False,
                    regime_label=regime_label,
                )

                if arbitration.is_abstention or arbitration.chosen_direction is None:
                    abstained_count += 1
                    continue

                # Pronóstico probabilístico
                vol_sigma = atr_val / close_p
                forecast = self.forecast_engine.generate_forecast(
                    symbol=sym,
                    style=self.style,
                    horizon_hours=horizon_h,
                    arbitration=arbitration,
                    volatility_sigma=vol_sigma,
                )

                if not forecast.is_actionable or not forecast.direction:
                    abstained_count += 1
                    continue

                # Plan de operación
                stop_dist = max(0.015, atr_val * 1.5 / close_p)
                stop_price = close_p * (1.0 - stop_dist) if forecast.direction == "largo" else close_p * (1.0 + stop_dist)
                target_dist = stop_dist * 2.0
                target_price = close_p * (1.0 + target_dist) if forecast.direction == "largo" else close_p * (1.0 - target_dist)

                # Dimensionamiento y filtro de riesgo de cartera
                risk_spec = self.risk_manager.evaluate_and_size_position(
                    symbol=sym,
                    direction=forecast.direction,
                    style=self.style,
                    entry_price=close_p,
                    stop_price=stop_price,
                    target_price=target_price,
                    btc_correlation=btc_correlations.get(sym, 0.65),
                    estimated_horizon_hours=horizon_h,
                    funding_rate_last=funding_val,
                )

                if not risk_spec.is_admissible:
                    abstained_count += 1
                    continue

                # Abrir posición en gestor
                trade_id_seq += 1
                pos_id = f"POS_{sym}_{trade_id_seq}"
                self.risk_manager.open_position(pos_id, risk_spec, date_val)

                # Replay determinista sobre velas disponibles, sin muestreo aleatorio.
                symbol_bars = df[df["symbol"] == sym].sort_values("date")
                management_bars = symbol_bars[
                    (symbol_bars["date"] >= date_val)
                    & (symbol_bars["date"] <= date_val + pd.Timedelta(hours=horizon_h))
                ][["date", "open", "high", "low", "close"]].copy()
                outcome = self.event_simulator.simulate_plan(
                    symbol=sym,
                    expert_name=arbitration.dominant_expert or "Trend",
                    style=self.style,
                    direction=forecast.direction,
                    decision_date=date_val,
                    entry_price_expected=close_p,
                    stop_fraction=stop_dist,
                    target_fraction=target_dist,
                    horizon_hours=horizon_h,
                    management_bars=management_bars,
                    funding_history=None,
                    leverage=risk_spec.leverage,
                    p_win_calibrated=forecast.p_positive if forecast.direction == "largo" else forecast.p_negative,
                    entry_is_maker=True,
                    apply_filter=True,
                )

                if outcome.outcome_status in ("filtered", "not_executable"):
                    abstained_count += 1
                    self.risk_manager.open_positions.pop(pos_id, None)
                    continue

                if outcome.exit_price is None or outcome.exit_date is None:
                    self.risk_manager.open_positions.pop(pos_id, None)
                    abstained_count += 1
                    continue

                fixed_cost_pct = self.costs.round_trip_fixed_cost(
                    entry_is_maker=True,
                    exit_is_maker=(outcome.close_reason not in ("stop", "stop_gap", "stop_intravela_resuelto", "stop_caso_peor")),
                )
                fee_cost = risk_spec.notional_usd * fixed_cost_pct
                if outcome.funding_payments_count:
                    funding_rate = abs(outcome.funding_accumulated_pct) / outcome.funding_payments_count
                    for _ in range(outcome.funding_payments_count):
                        self.risk_manager.update_position_funding(pos_id, funding_rate)

                trade_record = self.risk_manager.close_position(
                    position_id=pos_id,
                    exit_price=outcome.exit_price,
                    exit_date=outcome.exit_date,
                    exit_reason=outcome.close_reason,
                    fee_cost_usd=fee_cost,
                )

                if trade_record:
                    net_pnl = trade_record["net_pnl_usd"]
                    realized_r = trade_record["realized_R"]
                    pnl_series.append(net_pnl)
                    realized_R_list.append(realized_r)

                    # Datos para reporte de predicción y calibración
                    prob_win = forecast.p_positive if forecast.direction == "largo" else forecast.p_negative
                    outcome_is_win = (outcome.episode_return_R_net or 0.0) > 0
                    y_true_dir.append(1 if outcome_is_win else 0)
                    y_prob_dir.append(prob_win)
                    realized_ret_pct = (
                        market_return(outcome.entry_price, outcome.exit_price)
                        if outcome.entry_price is not None and outcome.exit_price is not None
                        else 0.0
                    )
                    y_true_returns.append(realized_ret_pct)
                    p10_preds.append(forecast.quantiles["p10"])
                    p50_preds.append(forecast.quantiles["p50"])
                    p90_preds.append(forecast.quantiles["p90"])

        df_closed = pd.DataFrame(self.risk_manager.closed_positions)
        uniqueness_weights = np.zeros(len(df_closed), dtype=float)
        if not df_closed.empty:
            for _, symbol_trades in df_closed.groupby("symbol", sort=False):
                intervals = list(zip(symbol_trades["entry_date"], symbol_trades["exit_date"]))
                scores, _ = compute_concurrency_and_uniqueness(intervals)
                uniqueness_weights[symbol_trades.index.to_numpy()] = scores

        # 3. Compilar métricas formales en cuatro dimensiones
        total_funding_paid = sum(t["accrued_funding_usd"] for t in self.risk_manager.closed_positions)
        eval_report = build_v3_evaluation_report(
            y_true_dir=y_true_dir,
            y_prob_dir=y_prob_dir,
            y_true_returns=y_true_returns,
            p10_preds=p10_preds,
            p50_preds=p50_preds,
            p90_preds=p90_preds,
            closed_positions_pnl=pnl_series,
            realized_R_list=realized_R_list,
            funding_accrued_total=total_funding_paid,
            sample_uniqueness_weights=uniqueness_weights.tolist(),
            n_time_blocks=6,
            initial_capital=self.initial_capital,
            n_trials=self.n_trials,
        )

        win_rate = (len(df_closed[df_closed["net_pnl_usd"] > 0]) / len(df_closed) * 100.0) if not df_closed.empty else 0.0

        return BacktestRunResult(
            total_episodes=total_episodes_count,
            trades_executed=len(df_closed),
            abstained_episodes=abstained_count,
            win_rate_pct=round(win_rate, 2),
            total_net_pnl_usd=round(float(np.sum(pnl_series)), 2),
            final_capital_usd=round(self.risk_manager.capital, 2),
            mean_realized_R=eval_report.trading_metrics.get("mean_realized_R", 0.0),
            total_funding_paid_usd=round(total_funding_paid, 2),
            evaluation_report=eval_report,
            closed_trades_df=df_closed,
        )


_V3WalkForwardBacktesterBase = V3WalkForwardBacktester


class V3WalkForwardBacktester(_V3WalkForwardBacktesterBase):
    """Causal walk-forward backtest with concurrent positions and weekly budgeting."""

    def run_backtest(
        self,
        features_df: pd.DataFrame,
        funding_dict: Optional[Dict[str, pd.DataFrame]] = None,
        max_bars_per_symbol: Optional[int] = None,
        regime_fit_df: Optional[pd.DataFrame] = None,
        n_time_blocks: int = 1,
    ) -> BacktestRunResult:
        if features_df.empty:
            raise ValueError("El DataFrame de características no puede estar vacío.")

        df = features_df.copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        required = {"date", "symbol", "open", "high", "low", "close"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")
        if df.duplicated(["symbol", "date"]).any():
            raise ValueError("El dataset contiene más de una fila por símbolo y timestamp.")
        warmup_cols = [name for name in ("dist_to_sma_50", "adx_14", "rsi_14") if name in df]
        if warmup_cols:
            df = df.dropna(subset=warmup_cols)
        df = df.sort_values("date").reset_index(drop=True)
        if df.empty:
            raise ValueError("No quedan filas válidas tras limpiar el calentamiento.")

        if regime_fit_df is None:
            dates = pd.DatetimeIndex(df["date"].drop_duplicates().sort_values())
            if len(dates) < 51:
                raise ValueError("Se requieren 51 timestamps para calibrar el HMM y evaluar después.")
            warmup_dates = dates[:50]
            regime_fit_df = df[df["date"].isin(warmup_dates)].copy()
            df = df[~df["date"].isin(warmup_dates)].copy()
        else:
            regime_fit_df = regime_fit_df.copy()
            regime_fit_df["date"] = pd.to_datetime(regime_fit_df["date"], utc=True)
        if df.empty:
            raise ValueError("No hay datos de evaluación después del periodo de calibración.")

        fit_symbols = set(regime_fit_df["symbol"].astype(str))
        primary_symbol = "BTCUSDT" if "BTCUSDT" in fit_symbols else sorted(fit_symbols)[0]
        fit_primary = regime_fit_df[regime_fit_df["symbol"].astype(str) == primary_symbol].sort_values("date")
        fit_returns = fit_primary["close"].astype(float).pct_change().fillna(0.0)
        fit_vol = fit_returns.rolling(14, min_periods=2).std().fillna(0.01)
        self.regime_detector.fit(fit_returns.to_numpy(), fit_vol.to_numpy())

        history = pd.concat([regime_fit_df, df], ignore_index=True)
        history = history.sort_values("date").drop_duplicates(["symbol", "date"], keep="last")
        close_matrix = history.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
        returns_matrix = close_matrix.pct_change(fill_method=None)
        symbol_frames = {
            str(symbol): frame.sort_values("date").reset_index(drop=True)
            for symbol, frame in df.groupby("symbol", sort=False)
        }
        symbol_dates = {
            symbol: pd.DatetimeIndex(frame["date"])
            for symbol, frame in symbol_frames.items()
        }
        timeframe_deltas: Dict[str, pd.Timedelta] = {}
        for symbol, frame in history.groupby("symbol", sort=False):
            deltas = frame["date"].drop_duplicates().sort_values().diff().dropna()
            if not deltas.empty:
                timeframe_deltas[str(symbol)] = deltas.median()

        y_true: List[int] = []
        y_prob: List[float] = []
        y_returns: List[float] = []
        p10: List[float] = []
        p50: List[float] = []
        p90: List[float] = []
        pnl_values: List[float] = []
        realized_r: List[float] = []
        pnl_dates: List[pd.Timestamp] = []
        total_candidates = 0
        abstained = 0
        position_sequence = 0
        weekly_entries = 0
        current_week: Optional[Tuple[int, int]] = None
        initial_budget = self.forecast_engine.top_n
        pending: Dict[str, Dict[str, Any]] = {}
        horizon_hours = {
            "tactico": 12.0, "swing_corto": 72.0, "posicional": 240.0,
            "swing_3d": 72.0, "swing_7d": 168.0,
        }.get(self.style, 12.0)

        def finish_position(position_id: str) -> None:
            item = pending.pop(position_id)
            outcome = item["outcome"]
            if outcome.funding_payments_count:
                position_sign = 1.0 if outcome.direction == "largo" else -1.0
                avg_funding_rate = (
                    outcome.funding_accumulated_pct
                    * position_sign
                    / outcome.funding_payments_count
                )
                for _ in range(outcome.funding_payments_count):
                    self.risk_manager.update_position_funding(position_id, avg_funding_rate)

            maker_exits = {"objetivo", "objetivo_gap", "objetivo_intravela_resuelto"}
            exit_is_maker = outcome.close_reason in maker_exits
            fee = item["notional"] * self.costs.round_trip_fixed_cost(
                entry_is_maker=True, exit_is_maker=exit_is_maker
            )
            trade = self.risk_manager.close_position(
                position_id=position_id,
                exit_price=outcome.exit_price,
                exit_date=outcome.exit_date,
                exit_reason=outcome.close_reason,
                fee_cost_usd=fee,
            )
            if trade is None:
                raise RuntimeError(f"No se pudo cerrar la posición {position_id}")
            pnl_values.append(trade["net_pnl_usd"])
            realized_r.append(trade["realized_R"])
            pnl_dates.append(pd.Timestamp(trade["exit_date"]))
            y_true.append(int(trade["net_pnl_usd"] > 0.0))
            y_prob.append(item["p_win"])
            if outcome.entry_price is None or outcome.exit_price is None:
                raise RuntimeError(f"La posición {position_id} no tiene precios de ejecución")
            y_returns.append(market_return(outcome.entry_price, outcome.exit_price))
            y10, y50, y90 = item["forecast"].quantiles["p10"], item["forecast"].quantiles["p50"], item["forecast"].quantiles["p90"]
            p10.append(y10)
            p50.append(y50)
            p90.append(y90)

        def settle_due(at_time: pd.Timestamp) -> None:
            due = sorted(
                (pid for pid, item in pending.items() if item["outcome"].exit_date <= at_time),
                key=lambda pid: pending[pid]["outcome"].exit_date,
            )
            for pid in due:
                finish_position(pid)

        for date_value, group in df.groupby("date", sort=True):
            date_value = pd.Timestamp(date_value)
            settle_due(date_value)
            prices_now = {str(row["symbol"]): float(row["close"]) for _, row in group.iterrows()}
            self.risk_manager.mark_to_market(prices_now)
            week = date_value.isocalendar()
            week_key = (int(week.year), int(week.week))
            if week_key != current_week:
                current_week, weekly_entries = week_key, 0

            if primary_symbol not in returns_matrix or date_value not in returns_matrix.index:
                raise ValueError(f"No hay retornos de referencia para {date_value}")
            market_returns = returns_matrix.loc[:date_value, primary_symbol].dropna().tail(30)
            if market_returns.empty:
                abstained += len(group)
                total_candidates += len(group)
                continue
            current_vol = float(market_returns.tail(14).std())
            if not np.isfinite(current_vol):
                current_vol = 0.01
            regime = self.regime_detector.predict_context(market_returns.to_numpy(), current_vol)

            historical_returns = returns_matrix.loc[:date_value].tail(30)
            correlations: Dict[str, float] = {}
            for symbol in symbol_frames:
                if symbol == primary_symbol:
                    correlations[symbol] = 1.0
                elif primary_symbol not in historical_returns or symbol not in historical_returns:
                    correlations[symbol] = 1.0
                else:
                    pair = historical_returns[[primary_symbol, symbol]].dropna()
                    if len(pair) < 10 or pair.std().min() <= 0:
                        correlations[symbol] = 1.0
                        continue
                    corr = pair[primary_symbol].corr(pair[symbol])
                    correlations[symbol] = float(corr) if np.isfinite(corr) else 1.0

            forecasts = []
            plans: Dict[str, Dict[str, float]] = {}
            candidates: Dict[str, Dict[str, Any]] = {}
            for _, row in group.iterrows():
                symbol = str(row["symbol"])
                total_candidates += 1
                close_price = float(row["close"])
                if not np.isfinite(close_price) or close_price <= 0:
                    raise ValueError(f"Precio inválido para {symbol} en {date_value}")
                atr = float(row.get("atr_relative", row.get("atr_14", 0.02)))
                atr = atr * close_price if atr < 1.0 else atr
                rsi = float(row.get("rsi_14", 50.0))
                adx = float(row.get("adx_14", 25.0))
                dist20 = float(row.get("dist_to_sma_20", 0.0))
                dist50 = float(row.get("dist_to_sma_50", 0.0))
                trend_direction = "largo" if dist20 > dist50 else "corto"
                momentum_direction = "largo" if rsi > 52 else ("corto" if rsi < 48 else "neutral")
                breakout_direction = "largo" if dist20 > 0 else "corto"
                expert_outputs = [
                    {
                        "expert_name": "Trend", "direccion": trend_direction,
                        "probabilidad": float(np.clip(0.50 + adx / 100.0 * 0.35, 0.45, 0.85)),
                        "aplicabilidad": 0.80, "score_aplicabilidad": 0.80,
                        "estado": "disparado", "plan": {"R": 2.0, "distancia_stop": 0.02},
                    },
                    {
                        "expert_name": "Momentum", "direccion": momentum_direction,
                        "probabilidad": float(np.clip(0.50 + abs(rsi - 50.0) / 50.0 * 0.40, 0.45, 0.85)),
                        "aplicabilidad": 0.70, "score_aplicabilidad": 0.70,
                        "estado": "disparado" if momentum_direction != "neutral" else "fuera_de_alcance",
                        "plan": {"R": 2.0, "distancia_stop": 0.02},
                    },
                    {
                        "expert_name": "Breakout", "direccion": breakout_direction,
                        "probabilidad": 0.60 if adx > 25.0 else 0.50,
                        "aplicabilidad": 0.65, "score_aplicabilidad": 0.65,
                        "estado": "disparado", "plan": {"R": 2.0, "distancia_stop": 0.02},
                    },
                ]
                arbitration = self.arbitration_engine.arbitrate(
                    symbol=symbol,
                    expert_outputs=expert_outputs,
                    weights_by_expert={"Trend": 0.40, "Momentum": 0.35, "Breakout": 0.25},
                    is_ood=False,
                    regime_label=regime.regime_label,
                )
                if arbitration.is_abstention or arbitration.chosen_direction is None:
                    abstained += 1
                    continue
                forecast = self.forecast_engine.generate_forecast(
                    symbol=symbol,
                    style=self.style,
                    horizon_hours=horizon_hours,
                    arbitration=arbitration,
                    volatility_sigma=atr / close_price,
                )
                if not forecast.is_actionable or not forecast.direction:
                    abstained += 1
                    continue

                symbol_bars = symbol_frames[symbol]
                dates_for_symbol = symbol_dates[symbol]
                start_index = dates_for_symbol.searchsorted(date_value, side="right")
                end_index = dates_for_symbol.searchsorted(
                    date_value + pd.Timedelta(hours=horizon_hours), side="right"
                )
                managed = symbol_bars.iloc[start_index:end_index][
                    ["date", "open", "high", "low", "close"]
                ].copy()
                if max_bars_per_symbol is not None:
                    managed = managed.head(max_bars_per_symbol)
                median_delta = timeframe_deltas.get(symbol)
                if median_delta is not None and len(managed) > 1:
                    gap_indices = np.flatnonzero((managed["date"].diff() > median_delta * 1.5).to_numpy())
                    if len(gap_indices):
                        managed = managed.iloc[:gap_indices[0]].copy()
                if managed.empty:
                    abstained += 1
                    continue

                stop_fraction = max(0.015, atr * 1.5 / close_price)
                entry_price = float(managed.iloc[0]["open"])
                target_fraction = 2.0 * stop_fraction
                stop_price = entry_price * (
                    1.0 - stop_fraction if forecast.direction == "largo" else 1.0 + stop_fraction
                )
                target_price = entry_price * (
                    1.0 + target_fraction if forecast.direction == "largo" else 1.0 - target_fraction
                )
                forecasts.append(forecast)
                plans[symbol] = {"stop_fraction": stop_fraction, "target_fraction": target_fraction}
                candidates[symbol] = {
                    "arbitration": arbitration, "forecast": forecast, "bars": managed,
                    "entry_price": entry_price, "stop_fraction": stop_fraction,
                    "target_fraction": target_fraction, "stop_price": stop_price,
                    "target_price": target_price,
                    "funding_rate": float(row.get("funding_rate_last", 0.00010)),
                    "correlation": correlations.get(symbol, 1.0),
                }

            slots = initial_budget - weekly_entries
            if slots <= 0 or not forecasts:
                abstained += len(forecasts)
                continue
            saved_budget = self.forecast_engine.top_n
            try:
                self.forecast_engine.top_n = slots
                selected = self.forecast_engine.select_budgeted_portfolio(
                    forecasts, plans, correlations
                )
            finally:
                self.forecast_engine.top_n = saved_budget
            abstained += len(forecasts) - len(selected)

            for signal in selected:
                symbol = signal.symbol
                candidate = candidates[symbol]
                forecast = candidate["forecast"]
                risk = self.risk_manager.evaluate_and_size_position(
                    symbol=symbol,
                    direction=forecast.direction,
                    style=self.style,
                    entry_price=candidate["entry_price"],
                    stop_price=candidate["stop_price"],
                    target_price=candidate["target_price"],
                    btc_correlation=candidate["correlation"],
                    estimated_horizon_hours=horizon_hours,
                    funding_rate_last=candidate["funding_rate"],
                )
                if not risk.is_admissible:
                    abstained += 1
                    continue
                position_sequence += 1
                position_id = f"POS_{symbol}_{position_sequence}"
                entry_date = pd.Timestamp(candidate["bars"].iloc[0]["date"])
                if not self.risk_manager.open_position(
                    position_id, risk, entry_date, btc_correlation=candidate["correlation"]
                ):
                    raise RuntimeError(f"No se pudo abrir la posición admitida {position_id}")
                outcome = self.event_simulator.simulate_plan(
                    symbol=symbol,
                    expert_name=candidate["arbitration"].dominant_expert or "Trend",
                    style=self.style,
                    direction=forecast.direction,
                    decision_date=date_value,
                    entry_price_expected=candidate["entry_price"],
                    stop_fraction=candidate["stop_fraction"],
                    target_fraction=candidate["target_fraction"],
                    horizon_hours=horizon_hours,
                    management_bars=candidate["bars"],
                    funding_history=(funding_dict or {}).get(symbol),
                    leverage=risk.leverage,
                    p_win_calibrated=signal.p_win,
                    entry_is_maker=True,
                    apply_filter=True,
                )
                if (
                    outcome.outcome_status in ("filtered", "not_executable")
                    or outcome.exit_date is None
                    or outcome.exit_price is None
                ):
                    self.risk_manager.open_positions.pop(position_id)
                    abstained += 1
                    continue
                pending[position_id] = {
                    "outcome": outcome,
                    "forecast": forecast,
                    "p_win": signal.p_win,
                    "notional": risk.notional_usd,
                }
                weekly_entries += 1

        for position_id in sorted(
            list(pending), key=lambda pid: pending[pid]["outcome"].exit_date
        ):
            finish_position(position_id)

        closed = pd.DataFrame(self.risk_manager.closed_positions)
        uniqueness = np.zeros(len(closed), dtype=float)
        if not closed.empty:
            for _, trades in closed.groupby("symbol", sort=False):
                intervals = list(zip(trades["entry_date"], trades["exit_date"]))
                scores, _ = compute_concurrency_and_uniqueness(intervals)
                uniqueness[trades.index.to_numpy()] = scores
        total_funding = float(closed["accrued_funding_usd"].sum()) if not closed.empty else 0.0
        report = build_v3_evaluation_report(
            y_true_dir=y_true,
            y_prob_dir=y_prob,
            y_true_returns=y_returns,
            p10_preds=p10,
            p50_preds=p50,
            p90_preds=p90,
            closed_positions_pnl=pnl_values,
            realized_R_list=realized_r,
            funding_accrued_total=total_funding,
            sample_uniqueness_weights=uniqueness.tolist(),
            n_time_blocks=n_time_blocks,
            initial_capital=self.initial_capital,
            n_trials=self.n_trials,
            closed_positions_dates=pnl_dates,
        )
        win_rate = float((closed["net_pnl_usd"] > 0).mean() * 100.0) if not closed.empty else 0.0
        return BacktestRunResult(
            total_episodes=total_candidates,
            trades_executed=len(closed),
            abstained_episodes=abstained,
            win_rate_pct=round(win_rate, 2),
            total_net_pnl_usd=round(float(closed["net_pnl_usd"].sum()), 2) if not closed.empty else 0.0,
            final_capital_usd=round(self.risk_manager.capital, 2),
            mean_realized_R=report.trading_metrics.get("mean_realized_R", 0.0),
            total_funding_paid_usd=round(total_funding, 2),
            evaluation_report=report,
            closed_trades_df=closed,
        )

    def run_cpcv_validation(
        self,
        features_df: pd.DataFrame,
        funding_dict: Optional[Dict[str, pd.DataFrame]] = None,
        n_blocks: int = 6,
        k_test_blocks: int = 2,
        purge_hours: Optional[int] = None,
        embargo_hours: Optional[int] = None,
    ) -> Dict[str, Any]:
        from .cpcv import CombinatorialPurgedCV

        df = features_df.copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        if df.duplicated(["symbol", "date"]).any():
            raise ValueError("El dataset contiene más de una fila por símbolo y timestamp.")
        df = df.sort_values("date").reset_index(drop=True)
        splitter = CombinatorialPurgedCV(
            n_blocks=n_blocks,
            k_test_blocks=k_test_blocks,
            style=self.style,
            purge_hours=purge_hours,
            embargo_hours=embargo_hours,
        )
        splits = list(splitter.split(df, start_col="date", end_col="event_end"))
        folds: List[Dict[str, Any]] = []
        for split in splits:
            train = df.iloc[split.train_indices].copy()
            test = df.iloc[split.test_indices].copy()
            backtester = V3WalkForwardBacktester(
                initial_capital=self.initial_capital,
                risk_per_trade_pct=self.risk_per_trade_pct,
                style=self.style,
                n_trials_evaluated=self.n_trials,
                random_state=self.random_state,
            )
            result = backtester.run_backtest(
                test,
                funding_dict=funding_dict,
                regime_fit_df=train,
                n_time_blocks=len(split.test_block_indices),
            )
            rep = result.evaluation_report
            folds.append({
                "split_id": split.split_id,
                "test_blocks": list(split.test_block_indices),
                "train_rows": len(train),
                "test_rows": len(test),
                "purged_rows": split.purged_count,
                "embargoed_rows": split.embargoed_count,
                "test_start": test["date"].min().isoformat(),
                "test_end": test["date"].max().isoformat(),
                "trades_executed": result.trades_executed,
                "total_net_pnl_usd": result.total_net_pnl_usd,
                "final_capital_usd": result.final_capital_usd,
                "effective_sample_info": rep.effective_sample_info,
                "calibration_metrics": rep.calibration_metrics,
                "trading_metrics": rep.trading_metrics,
                "summary_verdict": rep.summary_verdict,
            })

        valid = [fold for fold in folds if fold["trades_executed"] > 0]
        summary: Dict[str, float] = {
            "completed_splits": float(len(folds)),
            "splits_with_trades": float(len(valid)),
            "profitable_split_fraction": (
                float(np.mean([fold["total_net_pnl_usd"] > 0 for fold in valid])
                      if valid else 0.0)
            ),
        }
        for metric in ("annualized_sharpe", "deflated_sharpe_ratio", "mean_realized_R", "max_drawdown_pct"):
            values = [
                float(fold["trading_metrics"][metric])
                for fold in valid
                if np.isfinite(fold["trading_metrics"].get(metric, np.nan))
            ]
            if values:
                summary[f"mean_{metric}"] = float(np.mean(values))
                summary[f"median_{metric}"] = float(np.median(values))
        coverage = [
            float(fold["calibration_metrics"]["p10_p90_coverage_pct"])
            for fold in valid
            if np.isfinite(fold["calibration_metrics"].get("p10_p90_coverage_pct", np.nan))
        ]
        if coverage:
            summary["mean_p10_p90_coverage_pct"] = float(np.mean(coverage))

        return {
            "n_blocks": n_blocks,
            "k_test_blocks": k_test_blocks,
            "expected_splits": splitter.total_splits,
            "completed_splits": len(folds),
            "purge_hours": splitter.purge_hours,
            "embargo_hours": splitter.embargo_hours,
            "aggregate_metrics": summary,
            "folds": folds,
        }
