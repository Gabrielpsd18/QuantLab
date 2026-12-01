"""Tests unitarios y de integración para Riesgo de Cartera, CPCV, DSR y Validación V3 (Etapas 7 y 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.risk.portfolio_risk_manager import PortfolioRiskManager
from src.simulator.returns import market_return
from src.validation.cpcv import CombinatorialPurgedCV
from src.validation.deflated_sharpe import compute_deflated_sharpe_ratio, calculate_expected_max_sr
from src.validation.metrics_v3 import (
    compute_pinball_loss,
    compute_expected_calibration_error,
    build_v3_evaluation_report,
)
from src.validation.v3_backtester import V3WalkForwardBacktester


# ---------------------------------------------------------
# ETAPA 7: PRUEBAS DE GESTIÓN DE RIESGO Y CARTERA
# ---------------------------------------------------------

def test_risk_manager_liquidation_and_stop_safety():
    """Verifica fórmula de liquidación de futuros perpetuos y seguridad de stop."""
    manager = PortfolioRiskManager(initial_capital=10_000.0)

    # Caso Largo con apalancamiento 3x: Liq = Entry * (1 - 1/3 + 0.005) = Entry * 0.6716
    entry_p = 100.0
    liq_long = manager.calculate_liquidation_price(entry_p, "largo", 3.0)
    assert 67.0 < liq_long < 67.5

    # Caso Corto con apalancamiento 3x: Liq = Entry * (1 + 1/3 - 0.005) = Entry * 1.3283
    liq_short = manager.calculate_liquidation_price(entry_p, "corto", 3.0)
    assert 132.5 < liq_short < 133.0

    # Stop largo por debajo de liquidación -> Inválido / Peligro
    is_safe, reason = manager.validate_stop_safety(entry_p, 65.0, "largo", liq_long)
    assert not is_safe
    assert "liquidación" in reason

    # Stop largo bien colocado por encima de liquidación -> Seguro
    is_safe, _ = manager.validate_stop_safety(entry_p, 95.0, "largo", liq_long)
    assert is_safe


def test_risk_manager_sizing_and_concentration_caps():
    """Verifica dimensionamiento en 1% R y límites de concentración de cartera."""
    manager = PortfolioRiskManager(
        initial_capital=10_000.0,
        risk_per_trade_pct=0.01,         # 100 USD riesgo base
        max_notional_per_asset_pct=0.10, # Máx 1,000 USD nocional por activo
        max_btc_correlated_pct=0.40,     # Máx 4,000 USD correlacionado
    )

    # Sizing normal
    # Entry 100, Stop 98 -> Distancia 2% -> Nocional crudo = 100 / 0.02 = 5,000 USD
    # Debe ser limitado por el Cap de 10% del activo -> 1,000 USD
    spec = manager.evaluate_and_size_position(
        symbol="SOLUSDT",
        direction="largo",
        style="tactico",
        entry_price=100.0,
        stop_price=98.0,
        target_price=106.0,
        btc_correlation=0.50,
        estimated_horizon_hours=12.0,
        funding_rate_last=0.00010,
    )

    assert spec.is_admissible
    assert spec.notional_usd == 1000.0
    assert spec.isolated_margin_usd == round(1000.0 / 3.0, 2) # Apalancamiento táctico 3x
    assert spec.risk_usd == 20.0 # 1000 * 0.02

    # Abrir posición
    opened = manager.open_position("POS_1", spec, pd.Timestamp("2026-01-01", tz="UTC"))
    assert opened
    assert len(manager.open_positions) == 1

    # Verificar rechazo por funding excesivo (> 30% del objetivo)
    spec_bad_funding = manager.evaluate_and_size_position(
        symbol="ADAUSDT",
        direction="largo",
        style="posicional",
        entry_price=1.0,
        stop_price=0.98,
        target_price=1.01, # Objetivo 1%
        estimated_horizon_hours=240.0, # 30 liquidaciones
        funding_rate_last=0.002,       # Funding enorme
    )
    assert not spec_bad_funding.is_admissible
    assert "funding" in spec_bad_funding.rejection_reason.lower()


def test_risk_manager_position_lifecycle_and_pnl():
    """Verifica ciclo de vida: apertura, devengo de funding y cierre con PnL neto."""
    manager = PortfolioRiskManager(initial_capital=10_000.0)

    spec = manager.evaluate_and_size_position(
        symbol="ETHUSDT",
        direction="largo",
        style="tactico",
        entry_price=2000.0,
        stop_price=1960.0,
        target_price=2080.0,
    )
    assert spec.is_admissible

    t_entry = pd.Timestamp("2026-01-01 10:00:00", tz="UTC")
    manager.open_position("ETH_1", spec, t_entry)

    # Devengo de 2 liquidaciones de funding
    manager.update_position_funding("ETH_1", 0.00010)
    manager.update_position_funding("ETH_1", 0.00015)

    pos = manager.open_positions["ETH_1"]
    assert pos.accrued_funding_usd > 0.0

    # Cierre en Target
    t_exit = pd.Timestamp("2026-01-01 22:00:00", tz="UTC")
    trade = manager.close_position(
        position_id="ETH_1",
        exit_price=2080.0,
        exit_date=t_exit,
        exit_reason="target",
        fee_cost_usd=0.80,
    )

    assert trade is not None
    assert trade["exit_reason"] == "target"
    assert trade["net_pnl_usd"] > 0
    assert trade["realized_R"] > 0
    assert manager.capital > 10_000.0


def test_risk_sizing_stays_based_on_initial_capital_and_respects_equity():
    manager = PortfolioRiskManager(initial_capital=10_000.0)
    first = manager.evaluate_and_size_position(
        symbol="ETHUSDT", direction="largo", style="tactico",
        entry_price=100.0, stop_price=98.0, target_price=104.0,
    )
    manager.open_position("WIN_1", first, pd.Timestamp("2026-01-01", tz="UTC"))
    manager.close_position(
        "WIN_1", exit_price=104.0, exit_date=pd.Timestamp("2026-01-02", tz="UTC"),
        exit_reason="target",
    )
    second = manager.evaluate_and_size_position(
        symbol="ETHUSDT", direction="largo", style="tactico",
        entry_price=100.0, stop_price=98.0, target_price=104.0,
    )

    assert first.notional_usd == second.notional_usd == 1000.0
    manager.capital = 500.0
    reduced = manager.evaluate_and_size_position(
        symbol="ETHUSDT", direction="largo", style="tactico",
        entry_price=100.0, stop_price=98.0, target_price=104.0,
    )
    assert reduced.notional_usd == 500.0
    manager.capital = 0.0
    insolvent = manager.evaluate_and_size_position(
        symbol="ETHUSDT", direction="largo", style="tactico",
        entry_price=100.0, stop_price=98.0, target_price=104.0,
    )
    assert not insolvent.is_admissible


def test_short_trade_return_is_compared_in_market_return_space():
    # Short gains are positive in trade-return space, but negative in market-return space.
    assert market_return(100.0, 95.0) == pytest.approx(-0.05)


# ---------------------------------------------------------
# ETAPA 8: PRUEBAS DE CPCV, SHARPE DEFLACTADO Y MÉTRICAS
# ---------------------------------------------------------

def test_cpcv_combinatorial_splits_and_purging():
    """Verifica número de combinaciones binomiales y purga de solapamiento."""
    cpcv = CombinatorialPurgedCV(n_blocks=4, k_test_blocks=2, style="tactico", purge_hours=24, embargo_hours=2)
    assert cpcv.total_splits == 6 # 4 sobre 2 = 6

    dates = pd.date_range("2026-01-01", periods=100, freq="6h", tz="UTC")
    df_toy = pd.DataFrame({"date": dates, "value": np.random.randn(100)})

    splits = list(cpcv.split(df_toy, start_col="date"))
    assert len(splits) == 6

    for s in splits:
        assert len(s.test_indices) > 0
        assert len(s.train_indices) > 0
        # Verificar que no hay intersección entre train y test
        common = set(s.train_indices).intersection(set(s.test_indices))
        assert len(common) == 0
        memberships = {}
        for idx in np.concatenate([s.train_indices, s.test_indices]):
            timestamp = df_toy.iloc[idx]["date"]
            memberships.setdefault(timestamp, set()).add(
                "test" if idx in set(s.test_indices) else "train"
            )
        assert all(len(statuses) == 1 for statuses in memberships.values())

    paired = pd.DataFrame({
        "date": np.repeat(pd.date_range("2026-01-01", periods=30, freq="1h", tz="UTC"), 2),
        "symbol": ["BTCUSDT", "ETHUSDT"] * 30,
    })
    for split in cpcv.split(paired, start_col="date"):
        test_set, train_set = set(split.test_indices), set(split.train_indices)
        for timestamp, rows in paired.groupby("date").groups.items():
            idxs = set(rows)
            assert not (idxs & test_set and idxs & train_set)


def test_cpcv_validation_runs_all_splits_with_isolated_portfolios():
    dates = pd.date_range("2026-01-01", periods=240, freq="1h", tz="UTC")
    rows = []
    for i, date in enumerate(dates):
        for symbol in ("BTCUSDT", "ETHUSDT"):
            close = 100.0 + i * 0.02
            rows.append({
                "date": date, "symbol": symbol, "open": close,
                "high": close * 1.01, "low": close * 0.99, "close": close,
                "atr_relative": 0.02, "rsi_14": 58.0, "adx_14": 28.0,
                "dist_to_sma_20": 0.015, "dist_to_sma_50": 0.005,
                "funding_rate_last": 0.0001,
            })
    backtester = V3WalkForwardBacktester(style="tactico", n_trials_evaluated=1)
    result = backtester.run_cpcv_validation(pd.DataFrame(rows), n_blocks=4, k_test_blocks=1)

    assert result["completed_splits"] == 4
    assert result["expected_splits"] == 4
    assert len(result["folds"]) == 4
    assert all(fold["train_rows"] > 0 and fold["test_rows"] > 0 for fold in result["folds"])


def test_deflated_sharpe_ratio_with_multiple_trials():
    """Verifica que el Sharpe deflactado ajuste por asimetría, curtosis y múltiples pruebas."""
    # Retornos sintéticos con media positiva
    np.random.seed(42)
    rets = np.random.normal(loc=0.001, scale=0.015, size=250)

    # Caso 1 ensayo (sin inflación por selección múltiple)
    dsr_1 = compute_deflated_sharpe_ratio(rets, n_trials=1)
    assert dsr_1.observed_sr > 0
    assert dsr_1.psr_zero > 0.50

    # Caso 20 ensayos (K=20): el umbral de suerte aumenta, por lo que el DSR cae
    dsr_20 = compute_deflated_sharpe_ratio(rets, n_trials=20)
    assert dsr_20.expected_max_sr_null > dsr_1.expected_max_sr_null
    assert dsr_20.dsr < dsr_1.dsr
    assert dsr_20.deflated_p_value > dsr_1.deflated_p_value


def test_dsr_null_threshold_uses_effective_sample_size():
    rets = np.random.default_rng(42).normal(loc=0.001, scale=0.015, size=250)
    result = compute_deflated_sharpe_ratio(
        rets, n_trials=5, effective_sample_size=200.0,
    )
    expected = calculate_expected_max_sr(n_trials=5, sr_variance=1.0 / 200.0)

    assert result.expected_max_sr_null == pytest.approx(round(expected, 4))


def test_v3_evaluation_report_four_dimensions():
    """Verifica cálculo de métricas en cuatro dimensiones y umbral de muestra concluyente."""
    y_true = [1, 1, 0, 1, 0, 1]
    y_prob = [0.70, 0.65, 0.40, 0.80, 0.30, 0.60]
    y_rets = [0.03, 0.02, -0.015, 0.04, -0.02, 0.025]
    p10 = [-0.02] * 6
    p50 = [0.01] * 6
    p90 = [0.04] * 6
    pnls = [30.0, 20.0, -15.0, 40.0, -20.0, 25.0]
    realized_R = [1.5, 1.0, -1.0, 2.0, -1.0, 1.25]

    report = build_v3_evaluation_report(
        y_true_dir=y_true,
        y_prob_dir=y_prob,
        y_true_returns=y_rets,
        p10_preds=p10,
        p50_preds=p50,
        p90_preds=p90,
        closed_positions_pnl=pnls,
        realized_R_list=realized_R,
        funding_accrued_total=1.20,
        sample_uniqueness_weights=[0.90] * 6,
        n_time_blocks=6,
        initial_capital=10_000.0,
        n_trials=1,
    )

    # 1. Dimensión Predicción
    assert "log_loss" in report.prediction_metrics
    assert "pinball_loss_p50" in report.prediction_metrics

    # 2. Dimensión Calibración
    assert "expected_calibration_error_ece" in report.calibration_metrics
    assert 0.0 <= report.calibration_metrics["expected_calibration_error_ece"] <= 1.0

    # 3. Dimensión Escenarios
    assert "regime_entropy" in report.scenario_metrics

    # 4. Dimensión Trading
    assert "annualized_sharpe" in report.trading_metrics
    assert "deflated_sharpe_ratio" in report.trading_metrics
    assert report.trading_metrics["profit_factor"] > 1.0

    # 5. Muestra Efectiva: 6 episodios es < 30, debe ser no concluyente
    assert not report.is_conclusive
    assert "NO_CONCLUYENTE" in report.effective_sample_info["conclusive_status"]


def test_interval_coverage_uses_market_return_for_short_predictions():
    report = build_v3_evaluation_report(
        y_true_dir=[1, 1],
        y_prob_dir=[0.6, 0.6],
        y_true_returns=[-0.03, -0.02],
        p10_preds=[-0.05, -0.05],
        p50_preds=[-0.03, -0.03],
        p90_preds=[-0.01, -0.01],
        closed_positions_pnl=[1.0, 1.0],
        realized_R_list=[1.0, 1.0],
        funding_accrued_total=0.0,
        sample_uniqueness_weights=[1.0, 1.0],
        n_trials=1,
    )
    assert report.calibration_metrics["p10_p90_coverage_pct"] == 100.0


def test_v3_walkforward_backtester_end_to_end():
    """Ejecuta una corrida rápida de validación walk-forward de punta a punta."""
    # Crear pequeño DataFrame de características sintéticas
    dates = pd.date_range("2026-01-01", periods=60, freq="1h", tz="UTC")
    rows = []
    for d in dates:
        for sym in ("BTCUSDT", "ETHUSDT"):
            rows.append({
                "date": d,
                "symbol": sym,
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
                "volume": 1000.0,
                "atr_14": 2.0,
                "atr_relative": 0.02,
                "rsi_14": 58.0,
                "adx_14": 28.0,
                "dist_to_sma_20": 0.015,
                "dist_to_sma_50": 0.005,
                "bb_bandwidth": 0.04,
                "funding_rate_last": 0.00010,
            })
    df_feat = pd.DataFrame(rows)

    backtester = V3WalkForwardBacktester(
        initial_capital=10_000.0,
        risk_per_trade_pct=0.01,
        style="tactico",
        n_trials_evaluated=2,
    )

    result = backtester.run_backtest(df_feat)
    assert result.total_episodes > 0
    assert result.final_capital_usd > 0
    assert isinstance(result.closed_trades_df, pd.DataFrame)
    assert result.evaluation_report is not None
    assert 0.0 < result.evaluation_report.effective_sample_info["mean_uniqueness"] <= 1.0
    assert result.trades_executed <= 3
    assert result.closed_trades_df["entry_date"].min() > dates[49]
