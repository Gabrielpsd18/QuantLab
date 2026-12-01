"""Tests unitarios para el motor de episodios por eventos y costos de futuros V3."""

import numpy as np
import pandas as pd
import pytest

from src.simulator.cost_model import FuturesExecutionCosts
from src.simulator.cusum import cusum_filter, compute_concurrency_and_uniqueness, sample_weights_by_uniqueness
from src.simulator.event_simulator import EventEpisodeSimulator, EventEpisodeOutcome


def test_futures_execution_costs_liquidation():
    costs = FuturesExecutionCosts()
    # Con apalancamiento 4x en largo a 100$, liq ~ 100 * (1 - 0.25 + 0.004) = 75.4$
    liq_long = costs.liquidation_price(entry_price=100.0, leverage=4.0, direction="largo")
    assert 75.0 <= liq_long <= 76.0

    # Con apalancamiento 4x en corto a 100$, liq ~ 100 * (1 + 0.25 - 0.004) = 124.6$
    liq_short = costs.liquidation_price(entry_price=100.0, leverage=4.0, direction="corto")
    assert 124.0 <= liq_short <= 125.0


def test_futures_filter_stop_min():
    costs = FuturesExecutionCosts(stop_min_pct=0.015) # 1.5% stop mínimo

    # Trade con stop de solo 0.5%: debe ser rechazado
    res = costs.evaluate_filter(
        entry_price=100.0,
        stop_price=99.5, # 0.5%
        target_price=102.0,
        direction="largo",
        p_win=0.60,
    )
    assert not res["passed"]
    assert res["rejection_reason"] == "stop_menor_al_minimo"

    # Trade con stop de 2.0% y R = 2.0 (target 104.0)
    res2 = costs.evaluate_filter(
        entry_price=100.0,
        stop_price=98.0, # 2.0%
        target_price=104.0, # 4.0% -> R = 2.0
        direction="largo",
        p_win=0.55,
    )
    assert res2["passed"]
    assert res2["details"]["R_ratio"] == pytest.approx(2.0)
    assert res2["details"]["p_star"] < 0.55


def test_cusum_filter_detection():
    # Serie con salto alcista pronunciado
    prices = np.array([100.0, 100.1, 100.2, 100.1, 103.5, 103.6, 103.4, 100.0])
    threshold = 0.02 # 2%
    events = cusum_filter(prices, threshold)
    assert len(events) >= 1
    # Debe detectar el salto en 103.5 (índice 4)
    assert 4 in events or 7 in events


def test_uniqueness_computation():
    t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    t1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
    t2 = pd.Timestamp("2024-01-01 08:00:00", tz="UTC")
    t3 = pd.Timestamp("2024-01-01 12:00:00", tz="UTC")

    # Dos intervalos completamente solapados: concurrencia 2 -> unicidad 0.5
    intervals_overlap = [(t0, t2), (t0, t2)]
    u_scores, mean_u = compute_concurrency_and_uniqueness(intervals_overlap)
    assert len(u_scores) == 2
    assert np.allclose(u_scores, 0.5)
    assert mean_u == pytest.approx(0.5)

    # Dos intervalos sin solapamiento: concurrencia 1 -> unicidad 1.0
    intervals_disjoint = [(t0, t1), (t2, t3)]
    u_scores2, mean_u2 = compute_concurrency_and_uniqueness(intervals_disjoint)
    assert np.allclose(u_scores2, 1.0)
    assert mean_u2 == pytest.approx(1.0)

    grouped_scores, grouped_mean = compute_concurrency_and_uniqueness(
        intervals_overlap,
        group_labels=["TrendExpert", "ReversalExpert"],
    )
    assert np.allclose(grouped_scores, 1.0)
    assert grouped_mean == pytest.approx(1.0)


def test_uniqueness_range_accumulation_matches_grid_reference():
    grid = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC")
    intervals = [
        (grid[0], grid[5]),
        (grid[2], grid[8]),
        (grid[5], grid[10]),
        (grid[11], grid[11]),
    ]
    concurrency = pd.Series(0, index=grid, dtype=int)
    for start, end in intervals:
        concurrency.loc[start:end] += 1
    expected = np.array([
        np.mean(1.0 / concurrency.loc[start:end].to_numpy())
        for start, end in intervals
    ])

    actual, mean_actual = compute_concurrency_and_uniqueness(intervals, time_index=grid)

    np.testing.assert_allclose(actual, expected)
    assert mean_actual == pytest.approx(float(expected.mean()))


def test_event_simulator_target_hit():
    simulator = EventEpisodeSimulator()
    dates = pd.date_range("2024-01-01 00:00:00", periods=5, freq="1h", tz="UTC")
    
    # Velas de gestión donde el precio sube directamente al objetivo
    bars = pd.DataFrame({
        "date": dates,
        "open": [100.0, 101.0, 102.5, 103.0, 102.0],
        "high": [101.5, 103.0, 105.0, 104.0, 103.0], # toca 104 en vela 2
        "low": [99.5, 100.5, 102.0, 101.5, 101.0],
        "close": [101.0, 102.5, 104.5, 102.0, 101.5],
    })

    outcome = simulator.simulate_plan(
        symbol="BTCUSDT",
        expert_name="BreakoutExpert",
        style="tactical",
        direction="largo",
        decision_date=dates[0] - pd.Timedelta(hours=1),
        entry_price_expected=100.0,
        stop_fraction=0.02, # stop en 98.0
        target_fraction=0.04, # target en 104.0
        horizon_hours=12.0,
        management_bars=bars,
        p_win_calibrated=0.60,
    )

    assert outcome.outcome_status == "resolved"
    assert outcome.close_reason in ("objetivo", "objetivo_gap")
    assert outcome.exit_price == pytest.approx(104.0)
    assert outcome.episode_return_R_gross == pytest.approx(2.0)
    assert outcome.episode_return_R_net > 1.7 # Neto de comisiones y slippage


def test_event_simulator_stop_gap_does_not_use_extremos_posteriores():
    simulator = EventEpisodeSimulator()
    dates = pd.date_range("2024-02-01 00:00:00", periods=3, freq="1h", tz="UTC")
    bars = pd.DataFrame({
        "date": dates,
        "open": [100.0, 90.0, 120.0],
        "high": [101.0, 91.0, 120.0],
        "low": [99.0, 89.0, 50.0],
        "close": [100.0, 90.0, 100.0],
    })

    outcome = simulator.simulate_plan(
        symbol="BTCUSDT",
        expert_name="TrendExpert",
        style="tactical",
        direction="largo",
        decision_date=dates[0] - pd.Timedelta(hours=1),
        entry_price_expected=100.0,
        stop_fraction=0.05,
        target_fraction=0.10,
        horizon_hours=3.0,
        management_bars=bars,
        p_win_calibrated=0.60,
    )

    assert outcome.close_reason == "stop_gap"
    assert outcome.exit_price == pytest.approx(90.0)
    assert outcome.MAE_R == pytest.approx(-2.0)
    assert outcome.MFE_R == pytest.approx(0.2)


def test_event_simulator_funding_accrual():
    simulator = EventEpisodeSimulator()
    # Velas que abarcan las 00:00, 08:00 y 16:00 UTC (3 pagos de funding)
    dates = pd.date_range("2024-01-01 00:00:00", periods=25, freq="1h", tz="UTC")
    bars = pd.DataFrame({
        "date": dates,
        "open": [100.0] * 25,
        "high": [100.5] * 25,
        "low": [99.5] * 25,
        "close": [100.0] * 25,
    })

    outcome = simulator.simulate_plan(
        symbol="ETHUSDT",
        expert_name="TrendExpert",
        style="tactical",
        direction="largo",
        decision_date=dates[0] - pd.Timedelta(hours=1),
        entry_price_expected=100.0,
        stop_fraction=0.03,
        target_fraction=0.06,
        horizon_hours=24.0, # se cierra por tiempo al final
        management_bars=bars,
        p_win_calibrated=0.55,
    )

    assert outcome.close_reason == "tiempo"
    # Debe haber devengado al menos 3 liquidaciones de funding (00, 08, 16)
    assert outcome.funding_payments_count >= 3
    assert outcome.funding_accumulated_pct > 0.0


def test_event_simulator_matches_naive_funding_timestamps_as_utc():
    simulator = EventEpisodeSimulator()
    dates = pd.date_range("2024-01-01", periods=25, freq="1h", tz="UTC")
    bars = pd.DataFrame({
        "date": dates,
        "open": [100.0] * len(dates),
        "high": [100.5] * len(dates),
        "low": [99.5] * len(dates),
        "close": [100.0] * len(dates),
    })
    funding = pd.DataFrame({
        "date": dates[[0, 8, 16, 24]].tz_localize(None),
        "funding_rate": [0.001] * 4,
    })

    outcome = simulator.simulate_plan(
        symbol="ETHUSDT",
        expert_name="TrendExpert",
        style="tactical",
        direction="largo",
        decision_date=dates[0] - pd.Timedelta(hours=1),
        entry_price_expected=100.0,
        stop_fraction=0.03,
        target_fraction=0.06,
        horizon_hours=24.0,
        management_bars=bars,
        funding_history=funding,
        p_win_calibrated=0.55,
    )

    assert outcome.funding_payments_count == 4
    assert outcome.funding_accumulated_pct == pytest.approx(0.004)

def test_expiration_uses_open_before_intrabar_moves():
    clock = pd.date_range("2024-02-01", periods=3, freq="h", tz="UTC")
    bars = pd.DataFrame(dict(date=clock, open=[100.,100.,101.], high=[101.,101.,110.],
                             low=[99.,99.,90.], close=[100.,100.,108.]))
    outcome = EventEpisodeSimulator().simulate_plan(
        "TEST","TrendExpert","tactical","largo",clock[0]-pd.Timedelta(hours=1),
        100.,.03,.05,2.,bars,apply_filter=False)
    assert (outcome.close_reason,outcome.exit_price) == ("tiempo",101.)
    assert outcome.funding_estimated_count == 1


def test_four_hour_bar_includes_observed_interior_funding():
    clock = pd.date_range("2024-02-01", periods=3, freq="4h", tz="UTC")
    bars = pd.DataFrame(dict(date=clock,open=100.,high=101.,low=99.,close=100.))
    lookup = {clock[0]:.001, clock[0]+pd.Timedelta(hours=2):.002, clock[2]:.003}
    result = EventEpisodeSimulator().simulate_plan(
        "TEST","TrendExpert","swing_positional","corto",clock[0]-pd.Timedelta(days=1),
        100.,.03,.05,8.,bars,apply_filter=False,funding_rates_by_timestamp=lookup)
    assert result.funding_payments_count == 3 and result.funding_estimated_count == 0
    assert result.funding_accumulated_pct == pytest.approx(-.006)
