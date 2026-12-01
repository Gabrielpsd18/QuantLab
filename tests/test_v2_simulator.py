import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experts import BreakoutExpert
from src.feature_engine.labels import HORIZONS
from src.simulator import EpisodeSimulator, ExecutionCosts
from scripts.build_v2_episodes import build_episode_dataset


def _market_rows(count=5):
    dates = pd.date_range("2024-01-01", periods=count, freq="D", tz="UTC")
    frame = pd.DataFrame({
        "date": dates,
        "symbol": "TESTUSDT",
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "donchian_width_20": 0.2,
        "donchian_dist_upper_20": 0.005,
        "donchian_dist_lower_20": 0.15,
        "volume_relative_20": 1.4,
        "range_compression_20": 0.5,
        "atr_relative": 0.04,
    })
    return frame


def test_daily_replay_uses_worst_case_when_stop_and_target_touch():
    bars = _market_rows()
    bars.loc[1, ["high", "low"]] = [120.0, 90.0]
    simulator = EpisodeSimulator(ExecutionCosts(5, 2, 1))

    episodes = simulator.simulate_candidates(
        bars,
        BreakoutExpert(horizon_days=2, version="V1"),
    )
    first = episodes.iloc[0]

    assert first["outcome_status"] == "resolved"
    assert first["close_reason"] == "stop_caso_peor"
    assert first["entry_price"] == 100.0
    assert first["exit_price"] == 94.0
    assert np.isclose(first["episode_return_R"], -1 - 0.0016 / 0.06)
    assert first["MAE_R"] < 0
    assert first["MFE_R"] == 0


def test_early_exit_survives_missing_history_and_later_imputation():
    simulator = EpisodeSimulator(ExecutionCosts(0, 0, 0))
    bars = _market_rows()
    bars.loc[1, "high"] = 112.0
    bars["is_imputed_gap"] = [False, False, True, False, False]
    for series in (bars.iloc[:2], bars):
        result = simulator._simulate_trade(series, 0, "largo", 0.10, 0.10, 7, None)
        assert result["outcome_status"] == "resolved"
        assert result["days_to_resolution"] == 1

    bars.loc[1, "high"] = 101.0
    result = simulator._simulate_trade(bars, 0, "largo", 0.10, 0.10, 7, None)
    assert result["outcome_status"] == "data_gap"
    assert result["episode_end_date"] == bars.iloc[2]["date"]


def test_short_uses_linear_return_and_opening_exit_ignores_later_extremes():
    simulator = EpisodeSimulator(ExecutionCosts(0, 0, 0))
    bars = _market_rows(count=3)
    bars.loc[1, ["high", "low"]] = [101.0, 89.0]
    short = simulator._simulate_trade(bars, 0, "corto", 0.10, 0.10, 2, None)
    assert np.isclose(short["episode_return_R"], 1.0)
    assert np.isclose(short["gross_return"], 0.10)

    bars.loc[1, "low"] = 99.0
    bars.loc[2, ["open", "high", "low", "close"]] = [90.0, 120.0, 50.0, 110.0]
    long = simulator._simulate_trade(bars, 0, "largo", 0.05, 0.10, 2, None)
    assert long["close_reason"] == "stop_gap"
    assert np.isclose(long["MAE_R"], -2.0)
    assert np.isclose(long["MFE_R"], 0.20)


def test_replay_censors_incomplete_horizon_and_probability_policy_abstains():
    bars = _market_rows(count=3)
    simulator = EpisodeSimulator(ExecutionCosts(0, 0, 0))
    episodes = simulator.simulate_candidates(
        bars,
        BreakoutExpert(horizon_days=2, version="V1"),
    )

    assert episodes.iloc[-1]["outcome_status"] == "censored"
    prepared = episodes.iloc[[0]].copy()
    prepared["p_exito"] = 0.2
    decision = simulator.apply_probability_policy(prepared).iloc[0]
    assert decision["operated"] is np.False_ or decision["operated"] == False
    assert decision["p_equilibrio"] > 0.2


def test_probability_policy_does_not_overlap_open_episodes():
    episodes = pd.DataFrame({
        "episode_id": ["first", "second"],
        "symbol": ["A", "A"],
        "expert": ["BreakoutExpert"] * 2,
        "horizon_days": [14, 14],
        "decision_date": ["2024-01-01", "2024-01-03"],
        "episode_end_date": ["2024-01-05", "2024-01-07"],
        "playbook_state": ["disparado"] * 2,
        "cost_fraction": [0.001, 0.001],
        "p_exito": [0.9, 0.9],
        "plan": [{"invalidation": -0.05, "target": 0.1}] * 2,
    })

    decided = EpisodeSimulator.apply_probability_policy(episodes)

    assert decided["operated"].tolist() == [True, False]
    assert decided.iloc[1]["abstention_reason"] == "episodio_anterior_abierto"


def test_nonpositive_short_target_is_recorded_as_non_executable():
    class InvalidShortPlan:
        name = "InvalidShortExpert"
        horizon_days = 2

        @staticmethod
        def evaluate_playbook(_row):
            return {
                "estado": "disparado",
                "direccion": "corto",
                "aplicabilidad": 1.0,
                "invalidacion": 0.05,
                "objetivo": 1.1,
            }

    episodes = EpisodeSimulator(ExecutionCosts(5, 0, 2)).simulate_candidates(
        _market_rows(count=5),
        InvalidShortPlan(),
    )
    first = episodes.iloc[0]

    assert first["outcome_status"] == "not_executable"
    assert first["close_reason"] == "nivel_plan_no_positivo"
    assert first["operated"] == False
    assert pd.isna(first["episode_return_R"])


def test_v2_episode_builder_does_not_copy_forward_return_labels():
    rows = []
    for row in _market_rows(count=100).to_dict("records"):
        row.update({
            "adx_14": 28.0,
            "dist_to_sma_20": -0.08,
            "dist_to_sma_50": 0.05,
            "sma_slope_20": 0.002,
            "macd_histogram": 0.01,
            "rsi_14": 25.0,
            "bollinger_pctb": 0.1,
            "stoch_k_14": 30.0,
            "donchian_width_20": 0.2,
            "donchian_dist_upper_20": 0.005,
            "donchian_dist_lower_20": 0.2,
            "volume_relative_20": 1.4,
            "range_compression_20": 0.5,
            "atr_relative": 0.04,
            "bollinger_squeeze": 0.8,
            "bollinger_bandwidth": 0.2,
            "volatility_ratio_20": 1.2,
            "dist_to_sma_20": 0.03,
            "roc_5": 0.02,
            "roc_10": 0.04,
            "roc_20": 0.06,
            "taker_buy_ratio": 0.54,
            "obv_zscore_60": 0.8,
            "dist_to_sma_200": 0.1,
            "higher_highs_ratio_20": 0.6,
            "lower_lows_ratio_20": 0.2,
            "macd_line": 0.02,
            "sr_dist_support": 0.05,
            "sr_dist_resistance": 0.02,
            "vol_realized_10d": 0.03,
            "vol_realized_20d": 0.04,
            "volume_change": 0.2,
            "donchian_dist_upper_20": 0.005,
            "donchian_dist_lower_20": 0.2,
        })
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["fwd_return_14d"] = 12345.0
    costs = ExecutionCosts(10, 5, 5)

    episodes = build_episode_dataset(frame, costs)

    assert set(episodes["horizon_days"]).issuperset(HORIZONS)
    assert "fwd_return_14d" not in episodes.columns
    assert episodes["episode_return_R"].notna().any()
    assert (episodes["outcome_status"] == "censored").any()
