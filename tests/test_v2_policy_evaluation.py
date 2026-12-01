import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.v2_policy_evaluation import (
    _arbitrated_signals,
    _attach_matched_long_returns,
    _event_groups,
    _fixed_horizon_same_direction,
    _portfolio_exit_ablation_groups,
    _prediction_signals,
    _paired_block_bootstrap_delta,
    _read_oof,
    _select_prior_expert,
    _simulate_portfolio,
)
from src.evaluation.v2_policy_attribution import (
    build_v2_policy_attribution_report,
    summarize_v2_policy_attribution,
)
from src.evaluation.v2_exit_ablation import summarize_v2_exit_ablation


def _oof_row(
    episode_id,
    fold_id,
    partition,
    expert,
    date,
    episode_return,
):
    decision_date = pd.Timestamp(date)
    if decision_date.tzinfo is None:
        decision_date = decision_date.tz_localize("UTC")
    else:
        decision_date = decision_date.tz_convert("UTC")
    return {
        "episode_id": episode_id,
        "fold_id": fold_id,
        "partition": partition,
        "symbol": "ADAUSDT",
        "expert": expert,
        "horizon_days": 7,
        "decision_date": decision_date,
        "episode_end_date": decision_date + pd.Timedelta(days=1),
        "outcome_status": "resolved",
        "playbook_state": "disparado",
        "direction": "largo",
        "plan": '{"invalidation": -0.05, "target": 0.1}',
        "p_exito": 0.8,
        "p_exito_calibrado": True,
        "p_equilibrio": 0.5,
        "episode_return_R": episode_return,
        "gross_return": episode_return * 0.05 + 0.0014,
        "cost_fraction": 0.0014,
        "MAE_R": -0.2,
        "applicability": 1.0,
    }


def test_prediction_filter_requires_a_calibrated_probability_above_break_even():
    rows = pd.DataFrame([
        _oof_row("accepted", "F3", "validation", "TrendExpert", "2023-01-01", 1.0),
        _oof_row("below", "F3", "validation", "TrendExpert", "2023-01-02", 1.0),
        _oof_row("uncalibrated", "F3", "validation", "TrendExpert", "2023-01-03", 1.0),
    ])
    rows.loc[1, "p_exito"] = 0.4
    rows.loc[2, "p_exito_calibrado"] = False

    assert _prediction_signals(rows).tolist() == [True, False, False]


def test_ac_backtest_abstains_when_feasible_experts_disagree():
    rows = pd.DataFrame([
        _oof_row("first", "F3", "validation", "TrendExpert", "2023-01-01", 1.0),
        _oof_row("second", "F3", "validation", "MomentumExpert", "2023-01-01", 1.0),
    ]).assign(competence_status="factible", scenario_id=0, is_ood=False)
    assert len(_arbitrated_signals(rows, _prediction_signals(rows))) == 2
    rows.loc[1, "direction"] = "corto"
    assert _arbitrated_signals(rows, _prediction_signals(rows)).empty


def test_prior_expert_selection_uses_only_previous_validation_folds():
    rows = []
    for fold_id, start_date, partition in (
        ("F1", "2021-01-01", "validation"),
        ("F2", "2022-01-01", "validation"),
    ):
        dates = pd.date_range(start_date, periods=180, freq="2D", tz="UTC")
        for index, date in enumerate(dates):
            rows.append(_oof_row(
                f"{fold_id}-trend-{index}",
                fold_id,
                partition,
                "TrendExpert",
                date,
                1.0,
            ))
            rows.append(_oof_row(
                f"{fold_id}-momentum-{index}",
                fold_id,
                partition,
                "MomentumExpert",
                date,
                -0.5,
            ))
    reserved_date = pd.date_range("2021-01-01", periods=200, freq="2D", tz="UTC")
    for index, date in enumerate(reserved_date):
        rows.append(_oof_row(
            f"reserved-{index}",
            "F1",
            "reserved_validation",
            "BreakoutExpert",
            date,
            100.0,
        ))
    for index, date in enumerate(pd.date_range("2023-01-01", periods=180, freq="2D", tz="UTC")):
        rows.append(_oof_row(
            f"target-{index}",
            "F3",
            "validation",
            "BreakoutExpert",
            date,
            1000.0,
        ))
    winner, details = _select_prior_expert(pd.DataFrame(rows), "F3", 7)

    assert winner == "TrendExpert"
    assert details["prior_n"] >= 30
    assert details["prior_mean_R"] == 1.0


def test_oof_reader_rejects_final_test_rows(tmp_path):
    path = tmp_path / "oof.csv"
    pd.DataFrame([
        _oof_row("final", "F4", "validation", "TrendExpert", "2025-01-01", 1.0)
    ]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="test final 2025"):
        _read_oof(path)


def test_portfolio_respects_asset_overlap_and_gross_exposure_cap():
    groups = [
        {
            "symbol": "A",
            "decision_date": pd.Timestamp("2021-01-01", tz="UTC"),
            "legs": [{
                "expert": "TrendExpert",
                "exit_date": pd.Timestamp("2021-01-03", tz="UTC"),
                "net_return_fraction": 0.10,
                "episode_return_R": 1.0,
                "MAE_R": -0.2,
            }],
        },
        {
            "symbol": "A",
            "decision_date": pd.Timestamp("2021-01-02", tz="UTC"),
            "legs": [{
                "expert": "TrendExpert",
                "exit_date": pd.Timestamp("2021-01-04", tz="UTC"),
                "net_return_fraction": 0.50,
                "episode_return_R": 2.0,
                "MAE_R": -0.1,
            }],
        },
        {
            "symbol": "B",
            "decision_date": pd.Timestamp("2021-01-01", tz="UTC"),
            "legs": [{
                "expert": "BreakoutExpert",
                "exit_date": pd.Timestamp("2021-01-02", tz="UTC"),
                "net_return_fraction": -0.05,
                "episode_return_R": -1.0,
                "MAE_R": -1.0,
            }],
        },
    ]

    result = _simulate_portfolio(
        groups,
        start_date=pd.Timestamp("2021-01-01", tz="UTC"),
        end_date=pd.Timestamp("2021-01-07", tz="UTC"),
        position_fraction=0.10,
        max_gross_exposure=0.20,
        n_bootstrap=20,
    )

    assert result["trades_opened"] == 2
    assert result["skipped_overlap"] == 1
    assert result["max_gross_exposure"] <= 0.20
    assert result["total_return"] == pytest.approx(0.005)
    assert result["skipped_events"]["event_status"].tolist() == ["skipped_overlap"]
    assert result["closed_trades"]["pnl_fraction_of_initial_equity"].sum() == pytest.approx(
        0.005
    )


def test_fixed_horizon_portfolio_replay_recomputes_overlap_on_common_signals(tmp_path):
    dates = pd.date_range("2023-01-01", periods=9, freq="D", tz="UTC")
    pd.DataFrame({
        "date": dates,
        "open": 100.0,
        "close": np.arange(100.0, 109.0),
        "is_imputed_gap": False,
        "dist_to_sma_20": 0.0,
        "dist_to_sma_50": 0.0,
    }).to_csv(tmp_path / "ADAUSDT_features.csv", index=False)
    event_groups = []
    for decision_date in (dates[0], dates[1], dates[5]):
        event_groups.append({
            "symbol": "ADAUSDT",
            "decision_date": decision_date,
            "source_leg_count": 1,
            "legs": [{
                "expert": "equal_weight_group",
                "exit_date": decision_date + pd.Timedelta(days=1),
                "gross_return_fraction": 0.01,
                "cost_fraction": 0.0014,
                "net_return_fraction": 0.0086,
                "episode_return_R": 1.0,
                "MAE_R": -0.2,
                "scenario_id": 1,
                "is_ood": False,
                "direction_mix": "largo",
                "long_signal_count": 1,
                "short_signal_count": 0,
            }],
        })

    current_groups, fixed_groups, unavailable = _portfolio_exit_ablation_groups(
        event_groups,
        horizon_days=3,
        fold_end=dates[6],
        price_data_dir=tmp_path,
        price_cache={},
    )
    current = _simulate_portfolio(
        current_groups,
        start_date=dates[0],
        end_date=dates[6],
        n_bootstrap=20,
    )
    fixed = _simulate_portfolio(
        fixed_groups,
        start_date=dates[0],
        end_date=dates[6],
        n_bootstrap=20,
    )

    assert len(current_groups) == len(fixed_groups) == 2
    assert unavailable == {"outside_evaluation_window": 1}
    assert current["trades_opened"] == 2
    assert current["skipped_overlap"] == 0
    assert fixed["trades_opened"] == 1
    assert fixed["skipped_overlap"] == 1


def test_event_groups_preserve_regime_and_gross_cost_components():
    row = _oof_row(
        "trade", "F3", "validation", "TrendExpert", "2023-01-01", 1.0
    )
    row.update({
        "scenario_id": 4,
        "is_ood": False,
        "gross_return": 0.08,
        "cost_fraction": 0.01,
    })

    groups, opportunities, unresolved = _event_groups(
        pd.DataFrame([row]),
        fold_end=pd.Timestamp("2023-12-31", tz="UTC"),
    )

    assert opportunities == 1
    assert unresolved == 0
    leg = groups[0]["legs"][0]
    assert leg["gross_return_fraction"] == pytest.approx(0.08)
    assert leg["cost_fraction"] == pytest.approx(0.01)
    assert leg["net_return_fraction"] == pytest.approx(0.07)
    assert leg["scenario_id"] == 4
    assert leg["is_ood"] is False
    assert leg["direction_mix"] == "largo"


def test_matched_long_returns_use_the_same_asset_and_decision_date():
    policy_groups = {
        "ml_equal_weight": [{
            "symbol": "ADAUSDT",
            "decision_date": pd.Timestamp("2023-01-01", tz="UTC"),
            "legs": [{"net_return_fraction": 0.10}],
        }],
    }
    long_groups = [{
        "symbol": "ADAUSDT",
        "decision_date": pd.Timestamp("2023-01-01", tz="UTC"),
        "legs": [{"net_return_fraction": -0.02}],
    }]

    _attach_matched_long_returns(policy_groups, long_groups)

    assert (
        policy_groups["ml_equal_weight"][0]["legs"][0][
            "matched_long_net_return_fraction"
        ]
        == -0.02
    )


def test_attribution_summary_reports_costs_concentration_and_matched_excess():
    common = {
        "fold_id": "F3",
        "partition": "validation",
        "horizon_days": 7,
        "policy": "ml_equal_weight",
        "decision_date": pd.Timestamp("2023-01-01", tz="UTC"),
        "cost_fraction": 0.0014,
        "direction_mix": "largo",
        "gross_return_fraction": 0.10,
        "net_return_fraction": 0.0986,
        "gross_pnl_fraction_of_initial_equity": 0.01,
        "cost_drag_fraction_of_initial_equity": 0.00014,
        "pnl_fraction_of_initial_equity": 0.00986,
        "matched_long_net_return_fraction": 0.05,
        "matched_long_pnl_fraction_of_initial_equity": 0.005,
        "excess_vs_matched_long_pnl_fraction_of_initial_equity": 0.00486,
    }
    attribution = pd.DataFrame([
        {
            **common,
            "symbol": "ADAUSDT",
            "event_status": "closed",
            "scenario_id": 3,
            "is_ood": False,
        },
        {
            **common,
            "symbol": "DOGEUSDT",
            "event_status": "skipped_overlap",
            "scenario_id": -1,
            "is_ood": True,
            "direction_mix": "corto|largo",
            "gross_return_fraction": np.nan,
            "net_return_fraction": np.nan,
            "gross_pnl_fraction_of_initial_equity": 0.0,
            "cost_drag_fraction_of_initial_equity": 0.0,
            "pnl_fraction_of_initial_equity": 0.0,
            "matched_long_net_return_fraction": np.nan,
            "matched_long_pnl_fraction_of_initial_equity": 0.0,
            "excess_vs_matched_long_pnl_fraction_of_initial_equity": 0.0,
        },
    ])

    summary = summarize_v2_policy_attribution(attribution)
    overall = summary.loc[summary["dimension"].eq("overall")].iloc[0]
    asset = summary.loc[
        summary["dimension"].eq("asset")
        & summary["dimension_value"].eq("ADAUSDT")
    ].iloc[0]

    assert overall["event_count"] == 2
    assert overall["closed_trades"] == 1
    assert overall["skipped_overlap"] == 1
    assert overall["cost_drag_pct_initial_equity"] == pytest.approx(0.014)
    assert overall["excess_vs_matched_long_pct_initial_equity"] == pytest.approx(0.486)
    assert asset["positive_pnl_share_pct"] == pytest.approx(100.0)
    markdown = build_v2_policy_attribution_report(summary)
    assert "ni constituye evidencia confirmatoria" in markdown
    assert "contrafactual direccional" in markdown
    assert "test final 2025 no" in markdown
    assert "corto\\|largo" in markdown


def test_fixed_horizon_ablation_uses_simulator_direction_returns_and_costs(tmp_path):
    dates = pd.date_range("2023-01-01", periods=4, freq="D", tz="UTC")
    bars = pd.DataFrame({
        "date": dates,
        "open": [100.0, 100.0, 100.0, 100.0],
        "close": [100.0, 100.0, 80.0, 100.0],
        "is_imputed_gap": False,
        "dist_to_sma_20": 0.0,
        "dist_to_sma_50": 0.0,
    })
    bars.to_csv(tmp_path / "TESTUSDT_features.csv", index=False)
    trades = pd.DataFrame([
        {
            "symbol": "TESTUSDT",
            "decision_date": dates[0],
            "entry_date": dates[1],
            "exit_date": dates[1],
            "net_return_fraction": -0.20,
            "cost_fraction": 0.01,
            "notional": 0.10,
            "pnl_fraction_of_initial_equity": -0.02,
            "long_signal_count": 1,
            "short_signal_count": 0,
        },
        {
            "symbol": "TESTUSDT",
            "decision_date": dates[0],
            "entry_date": dates[1],
            "exit_date": dates[1],
            "net_return_fraction": 0.10,
            "cost_fraction": 0.01,
            "notional": 0.10,
            "pnl_fraction_of_initial_equity": 0.01,
            "long_signal_count": 0,
            "short_signal_count": 1,
        },
    ])

    result = _fixed_horizon_same_direction(
        trades,
        horizon_days=2,
        fold_end=dates[2],
        price_data_dir=tmp_path,
        price_cache={},
    )

    assert result["fixed_horizon_status"].eq("available").all()
    assert result["fixed_horizon_gross_return_fraction"].tolist() == pytest.approx(
        [-0.20, 0.20]
    )
    assert result["fixed_horizon_net_return_fraction"].tolist() == pytest.approx(
        [-0.21, 0.19]
    )
    assert result[
        "exit_management_delta_pnl_fraction_of_initial_equity"
    ].tolist() == pytest.approx([-0.001, 0.009])


def test_exit_ablation_bootstraps_paired_30_day_blocks():
    dates = pd.date_range("2023-01-01", periods=180, freq="D", tz="UTC")
    trades = pd.DataFrame({
        "fold_id": "F3",
        "partition": "validation",
        "horizon_days": 7,
        "policy": "ml_equal_weight",
        "event_status": "closed",
        "fixed_horizon_status": "available",
        "decision_date": dates,
        "exit_date": dates + pd.Timedelta(days=3),
        "entry_date": dates + pd.Timedelta(days=1),
        "symbol": "ADAUSDT",
        "direction_mix": "largo",
        "scenario_id": 1,
        "is_ood": False,
        "net_return_fraction": 0.02,
        "fixed_horizon_net_return_fraction": 0.03,
        "notional": 0.10,
        "pnl_fraction_of_initial_equity": 0.002,
        "fixed_horizon_pnl_fraction_of_initial_equity": 0.003,
        "exit_management_delta_net_return_fraction": 0.01,
        "exit_management_delta_pnl_fraction_of_initial_equity": 0.001,
        "cost_fraction": 0.0014,
    })

    summary = summarize_v2_exit_ablation(trades, n_bootstrap=100)
    overall = summary.loc[summary["dimension"].eq("overall")].iloc[0]
    direction = summary.loc[summary["dimension"].eq("direction")].iloc[0]

    assert overall["actual_trade_count"] == 180
    assert overall["date_blocks_30d"] == 6
    assert overall["fixed_minus_actual_mean_return_pct"] == pytest.approx(1.0)
    assert overall["fixed_minus_actual_mean_return_ci_lower_pct"] == pytest.approx(1.0)
    assert overall["fixed_minus_actual_mean_return_ci_upper_pct"] == pytest.approx(1.0)
    assert direction["fixed_minus_actual_pnl_pct_initial_equity"] == pytest.approx(18.0)

    small_sample = trades.iloc[np.arange(0, 180, 9)].iloc[:20]
    small_summary = summarize_v2_exit_ablation(small_sample, n_bootstrap=100)
    small_overall = small_summary.loc[
        small_summary["dimension"].eq("overall")
    ].iloc[0]
    assert small_overall["date_blocks_30d"] == 6
    assert pd.isna(small_overall["fixed_minus_actual_mean_return_ci_lower_pct"])


def test_paired_bootstrap_uses_shared_date_blocks_for_daily_excess():
    dates = pd.date_range("2021-01-01", periods=90, freq="D", tz="UTC")
    policy = pd.Series(0.001, index=dates)
    baseline = pd.Series(0.0005, index=dates)

    result = _paired_block_bootstrap_delta(
        policy,
        baseline,
        n_bootstrap=100,
        random_state=7,
    )

    assert result["delta_total_return"] > 0
    assert result["annualized_mean_daily_excess"] == pytest.approx(0.1825)
    assert result["lower"] > 0
    assert result["blocks"] == 3
