import pandas as pd

from src.evaluation.market_explorer import match_predictions, rank_predictions, summarize_returns


def test_rank_only_orders_directional_active_signals():
    rows = pd.DataFrame({
        "expert": ["Setup", "Neutral", "Lower", "Higher"],
        "p_exito": [0.99, 0.90, 0.58, 0.74],
        "playbook_state": ["setup", "disparado", "disparado", "disparado"],
        "direction": ["largo", "neutral", "corto", "largo"],
    })
    ranked = rank_predictions(rows)
    assert ranked["expert"].tolist() == ["Higher", "Lower", "Neutral", "Setup"]
    assert ranked["rank_probability"].notna().sum() == 2


def test_scenarios_match_only_the_same_partition_and_horizon():
    day = pd.Timestamp("2024-01-05")
    episodes = pd.DataFrame({
        "fold_id": ["F4"] * 3, "horizon_days": [7, 90, 7], "symbol": ["A"] * 3,
        "date": [day] * 3, "partition": ["validation", "validation", "reserved_validation"],
    })
    scenario = pd.DataFrame({
        "date": [day], "symbol": ["A"], "partition": ["validation"], "scenario_name": ["Lateral"],
    })
    assert match_predictions(episodes, scenario, "F4", 7)["scenario_name"].tolist() == ["Lateral"]


def test_returns_count_only_closed_operations_and_preserve_scenario():
    rows = pd.DataFrame({
        "expert": ["TrendExpert"] * 5, "technique": ["trend"] * 5,
        "scenario_name": ["Subida", "Subida", "Lateral", "Subida", "Subida"],
        "episode_return_R": [3, -1, 2, 99, 99],
        "outcome_status": ["resolved", "resolved", "resolved", "resolved", "censored"],
        "operated": [True, True, True, False, True],
        "episode_end_date": pd.to_datetime(["2024-02-01"] * 5),
    })
    table = summarize_returns(rows, by_scenario=True).set_index("scenario_name")
    assert table.loc["Subida", ["operations", "gains", "losses", "net", "mean"]].tolist() == [2, 3, -1, 2, 1]
    assert table.loc["Lateral", "net"] == 2
