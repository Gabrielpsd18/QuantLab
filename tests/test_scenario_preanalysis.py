import pandas as pd
import pytest

from src.meta_model.scenario_preanalysis import (
    SCENARIO_FEATURES,
    load_or_build_preanalysis,
    scenario_mixture_weights,
)


def make_preanalysis_data():
    contexts = []
    for scenario_id, center in [(0, 0.0), (1, 3.0)]:
        for index, offset in enumerate([-0.05, 0.0, 0.05]):
            contexts.append({
                "symbol": f"ASSET{index}",
                "date": pd.Timestamp("2022-01-01", tz="UTC") + pd.Timedelta(days=index),
                "scenario_id": scenario_id,
                "regime_state": 1,
                **{name: center + offset for name in SCENARIO_FEATURES},
            })
    history = []
    returns = {
        ("TrendExpert", 0): [.2, .3, -.1],
        ("ReversalExpert", 0): [-.5, -.2, -.1],
        ("TrendExpert", 1): [.1, -.2],
        ("ReversalExpert", 1): [.5, .4],
    }
    for (expert, scenario_id), results in returns.items():
        for index, value in enumerate(results):
            history.append({
                "symbol": f"ASSET{index}",
                "decision_dt": pd.Timestamp("2022-01-01", tz="UTC") + pd.Timedelta(days=index),
                "expert_name": expert,
                "scenario_id": scenario_id,
                "regime_state": 1,
                "outcome_status": "resolved",
                "episode_return_R_net": value,
            })
    return pd.DataFrame(contexts), pd.DataFrame(history)


def test_preanalysis_finds_soft_scenario_neighbors_and_weighted_specialist_history(tmp_path):
    contexts, history = make_preanalysis_data()
    artifact = tmp_path/"preanalysis"/"swing_3d.joblib"

    analyzer, matrix, reused = load_or_build_preanalysis(
        artifact, "swing_3d", contexts, history, min_cell_samples=2
    )
    analysis = analyzer.analyze(
        {name: 0.0 for name in SCENARIO_FEATURES},
        regime_state=1,
        detected_scenario=0,
    )

    assert not reused
    assert analysis["status"] == "supported"
    assert analysis["similar_scenarios"][0]["scenario_id"] == 0
    assert sum(row["influence"] for row in analysis["similar_scenarios"]) == pytest.approx(1.0)
    trend = next(row for row in analysis["specialists"] if row["expert_name"] == "TrendExpert")
    reversal = next(row for row in analysis["specialists"] if row["expert_name"] == "ReversalExpert")
    assert trend["hit_rate"] > reversal["hit_rate"]
    assert trend["mean_R"] > reversal["mean_R"]

    weights = scenario_mixture_weights(
        matrix, ["TrendExpert", "ReversalExpert"], analysis
    )
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["TrendExpert"] > weights["ReversalExpert"]

    _, _, reused_again = load_or_build_preanalysis(
        artifact, "swing_3d", contexts, history, min_cell_samples=2
    )
    assert reused_again

    changed_contexts = contexts.copy()
    changed_contexts.loc[0, "rsi_14"] += .1
    _, _, reused_after_context_change = load_or_build_preanalysis(
        artifact, "swing_3d", changed_contexts, history, min_cell_samples=2
    )
    assert not reused_after_context_change

    changed_history = history.copy()
    changed_history.loc[0, "episode_return_R_net"] += .1
    _, _, reused_after_outcome_change = load_or_build_preanalysis(
        artifact, "swing_3d", changed_contexts, changed_history, min_cell_samples=2
    )
    assert not reused_after_outcome_change


def test_preanalysis_falls_back_when_context_is_outside_training_support(tmp_path):
    contexts, history = make_preanalysis_data()
    analyzer, matrix, _ = load_or_build_preanalysis(
        tmp_path/"preanalysis.joblib",
        "swing_3d",
        contexts,
        history,
        min_cell_samples=2,
    )
    analysis = analyzer.analyze(
        {name: 100.0 for name in SCENARIO_FEATURES},
        regime_state=1,
        detected_scenario=0,
    )

    assert analysis["status"] == "outside_training_support"
    weights = scenario_mixture_weights(
        matrix, ["TrendExpert", "ReversalExpert"], analysis
    )
    assert weights == pytest.approx(
        matrix.compute_weights(["TrendExpert", "ReversalExpert"], 0, 1)
    )
