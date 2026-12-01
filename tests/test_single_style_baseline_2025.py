import pandas as pd
import pytest

from scripts import evaluate_single_style_baseline_2025 as baseline
from src.meta_model.research_v3 import SCALES


def test_compare_style_portfolios_uses_best_active_style():
    predictions = pd.DataFrame({
        "style": list(SCALES),
        "entry_date": pd.date_range("2025-01-01", periods=len(SCALES), tz="UTC"),
    })
    pnl_by_style = {
        "tactical": -1_700.,
        "swing_short": -500.,
        "swing_positional": 0.,
        "swing_3d": 0.,
        "swing_7d": 0.,
    }

    def portfolio_runner(frame):
        pnl = (
            -3_000.
            if frame["style"].nunique() > 1
            else pnl_by_style[frame["style"].iloc[0]]
        )
        equity = pd.DataFrame({"equity": [10_000., 10_000. + pnl]})
        trades = pd.DataFrame({"pnl": [pnl]}) if pnl else pd.DataFrame({"pnl": []})
        return equity, trades

    result = baseline.compare_style_portfolios(predictions, portfolio_runner)

    assert result["best_active_single_style"] == "swing_short"
    assert result["orchestrator_minus_best_single_style"]["net_pnl_usdt"] == -2_500.
    assert not result["orchestrator_minus_best_single_style"]["orchestrator_outperformed"]


def test_technique_weighted_index_matches_absolute_net_weight_formula(tmp_path, monkeypatch):
    episode_dir = tmp_path/"data/episodes/independent_v3"
    episode_dir.mkdir(parents=True)
    monkeypatch.setattr(baseline, "load_reserved_assets", lambda: ["BTCUSDT"])
    episodes = pd.DataFrame({
        "symbol": ["BTCUSDT"] * 3,
        "expert_name": ["Technique1", "Technique2", "Technique3"],
        "decision_date": pd.to_datetime(["2025-02-01"] * 3, utc=True),
        "exit_date": pd.to_datetime(["2025-02-02"] * 3, utc=True),
        "outcome_status": ["resolved"] * 3,
        "episode_return_R_net": [10., 5., -2.],
    })
    for style in SCALES:
        episodes.to_parquet(episode_dir/f"v3_episodes_{style}.parquet")

    result = baseline.technique_weighted_index(tmp_path, 2025)
    tactical = result["styles"]["tactical"]

    assert tactical["resolved_episodes"] == 3
    assert tactical["weighted_index_R"] == pytest.approx((100 + 25 - 4) / 17)
    weights = {row["expert_name"]: row["weight_pct"] for row in tactical["techniques"]}
    assert weights == pytest.approx({
        "Technique1": 100 * 10 / 17,
        "Technique2": 100 * 5 / 17,
        "Technique3": 100 * 2 / 17,
    })
    assert result["weights_use_evaluation_year"]
