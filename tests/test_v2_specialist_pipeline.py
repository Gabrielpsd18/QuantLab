import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_specialist_models_v2 import run_walk_forward
from src.validation.splits import WalkForwardFold


def test_walk_forward_trains_from_prior_R_episodes_and_emits_oof(tmp_path):
    dates = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
    episodes = pd.DataFrame({
        "episode_id": [f"episode-{index}" for index in range(len(dates))],
        "symbol": "TESTUSDT",
        "expert": "TrendExpert",
        "horizon_days": 14,
        "decision_date": dates,
        "episode_end_date": dates + pd.Timedelta(days=2),
        "playbook_state": "disparado",
        "outcome_status": "resolved",
        "episode_return_R": [1.0 if index % 2 else -0.5 for index in range(len(dates))],
        "cost_fraction": 0.001,
        "plan": '{"invalidation": -0.03, "target": 0.06}',
        "adx_14": [24.0 + index % 10 for index in range(len(dates))],
        "sma_slope_20": 0.002,
        "dist_to_sma_20": 0.01,
        "dist_to_sma_50": 0.04,
        "dist_to_sma_200": 0.1,
        "macd_histogram": 0.01,
        "volume_relative_20": 1.2,
        "higher_highs_ratio_20": 0.6,
        "lower_lows_ratio_20": 0.2,
    })
    fold = WalkForwardFold("F1", "2020-12-31", "2021-01-01", "2021-12-31")

    predictions, metrics = run_walk_forward(
        episodes,
        tmp_path / "models",
        calibration_days=365,
        folds=(fold,),
    )

    assert not predictions.empty
    assert predictions["partition"].eq("validation").all()
    assert pd.to_datetime(predictions["decision_date"], utc=True).min().year == 2021
    assert metrics.iloc[0]["n_episodes"] > 0
    assert (tmp_path / "models" / "F1" / "TrendExpert_14d.pkl").is_file()
