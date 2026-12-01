import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.splits import (
    FinalTestGuard,
    WalkForwardFold,
    overlap_sample_weights,
    split_episode_fold,
    split_train_calibration,
)


def _episodes():
    return pd.DataFrame([
        ("a", "BTCUSDT", "2019-01-01", "2019-01-05"),
        ("b", "ETHUSDT", "2020-12-01", "2020-12-20"),
        ("c", "ETHUSDT", "2020-12-28", "2021-01-03"),
        ("d", "BTCUSDT", "2021-02-01", "2021-02-05"),
        ("e", "RESERVED", "2021-02-02", "2021-02-06"),
    ], columns=["episode_id", "symbol", "decision_date", "episode_end_date"])


def test_global_fold_purges_crossing_labels_and_excludes_reserved_training():
    fold = WalkForwardFold("F1", "2020-12-31", "2021-01-01", "2021-12-31")
    split = split_episode_fold(
        _episodes(),
        fold,
        reserved_assets=["RESERVED"],
        embargo_days=7,
    )

    assert split["train"]["episode_id"].tolist() == ["a", "b"]
    assert split["validation"]["episode_id"].tolist() == ["d"]
    assert split["reserved_validation"]["episode_id"].tolist() == ["e"]


def test_overlap_weights_are_symmetric_and_calibration_is_chronological():
    rows = pd.DataFrame({
        "symbol": ["A", "A", "A"],
        "expert": ["X"] * 3,
        "horizon_days": [7] * 3,
        "decision_date": ["2020-01-01", "2020-01-05", "2020-01-20"],
        "episode_end_date": ["2020-01-10", "2020-01-15", "2020-01-25"],
    }, index=[4, 8, 10])
    weights = overlap_sample_weights(rows)
    assert weights.loc[4] == 0.5
    assert weights.loc[8] == 0.5
    assert weights.loc[10] == 1.0

    calibration_rows = pd.DataFrame({
        "decision_date": pd.date_range("2020-01-01", periods=800, freq="D"),
        "episode_end_date": pd.date_range("2020-01-01", periods=800, freq="D"),
    })
    result = split_train_calibration(calibration_rows, calibration_days=100)
    assert result["fit"]["decision_date"].max() < result["calibration"]["decision_date"].min()


def test_final_test_guard_requires_confirmation_and_consumes_once(tmp_path):
    test = pd.DataFrame({"episode_id": ["one", "two"]})
    guard = FinalTestGuard(tmp_path / "final_test.json")

    with pytest.raises(PermissionError):
        guard.consume(test, "model-v1")
    digest = guard.consume(test, "model-v1", confirmed=True)
    assert len(digest) == 64
    with pytest.raises(RuntimeError):
        guard.consume(test, "model-v1", confirmed=True)
