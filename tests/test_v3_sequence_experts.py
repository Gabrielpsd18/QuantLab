import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from scripts.compare_specialist_architectures_v3 import _asset_folds, _purged_fold_splits
from src.experts.v3_sequence_models import (
    V3SequenceExpert,
    align_episode_sequences,
    fit_sequence_expert,
)


def test_sequence_alignment_uses_only_complete_contiguous_history():
    dates = pd.date_range("2025-01-01", periods=8, freq="h", tz="UTC")
    features = pd.DataFrame({
        "symbol": ["AAA"] * 7,
        "date": dates.delete(4),
        "feature": [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0],
    })
    episodes = pd.DataFrame({
        "symbol": ["AAA", "AAA"],
        "decision_date": [dates[5], dates[7]],
    })

    aligned, windows = align_episode_sequences(
        episodes,
        features,
        ["feature"],
        window_size=3,
        interval=pd.Timedelta(hours=1),
    )

    assert len(aligned) == 1
    np.testing.assert_array_equal(windows[0, :, 0], [5.0, 6.0, 7.0])


def test_tcn_and_gru_return_ordered_quantiles():
    values = torch.randn(4, 12, 3)
    for architecture in ("tcn", "gru"):
        model = V3SequenceExpert(input_size=3, architecture=architecture).eval()
        with torch.no_grad():
            logits, quantiles = model(values)
        assert logits.shape == (4,)
        assert quantiles.shape == (4, 3)
        assert torch.all(quantiles[:, 0] <= quantiles[:, 1])
        assert torch.all(quantiles[:, 1] <= quantiles[:, 2])


def test_sequence_expert_training_uses_calibration_for_early_stopping():
    rng = np.random.RandomState(9)
    train_windows = rng.normal(size=(36, 8, 3)).astype(np.float32)
    calibration_windows = rng.normal(size=(30, 8, 3)).astype(np.float32)
    train_returns = np.r_[np.ones(18), -np.ones(18)].astype(np.float32)
    calibration_returns = np.r_[np.ones(15), -np.ones(15)].astype(np.float32)
    model = V3SequenceExpert(input_size=3, architecture="gru", hidden_size=8, dropout=0.0)

    history = fit_sequence_expert(
        model,
        train_windows,
        train_returns,
        np.ones(len(train_returns), dtype=np.float32),
        calibration_windows,
        calibration_returns,
        np.ones(len(calibration_returns), dtype=np.float32),
        epochs=2,
        batch_size=12,
        patience=2,
    )

    assert 1 <= history["best_epoch"] <= 2
    assert len(history["calibration_loss"]) == 2


def test_unseen_asset_splits_are_disjoint_and_purged_at_time_boundaries():
    dates = pd.date_range("2025-01-01", periods=20, freq="D", tz="UTC")
    rows = []
    for symbol in ("A", "B", "C", "D"):
        for index, decision_date in enumerate(dates):
            rows.append({
                "symbol": symbol,
                "decision_date": decision_date,
                "exit_date": decision_date + pd.Timedelta(hours=1),
                "outcome_status": "resolved",
                "episode_return_R_net": 1.0 if index % 2 else -1.0,
            })
    episodes = pd.DataFrame(rows)
    folds = _asset_folds(episodes["symbol"], n_folds=2)
    unseen_assets = folds[0]
    train_cut = dates[10]
    calibration_cut = dates[15]
    train, calibration, test = _purged_fold_splits(
        episodes,
        unseen_assets,
        train_cut,
        calibration_cut,
    )

    train_assets = set(train["symbol"])
    calibration_assets = set(calibration["symbol"])
    test_assets = set(test["symbol"])
    assert train_assets.isdisjoint(test_assets)
    assert calibration_assets.isdisjoint(test_assets)
    assert set(test_assets) == set(unseen_assets)
    assert pd.to_datetime(train["exit_date"], utc=True).max() < train_cut
    assert pd.to_datetime(calibration["exit_date"], utc=True).max() < calibration_cut
    assert pd.to_datetime(test["decision_date"], utc=True).min() >= calibration_cut
