import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.forecasting import (
    ForecastBaselineProvider,
    ForecastEngine,
    ForecastRequest,
    build_forecast_target_frame,
    evaluate_forecast_provider,
)


def _raw_market_frame(days=1096):
    rng = np.random.default_rng(814)
    dates = pd.date_range("2020-01-01", periods=days, freq="D", tz="UTC")
    rows = []
    for symbol in ("AUSDT", "BUSDT", "CUSDT", "DUSDT"):
        returns = rng.normal(0.0005, 0.03, size=len(dates))
        close = 100.0 * np.exp(np.cumsum(returns))
        volatility = pd.Series(returns).rolling(20, min_periods=5).std()
        for date, price, ret, vol in zip(dates, close, returns, volatility):
            rows.append({
                "date": date,
                "symbol": symbol,
                "close": price,
                "log_return": ret,
                "momentum": ret,
                "volatility": vol,
                "is_imputed_gap": False,
            })
    return pd.DataFrame(rows)


def test_target_builder_uses_exact_future_date_and_excludes_imputed_endpoints():
    dates = pd.date_range("2024-01-01", periods=18, freq="D", tz="UTC")
    frame = pd.DataFrame({
        "date": dates,
        "symbol": "AUSDT",
        "close": np.arange(100.0, 118.0),
        "log_return": 0.01,
        "signal": 0.5,
        "is_imputed_gap": [False] * 10 + [True] + [False] * 7,
    })

    targets = build_forecast_target_frame(
        frame,
        7,
        feature_cols=["signal"],
    )

    assert targets.loc[7, "target_end_date"] == dates[14]
    assert targets.loc[7, "target_log_return"] == pytest.approx(
        np.log(114.0 / 107.0)
    )
    assert pd.isna(targets.loc[3, "target_log_return"])


def test_provider_is_temporally_calibrated_and_connects_to_forecast_engine():
    features = ("momentum", "volatility")
    labeled = build_forecast_target_frame(
        _raw_market_frame(days=1103),
        7,
        feature_cols=features,
    )
    calibration_start = pd.Timestamp("2022-01-01", tz="UTC")
    training = labeled.loc[
        (labeled["date"] < calibration_start)
        & (labeled["target_end_date"] < calibration_start)
    ]
    calibration = labeled.loc[
        (labeled["date"] >= calibration_start)
        & (labeled["date"] <= pd.Timestamp("2022-12-31", tz="UTC"))
        & (labeled["target_end_date"] <= pd.Timestamp("2022-12-31", tz="UTC"))
    ]
    provider = ForecastBaselineProvider(7, feature_cols=features).fit(
        training,
        calibration,
    )
    first = labeled.loc[labeled["date"] == pd.Timestamp("2023-01-01", tz="UTC")].iloc[0]
    estimate = provider.estimate(
        symbol=first["symbol"],
        decision_date=pd.Timestamp("2023-01-01", tz="UTC"),
        spot_price=float(first["close"]),
        features={
            name: float(first[name])
            for name in features
        },
    )
    result = ForecastEngine().forecast(ForecastRequest(
        symbol=first["symbol"],
        decision_date=pd.Timestamp("2023-01-01", tz="UTC"),
        horizon_days=7,
        spot_price=float(first["close"]),
        orchestration_decision="single_expert",
        aggregate_estimate=estimate,
    ))

    assert estimate.training_data_end < estimate.calibration_data_end
    assert estimate.calibration_data_end < result.decision_date
    assert estimate.calibration_observations >= 30
    assert estimate.calibration_date_blocks >= 6
    assert result.status == "forecast"
    assert result.forecast.distribution_kind == "conditional"
    assert result.forecast.price_quantiles["p10"] <= result.forecast.price_quantiles["p90"]


def test_provider_rejects_reserved_2025_data():
    frame = _raw_market_frame(days=1096)
    frame.loc[0, "date"] = pd.Timestamp("2025-01-01", tz="UTC")

    with pytest.raises(ValueError, match="2025"):
        build_forecast_target_frame(
            frame,
            7,
            feature_cols=("momentum", "volatility"),
        )


def test_walk_forward_evaluation_rejects_reserved_2025_rows():
    frame = pd.DataFrame({
        "date": [pd.Timestamp("2025-01-01", tz="UTC")],
        "symbol": ["AUSDT"],
        "close": [100.0],
        "signal": [0.1],
    })

    with pytest.raises(ValueError, match="2025"):
        evaluate_forecast_provider(
            frame,
            horizons=(7,),
            folds=(),
            feature_cols=("signal",),
            reserved_assets=("AUSDT",),
        )
