import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature_engine.momentum_features import rsi
from src.feature_engine.structure_features import (
    bars_since_pivot,
    divergence_features,
    pivot_points,
    support_resistance_zones,
)
from src.feature_engine.trend_features import directional_movement, higher_highs_lower_lows
from src.feature_engine.volatility_features import atr, rolling_percentile_rank


def _reference_pivots(high, low, window):
    index = high.index if isinstance(high, pd.Series) else pd.RangeIndex(len(high))
    high_values = np.asarray(high, dtype=float)
    low_values = np.asarray(low, dtype=float)
    pivot_high = np.full(len(high_values), np.nan)
    pivot_low = np.full(len(low_values), np.nan)
    for center in range(window, len(high_values) - window):
        high_window = high_values[center - window:center + window + 1]
        low_window = low_values[center - window:center + window + 1]
        if high_values[center] == high_window.max() and np.sum(high_window == high_values[center]) == 1:
            pivot_high[center + window] = high_values[center]
        if low_values[center] == low_window.min() and np.sum(low_window == low_values[center]) == 1:
            pivot_low[center + window] = low_values[center]
    return pd.DataFrame({"pivot_high": pivot_high, "pivot_low": pivot_low}, index=index)


def _reference_support_zones(pivot_highs, pivot_lows, close, tolerance):
    values = np.full((len(close), 4), np.nan)
    zones = []

    def add_pivot(price):
        for zone in zones:
            level = zone[0] / zone[1]
            if abs(price - level) / level <= tolerance:
                zone[0] += price
                zone[1] += 1
                return
        zones.append([price, 1.0])

    for index, current_close in enumerate(close.to_numpy()):
        if not np.isnan(pivot_highs.iloc[index]):
            add_pivot(pivot_highs.iloc[index])
        if not np.isnan(pivot_lows.iloc[index]):
            add_pivot(pivot_lows.iloc[index])
        if not zones or np.isnan(current_close) or current_close == 0:
            continue
        support_distance = np.inf
        resistance_distance = np.inf
        for total, count in zones:
            level = total / count
            relative_distance = (current_close - level) / current_close
            if level <= current_close and relative_distance < support_distance:
                support_distance = relative_distance
                values[index, 2] = count
            elif level > current_close and abs(relative_distance) < resistance_distance:
                resistance_distance = abs(relative_distance)
                values[index, 3] = count
        if support_distance < np.inf:
            values[index, 0] = support_distance
        if resistance_distance < np.inf:
            values[index, 1] = resistance_distance
    return pd.DataFrame(
        values,
        columns=[
            "sr_dist_support",
            "sr_dist_resistance",
            "sr_support_strength",
            "sr_resistance_strength",
        ],
        index=close.index,
    )


def _reference_divergence(high, low, oscillator, prefix, window, min_separation,
                          min_price_change, min_oscillator_change, max_age):
    n = len(oscillator)
    names = (
        "regular_bullish", "regular_bearish", "hidden_bullish",
        "hidden_bearish", "confirmed",
    )
    result = pd.DataFrame(
        {f"{prefix}_divergence_{name}": np.zeros(n) for name in names},
        index=oscillator.index,
    )
    result[f"{prefix}_divergence_price_delta_pct"] = 0.0
    result[f"{prefix}_divergence_oscillator_delta"] = 0.0
    result[f"{prefix}_divergence_pivot_distance"] = 0.0
    result[f"{prefix}_divergence_age_bars"] = np.nan
    pivots = _reference_pivots(high, low, window)
    oscillator_values = oscillator.to_numpy(dtype=float)
    points = {"high": [], "low": []}
    events = []

    for confirm_idx in range(n):
        center_idx = confirm_idx - window
        if center_idx < 0 or not np.isfinite(oscillator_values[center_idx]):
            continue
        for side, column in (("high", "pivot_high"), ("low", "pivot_low")):
            price = pivots[column].iloc[confirm_idx]
            if not np.isfinite(price):
                continue
            current = (center_idx, float(price), oscillator_values[center_idx])
            previous = next(
                (point for point in reversed(points[side])
                 if current[0] - point[0] >= min_separation),
                None,
            )
            points[side].append(current)
            if previous is None or abs(previous[1]) < 1e-12:
                continue
            price_delta = (current[1] - previous[1]) / abs(previous[1])
            oscillator_delta = current[2] - previous[2]
            if abs(price_delta) < min_price_change or abs(oscillator_delta) < min_oscillator_change:
                continue
            if side == "low":
                signal = (
                    "regular_bullish" if price_delta < 0 and oscillator_delta > 0
                    else "hidden_bullish" if price_delta > 0 and oscillator_delta < 0
                    else None
                )
            else:
                signal = (
                    "regular_bearish" if price_delta > 0 and oscillator_delta < 0
                    else "hidden_bearish" if price_delta < 0 and oscillator_delta > 0
                    else None
                )
            if signal is None:
                continue
            result.iloc[confirm_idx, result.columns.get_loc(f"{prefix}_divergence_{signal}")] = 1.0
            result.iloc[confirm_idx, result.columns.get_loc(f"{prefix}_divergence_confirmed")] = 1.0
            result.iloc[confirm_idx, result.columns.get_loc(f"{prefix}_divergence_price_delta_pct")] = price_delta
            result.iloc[confirm_idx, result.columns.get_loc(f"{prefix}_divergence_oscillator_delta")] = oscillator_delta
            result.iloc[confirm_idx, result.columns.get_loc(f"{prefix}_divergence_pivot_distance")] = current[0] - previous[0]
            events.append(confirm_idx)

    last_event = None
    for index in range(n):
        if index in events:
            last_event = index
        if last_event is not None and index - last_event <= max_age:
            result.iloc[index, result.columns.get_loc(f"{prefix}_divergence_age_bars")] = index - last_event
    return result


def test_optimized_indicators_match_their_previous_causal_definitions():
    rng = np.random.default_rng(42)
    index = pd.RangeIndex(100)
    close = pd.Series(100 + rng.normal(size=100).cumsum(), index=index)
    high = close + rng.uniform(0.1, 2.0, size=100)
    low = close - rng.uniform(0.1, 2.0, size=100)
    returns = pd.Series(rng.normal(size=100), index=index)
    returns.iloc[35] = np.nan

    expected_rank = returns.rolling(7, min_periods=7).apply(
        lambda values: np.sum(values <= values[-1]) / len(values), raw=True
    )
    np.testing.assert_allclose(
        rolling_percentile_rank(returns, lookback=7), expected_rank, equal_nan=True
    )

    expected_pivots = _reference_pivots(high, low, window=3)
    pd.testing.assert_frame_equal(pivot_points(high, low, window=3), expected_pivots)

    expected_hh = np.full(len(close), np.nan)
    expected_ll = np.full(len(close), np.nan)
    for t in range(10, len(close)):
        hh_count = 0
        for offset in range(t, t - 10, -1):
            if offset < 1 or high.iloc[offset] <= high.iloc[offset - 1]:
                break
            hh_count += 1
        expected_hh[t] = hh_count
        ll_count = 0
        for offset in range(t, t - 10, -1):
            if offset < 1 or low.iloc[offset] >= low.iloc[offset - 1]:
                break
            ll_count += 1
        expected_ll[t] = ll_count
    actual_hh = higher_highs_lower_lows(high, low, window=10)
    np.testing.assert_allclose(actual_hh["higher_highs_count"], expected_hh, equal_nan=True)
    np.testing.assert_allclose(actual_hh["lower_lows_count"], expected_ll, equal_nan=True)

    pivots = pd.Series([np.nan, 1.0, np.nan, np.nan, 2.0, np.nan], index=range(6))
    np.testing.assert_allclose(
        bars_since_pivot(pivots), [np.nan, 0, 1, 2, 0, 1], equal_nan=True
    )


def test_optimized_support_zones_and_divergences_match_previous_results():
    rng = np.random.default_rng(9)
    index = pd.RangeIndex(160)
    close = pd.Series(100 + rng.normal(size=160).cumsum(), index=index)
    high = close + rng.uniform(0.2, 2.0, size=160)
    low = close - rng.uniform(0.2, 2.0, size=160)
    oscillator = pd.Series(rng.uniform(10, 90, size=160), index=index)
    pivots = pivot_points(high, low, window=3)

    expected_zones = _reference_support_zones(
        pivots["pivot_high"], pivots["pivot_low"], close, tolerance=0.02
    )
    actual_zones = support_resistance_zones(
        pivots["pivot_high"], pivots["pivot_low"], close, tolerance=0.02
    )
    pd.testing.assert_frame_equal(actual_zones, expected_zones)

    expected_divergence = _reference_divergence(
        high, low, oscillator, "rsi", 3, 5, 0.001, 1.0, 10
    )
    actual_divergence = divergence_features(
        high,
        low,
        oscillator,
        prefix="rsi",
        window=3,
        min_pivot_separation=5,
        min_price_change_pct=0.001,
        min_oscillator_difference=1.0,
        max_age_bars=10,
    )
    pd.testing.assert_frame_equal(actual_divergence, expected_divergence)


def test_wilder_atr_rsi_and_directional_movement_remain_finite_and_aligned():
    rng = np.random.default_rng(17)
    index = pd.RangeIndex(250)
    close = pd.Series(100 + rng.normal(size=250).cumsum(), index=index)
    high = close + rng.uniform(0.1, 1.5, size=250)
    low = close - rng.uniform(0.1, 1.5, size=250)

    assert atr(high, low, close, period=14).index.equals(index)
    assert rsi(close, period=14).index.equals(index)
    movement = directional_movement(high, low, close, period=14)
    assert movement.index.equals(index)
    assert movement["adx"].notna().any()
    assert movement[["plus_di", "minus_di"]].notna().any().all()
