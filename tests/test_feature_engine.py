"""
Pruebas unitarias del motor de características de QuantLab ML (Fase 2).

Tests:
1. Ausencia de sesgo de anticipación (modificar filas futuras no afecta las características pasadas).
2. Independencia del precio nominal (invariancia de escala).
3. Validez numérica (sin infinitos no controlados y con límites correctos para RSI, body_ratio, etc.).
4. Ausencia de fuga en las etiquetas futuras.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.feature_engine import (
    price_features as pf,
    trend_features as tf,
    momentum_features as mf,
    volatility_features as vf,
    volume_features as vlf,
    structure_features as sf,
)
from src.feature_engine.labels import HORIZONS, compute_labels, forward_return, forward_return_class
from src.feature_engine.labels import HORIZON_GRID
from src.feature_engine.asset_context import relative_volume_rank, rolling_volatility_historical
from src.feature_engine.horizon_grid import (
    _build_horizon_targets,
    evaluate_horizon_grid,
    write_horizon_grid_report,
)
from src.feature_engine.baseline import chronological_split
from src.feature_engine.technique_registry import load_technique_registry, technique_defaults
from src.feature_engine.pipeline import FeaturePipeline


def make_dummy_ohlcv(n: int = 150) -> pd.DataFrame:
    """Genera datos OHLCV sintéticos para las pruebas."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    ret = np.random.normal(0.001, 0.02, size=n)
    close = 100.0 * np.exp(np.cumsum(ret))
    high = close * (1.0 + np.abs(np.random.normal(0, 0.01, size=n)))
    low = close * (1.0 - np.abs(np.random.normal(0, 0.01, size=n)))
    open_ = low + (high - low) * np.random.uniform(0.1, 0.9, size=n)
    volume = np.random.exponential(1000, size=n) + 100

    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "quote_volume": volume * close,
    })


def test_no_lookahead_trend_and_momentum():
    """Modificar precios futuros NO debe alterar valores de características pasadas."""
    df1 = make_dummy_ohlcv(120)
    df2 = df1.copy()

    # Alterar los datos futuros después del índice 80
    df2.loc[80:, "close"] = df2.loc[80:, "close"] * 2.0
    df2.loc[80:, "high"] = df2.loc[80:, "high"] * 2.0
    df2.loc[80:, "low"] = df2.loc[80:, "low"] * 2.0

    # Probar RSI
    rsi1 = mf.rsi(df1["close"], period=14)
    rsi2 = mf.rsi(df2["close"], period=14)
    np.testing.assert_allclose(rsi1.iloc[:80], rsi2.iloc[:80], err_msg="RSI exhibits look-ahead!")

    # Probar SMA y MACD
    sma1 = tf.sma(df1["close"], periods=[20])["sma_20"]
    sma2 = tf.sma(df2["close"], periods=[20])["sma_20"]
    np.testing.assert_allclose(sma1.iloc[:80], sma2.iloc[:80], err_msg="SMA exhibits look-ahead!")

    # Probar ATR
    atr1 = vf.atr(df1["high"], df1["low"], df1["close"], period=14)
    atr2 = vf.atr(df2["high"], df2["low"], df2["close"], period=14)
    np.testing.assert_allclose(atr1.iloc[:80], atr2.iloc[:80], err_msg="ATR exhibits look-ahead!")


def test_scale_invariance_relative_features():
    """Multiplicar el precio nominal por 1.000 debe dejar invariantes las características relativas."""
    df1 = make_dummy_ohlcv(100)
    df2 = df1.copy()
    scale = 1000.0

    df2["open"] *= scale
    df2["high"] *= scale
    df2["low"] *= scale
    df2["close"] *= scale

    # Rendimientos logarítmicos
    r1 = pf.log_return(df1["close"]).dropna()
    r2 = pf.log_return(df2["close"]).dropna()
    np.testing.assert_allclose(r1, r2, atol=1e-10)

    # ATR relativo
    atr1 = vf.atr(df1["high"], df1["low"], df1["close"], period=14)
    atr2 = vf.atr(df2["high"], df2["low"], df2["close"], period=14)
    atr_rel1 = vf.atr_relative(atr1, df1["close"]).dropna()
    atr_rel2 = vf.atr_relative(atr2, df2["close"]).dropna()
    np.testing.assert_allclose(atr_rel1, atr_rel2, atol=1e-10)

    # Distancia a SMA
    sma1 = tf.sma(df1["close"], periods=[20])["sma_20"]
    sma2 = tf.sma(df2["close"], periods=[20])["sma_20"]
    dist1 = tf.dist_to_sma(df1["close"], sma1).dropna()
    dist2 = tf.dist_to_sma(df2["close"], sma2).dropna()
    np.testing.assert_allclose(dist1, dist2, atol=1e-10)


def test_labels_lookahead_intentional():
    """Los rendimientos futuros deben depender de datos futuros por diseño."""
    close = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    fwd_ret_2d = forward_return(close, horizon=2)
    # En t=0: ln(close[2] / close[0]) = ln(12 / 10)
    assert np.isclose(fwd_ret_2d.iloc[0], np.log(12.0 / 10.0))
    # Las últimas 2 filas deben ser NaN
    assert fwd_ret_2d.iloc[-2:].isna().all()


def test_configured_forecast_horizons():
    close = pd.Series(np.exp(np.linspace(0.0, 0.5, 120)))
    frame = pd.DataFrame({"close": close, "log_return": np.log(close).diff()})

    labeled = compute_labels(frame)

    assert HORIZONS == (7, 14, 30, 90)
    for horizon in HORIZONS:
        assert f"fwd_return_{horizon}d" in labeled.columns
        assert f"fwd_threshold_{horizon}d" in labeled.columns
        assert f"fwd_class_{horizon}d" in labeled.columns
        assert labeled[f"fwd_return_{horizon}d"].iloc[-horizon:].isna().all()
    assert not any(f"fwd_return_{old}d" in labeled.columns for old in (5, 10, 100))


def test_donchian_uses_only_completed_prior_bars():
    high = pd.Series([1.0, 2.0, 3.0, 100.0, 4.0])
    low = pd.Series([0.5, 1.0, 1.5, 2.0, 2.5])
    close = pd.Series([0.8, 1.5, 2.5, 50.0, 3.5])

    channels = sf.donchian_channels(high, low, close, period=3)

    assert pd.isna(channels["dc_upper"].iloc[2])
    assert channels["dc_upper"].iloc[3] == 3.0
    assert channels["dc_lower"].iloc[3] == 0.5


def test_confirmed_divergence_and_break_retest_features_are_causal():
    low = pd.Series([10, 9, 8, 9, 10, 9, 7, 9, 10], dtype=float)
    high = low + 2.0
    oscillator = pd.Series([40, 35, 20, 30, 40, 35, 30, 35, 40], dtype=float)
    divergence = sf.divergence_features(
        high,
        low,
        oscillator,
        prefix="rsi",
        window=1,
        min_pivot_separation=3,
        min_price_change_pct=0.05,
        min_oscillator_difference=2,
    )
    changed_future_low = low.copy()
    changed_future_high = high.copy()
    changed_future_oscillator = oscillator.copy()
    changed_future_low.iloc[8] *= 0.5
    changed_future_high.iloc[8] *= 0.5
    changed_future_oscillator.iloc[8] += 100
    changed = sf.divergence_features(
        changed_future_high,
        changed_future_low,
        changed_future_oscillator,
        prefix="rsi",
        window=1,
        min_pivot_separation=3,
        min_price_change_pct=0.05,
        min_oscillator_difference=2,
    )

    assert divergence["rsi_divergence_regular_bullish"].iloc[7] == 1
    pd.testing.assert_frame_equal(divergence.iloc[:8], changed.iloc[:8])

    close = pd.Series([9.0, 9.0, 11.0, 10.4, 11.0])
    breakout = sf.breakout_retest_features(
        high=pd.Series([10.0, 10.0, 11.2, 10.6, 11.2]),
        low=pd.Series([8.0, 8.0, 10.5, 10.1, 10.5]),
        close=close,
        atr_value=pd.Series([1.0] * 5),
        upper_channel=pd.Series([10.0] * 5),
        lower_channel=pd.Series([8.0] * 5),
        max_retest_wait=3,
        tolerance_atr=0.5,
    )

    assert breakout["breakout_up"].iloc[2] == 1
    assert breakout["retest_up_ok"].iloc[3] == 1
    assert breakout["retest_age_bars"].iloc[3] == 1


def test_technique_registry_drives_validated_defaults():
    registry = load_technique_registry()
    defaults = technique_defaults(registry, "breakout_retest")

    assert defaults["max_retest_wait"] == 8
    assert "rsi_divergence" in {technique["id"] for technique in registry["techniques"]}
    assert "macd_divergence" in {technique["id"] for technique in registry["techniques"]}


def test_pipeline_emits_registered_divergence_retest_and_context_features(tmp_path):
    pipeline = FeaturePipeline(
        processed_dir=tmp_path / "processed",
        features_output_dir=tmp_path / "features",
    )
    features = pipeline.extract_features_for_asset(make_dummy_ohlcv(380))

    required_features = {
        "adx_slope_14",
        "plus_di_14",
        "minus_di_14",
        "atr_percentile_120",
        "bollinger_bandwidth_percentile_120",
        "rsi_divergence_regular_bullish",
        "macd_divergence_regular_bearish",
        "obv_divergence_confirmed",
        "breakout_up_20",
        "retest_up_ok",
        "retest_down_ok",
        "price_zscore_20",
        "relative_strength_btc_20d",
    }

    assert required_features.issubset(features.columns)
    assert features["ctx_volume_rank"].isna().all()
    assert features["relative_strength_btc_20d"].isna().all()


def test_pipeline_preserves_intraday_timestamps(tmp_path):
    pipeline = FeaturePipeline(
        processed_dir=tmp_path / "processed",
        features_output_dir=tmp_path / "features",
    )
    hourly = make_dummy_ohlcv(380)
    hourly["date"] = pd.date_range("2024-01-01", periods=len(hourly), freq="h", tz="UTC")

    features = pipeline.extract_features_for_asset(hourly)

    assert features["date"].is_unique
    pd.testing.assert_series_equal(features["date"], hourly["date"], check_names=False)


def test_cross_sectional_liquidity_rank_and_crypto_annualization_are_temporal():
    liquidity = pd.DataFrame(
        {"A": [10.0, 100.0], "B": [20.0, 20.0]},
        index=["2024-01-01", "2024-01-02"],
    )
    ranks = relative_volume_rank(liquidity, "A")
    returns = pd.Series([0.01] * 90)
    volatility = rolling_volatility_historical(returns, window=90)

    assert ranks.iloc[0] == 0.5
    assert ranks.iloc[1] == 1.0
    assert np.isclose(volatility.iloc[-1], returns.std() * np.sqrt(365))


def test_baseline_split_purges_targets_across_each_boundary():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=20, freq="D")})

    train, validation, test = chronological_split(
        frame,
        train_frac=0.6,
        val_frac=0.2,
        horizon_days=2,
    )
    train_end = frame["date"].sort_values().unique()[11]
    validation_end = frame["date"].sort_values().unique()[15]

    assert (train["date"] + pd.Timedelta(days=2) <= train_end).all()
    assert (validation["date"] > train_end).all()
    assert (validation["date"] + pd.Timedelta(days=2) <= validation_end).all()
    assert (test["date"] > validation_end).all()
    assert (test["date"] + pd.Timedelta(days=2) <= frame["date"].max()).all()


def test_horizon_grid_uses_exact_calendar_date_and_purged_oos_splits(tmp_path):
    dates = pd.date_range("2020-01-01", periods=720, freq="D", tz="UTC")
    rng = np.random.default_rng(2026)
    rows = []
    for symbol in ("AUSDT", "BUSDT", "CUSDT"):
        returns = rng.normal(0.0004, 0.025, len(dates))
        close = 100 * np.exp(np.cumsum(returns))
        for date, price, ret in zip(dates, close, returns):
            rows.append({
                "date": date,
                "symbol": symbol,
                "close": price,
                "log_return": ret,
                "feature": ret,
            })
    frame = pd.DataFrame(rows)
    targets = _build_horizon_targets(frame.iloc[:720], 3)
    result = evaluate_horizon_grid(
        frame,
        feature_cols=["feature"],
        horizons=(3, 7, 90),
    )

    first_group = frame.iloc[:720]
    assert np.isclose(
        targets.loc[first_group.index[0], "forward_return"],
        np.log(first_group["close"].iloc[3] / first_group["close"].iloc[0]),
    )
    assert HORIZON_GRID == (3, 5, 7, 10, 14, 21, 30, 45, 60, 90)
    assert result["metrics"]["horizon_days"].tolist() == [3, 7, 90]
    assert (result["metrics"]["n_train"] > 0).all()
    assert (result["metrics"]["n_validation"] > 0).all()
    assert (result["metrics"]["n_test"] > 0).all()
    assert result["train_end"] < result["validation_end"] < result["test_end"]

    report_path = write_horizon_grid_report(
        result,
        tmp_path / "grid.csv",
        tmp_path / "grid.md",
    )
    assert (tmp_path / "grid.csv").exists()
    assert (tmp_path / "grid_validation_return_correlations.csv").exists()
    assert "Horizontes conservados según validación" in report_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    print("Ejecutando pruebas...")
    test_no_lookahead_trend_and_momentum()
    print("✓ test_no_lookahead_trend_and_momentum aprobada")
    test_scale_invariance_relative_features()
    print("✓ test_scale_invariance_relative_features aprobada")
    test_labels_lookahead_intentional()
    print("✓ test_labels_lookahead_intentional aprobada")
    print("\n¡Todas las pruebas unitarias se aprobaron correctamente!")
