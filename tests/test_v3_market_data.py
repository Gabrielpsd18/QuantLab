import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_engine.collectors.binance_futures_collector import (
    BinanceFuturesCollector,
    INTERVAL_MS,
)
from src.data_engine.multiscale_consolidator import ALL_V3_SYMBOLS, MultiscaleConsolidator
from src.data_engine.validators.multiscale_validator import MultiscaleQualityValidator
from src.feature_engine.derivatives_features import compute_funding_features
from src.feature_engine.multiscale_pipeline import MultiscaleFeaturePipeline


def _candles(interval, opens):
    rows = []
    for open_time in opens:
        rows.append({
            "open_time": open_time,
            "close_time": open_time + INTERVAL_MS[interval] - 1,
            "date": pd.to_datetime(open_time, unit="ms", utc=True),
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 101.0,
            "volume": 10.0,
            "symbol": "TESTUSDT",
            "interval": interval,
            "market_type": "binance_usdt_m_futures",
        })
    return pd.DataFrame(rows)


def test_futures_history_download_paginates_until_last_page(monkeypatch):
    collector = BinanceFuturesCollector(base_urls=["https://example.invalid"])
    interval_ms = INTERVAL_MS["1h"]
    first_open = 1_700_000_000_000 // interval_ms * interval_ms
    expected_opens = [first_open + i * interval_ms for i in range(3)]
    calls = []

    def fake_fetch(symbol, interval, start_time_ms, end_time_ms, limit):
        calls.append(start_time_ms)
        remaining = [value for value in expected_opens if value >= start_time_ms]
        return _candles(interval, remaining[:limit])

    monkeypatch.setattr(collector, "fetch_klines", fake_fetch)
    history = collector.fetch_klines_history(
        "TESTUSDT",
        "1h",
        start_time_ms=0,
        end_time_ms=expected_opens[-1] + interval_ms - 1,
        page_size=2,
    )

    assert history["open_time"].tolist() == expected_opens
    assert calls == [0, expected_opens[2]]


def test_futures_collector_supports_three_day_and_utc_week_bars():
    assert INTERVAL_MS["3d"] == 3 * INTERVAL_MS["1d"]
    assert INTERVAL_MS["1w"] == 7 * INTERVAL_MS["1d"]


def test_offline_futures_loader_never_labels_spot_daily_as_intraday(tmp_path):
    spot_dir = tmp_path / "raw" / "crypto"
    spot_dir.mkdir(parents=True)
    pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"),
        "open": [100.0] * 5,
        "high": [102.0] * 5,
        "low": [98.0] * 5,
        "close": [101.0] * 5,
        "volume": [10.0] * 5,
        "interval": ["1d"] * 5,
    }).to_csv(spot_dir / "TESTUSDT.csv", index=False)
    consolidator = MultiscaleConsolidator(data_root=tmp_path, symbols=["TESTUSDT"])

    assert consolidator.fetch_or_load_series("TESTUSDT") == {}
    assert not (tmp_path / "raw" / "futures" / "15m" / "TESTUSDT.parquet").exists()


def test_unverified_legacy_parquet_is_never_used_as_futures(tmp_path):
    consolidator = MultiscaleConsolidator(data_root=tmp_path, symbols=["TESTUSDT"])
    path = tmp_path / "raw" / "futures" / "1d" / "TESTUSDT.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC"),
        "interval": ["1d", "1d"],
        "open": [100.0, 100.0],
        "high": [102.0, 102.0],
        "low": [98.0, 98.0],
        "close": [101.0, 101.0],
        "volume": [10.0, 10.0],
    }).to_parquet(path, index=False)

    with pytest.raises(ValueError, match="no acredita procedencia"):
        consolidator._read_series(path, "TESTUSDT", "1d")
    assert consolidator._read_series(path, "TESTUSDT", "1d", allow_unverified=True).empty


def test_funding_loaders_parse_mixed_fractional_second_timestamps(tmp_path):
    funding_path = tmp_path / "raw" / "funding" / "TESTUSDT_funding.csv"
    funding_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "date": [
            "2026-06-08 08:00:00+00:00",
            "2026-06-08 16:00:00.005000+00:00",
        ],
        "symbol": ["TESTUSDT", "TESTUSDT"],
        "funding_rate": [0.0001, -0.0001],
    }).to_csv(funding_path, index=False)
    consolidator = MultiscaleConsolidator(data_root=tmp_path, symbols=["TESTUSDT"])
    collector = BinanceFuturesCollector(output_dir=tmp_path)

    loaded_by_consolidator = consolidator.fetch_or_load_funding("TESTUSDT", [])
    loaded_by_collector = collector.load_or_synthesize_funding("TESTUSDT", [])
    expected = pd.Series(
        pd.to_datetime(
            ["2026-06-08 08:00:00+00:00", "2026-06-08 16:00:00.005000+00:00"],
            format="mixed",
            utc=True,
        ),
        name="date",
    )

    pd.testing.assert_series_equal(loaded_by_consolidator["date"], expected)
    pd.testing.assert_series_equal(loaded_by_collector["date"], expected)


def test_funding_features_merge_millisecond_bars_with_microsecond_rates():
    bars = pd.DataFrame({
        "date": pd.to_datetime(
            [1780905600000, 1780909200000], unit="ms", utc=True
        ),
    })
    funding = pd.DataFrame({
        "date": pd.to_datetime(
            ["2026-06-08 08:00:00+00:00", "2026-06-08 08:00:00.005000+00:00"],
            format="mixed",
            utc=True,
        ),
        "funding_rate": [0.0001, 0.0002],
    })

    features = compute_funding_features(bars, funding_df=funding)

    assert features["funding_rate_last"].tolist() == [0.0001, 0.0002]


def test_v3_feature_builder_rejects_unverified_or_mislabeled_input(tmp_path):
    pipeline = MultiscaleFeaturePipeline(features_output_dir=tmp_path / "features")
    raw = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"),
        "interval": ["1h", "1h"],
        "market_type": ["binance_usdt_m_futures"] * 2,
    })
    with pytest.raises(ValueError, match="temporalidades"):
        pipeline.process_asset_features("TESTUSDT", raw, timeframe="4h")
    with pytest.raises(ValueError, match="procedencia verificada"):
        pipeline.process_asset_features(
            "TESTUSDT", raw.drop(columns="market_type"), timeframe="1h"
        )


def test_multiscale_validator_flags_misaligned_candles_and_checks_aggregation(tmp_path):
    validator = MultiscaleQualityValidator(reports_dir=tmp_path / "reports")
    misaligned = _candles("1h", [1_700_000_000_000 + 15 * 60 * 1000])
    validation = validator.validate_series("TESTUSDT", misaligned, "1h")
    assert validation["status"] == "WARNING"
    assert validation["misaligned_bars"] == 1
    assert validation["mismatch_dates"] == [misaligned.date.iloc[0].isoformat()]

    start_hour = 1_700_000_000_000 // INTERVAL_MS["1h"] * INTERVAL_MS["1h"]
    invalid_ohlc = _candles("1h", [start_hour])
    invalid_ohlc.loc[0, "high"] = 90.0
    ohlc_validation = validator.validate_series("TESTUSDT", invalid_ohlc, "1h")
    assert ohlc_validation["mismatch_dates"] == [invalid_ohlc.date.iloc[0].isoformat()]

    gapped = _candles("1h", [start_hour, start_hour + 2 * INTERVAL_MS["1h"]])
    gap_validation = validator.validate_series("TESTUSDT", gapped, "1h")
    assert gap_validation["status"] == "WARNING"
    assert gap_validation["missing_bars_in_grid"] == 1

    start = 1_700_000_000_000 // INTERVAL_MS["4h"] * INTERVAL_MS["4h"]
    hourly = _candles("1h", [start + i * INTERVAL_MS["1h"] for i in range(4)])
    four_hour = pd.DataFrame([{
        "date": pd.to_datetime(start, unit="ms", utc=True),
        "open": 100.0,
        "high": 102.0,
        "low": 98.0,
        "close": 101.0,
        "volume": 40.0,
    }])
    consistency = validator.validate_cross_consistency(
        hourly, four_hour, "TESTUSDT", source_tf="1h", target_tf="4h"
    )
    assert consistency["cross_consistency"] == "PASS"
    assert consistency["common_bars_checked"] == 1


def test_multiscale_validator_checks_three_day_and_monday_utc_week_bars(tmp_path):
    validator = MultiscaleQualityValidator(reports_dir=tmp_path / "reports")
    daily_dates = pd.date_range("2024-01-01", periods=21, freq="D", tz="UTC")
    daily = pd.DataFrame({
        "date": daily_dates,
        "open": 100.0,
        "high": 102.0,
        "low": 98.0,
        "close": 101.0,
        "volume": 10.0,
    })
    from src.data_engine.validators.multiscale_validator import _interval_bucket_starts
    three_day_buckets = _interval_bucket_starts(pd.DatetimeIndex(daily.date), "3d")
    weekly_buckets = _interval_bucket_starts(pd.DatetimeIndex(daily.date), "1w")
    aggregation = {
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }
    three_day = daily.set_index("date").groupby(three_day_buckets).agg(aggregation).rename_axis("date").reset_index()
    weekly = daily.set_index("date").groupby(weekly_buckets).agg(aggregation).rename_axis("date").reset_index()

    assert validator.validate_series("TEST", three_day, "3d")["status"] == "PASS"
    assert validator.validate_series("TEST", weekly, "1w")["status"] == "PASS"
    shifted_three_day = three_day.copy()
    shifted_three_day.loc[2, "date"] += pd.Timedelta(days=1)
    shifted_check = validator.validate_series("TEST", shifted_three_day, "3d")
    assert shifted_check["status"] == "WARNING"
    assert shifted_three_day.date.iloc[2].isoformat() in shifted_check["mismatch_dates"]
    three_day_check = validator.validate_cross_consistency(
        daily, three_day, "TEST", source_tf="1d", target_tf="3d"
    )
    weekly_check = validator.validate_cross_consistency(
        daily, weekly, "TEST", source_tf="1d", target_tf="1w"
    )
    assert three_day_check["cross_consistency"] == "PASS"
    assert three_day_check["common_bars_checked"] == 7
    assert weekly_check["cross_consistency"] == "PASS"
    assert weekly_check["common_bars_checked"] == 3


def test_v3_universe_has_25_unique_symbols():
    assert len(ALL_V3_SYMBOLS) == 25
    assert len(set(ALL_V3_SYMBOLS)) == 25
    assert "1000SHIBUSDT" in ALL_V3_SYMBOLS
