"""Focused tests for multi-interval data collection and admission evidence."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_engine.collectors.binance_collector import BinanceDataCollector
from src.data_engine.processors.series_processor import CryptoSeriesProcessor
from src.data_engine.reserved_assets import load_reserved_assets
from src.data_engine.validators.coin_admission import CoinAdmissionReporter
from src.data_engine.validators.quality_validator import CryptoQualityValidator


def _kline(open_time, close_time, close="100"):
    return [
        open_time, "99", "101", "98", close, "10", close_time,
        "1000", 25, "5", "500", "0",
    ]


def test_collector_saves_completed_four_hour_bars_separately(tmp_path):
    collector = BinanceDataCollector(
        raw_output_dir=tmp_path,
        max_cutoff_date="2024-01-01 07:59:59.999",
    )
    collector._request_klines = lambda symbol, start_time, limit, interval: [
        _kline(1704067200000, 1704081599999),
        _kline(1704081600000, 1704095999999),
        _kline(1704096000000, 1704110399999),
    ]

    data = collector.download_symbol("TESTUSDT", interval="4h")

    assert len(data) == 2
    assert data["date"].tolist() == [
        "2024-01-01T00:00:00Z",
        "2024-01-01T04:00:00Z",
    ]
    assert (tmp_path / "4h" / "TESTUSDT.csv").is_file()
    assert not (tmp_path / "TESTUSDT.csv").exists()


def test_intraday_processor_preserves_missing_bars_and_validator_reports_gap(tmp_path):
    processor = CryptoSeriesProcessor(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        cutoff_date="2024-01-01",
    )
    timestamps = pd.to_datetime(
        ["2024-01-01T00:00:00Z", "2024-01-01T04:00:00Z", "2024-01-01T12:00:00Z"]
    )
    frame = pd.DataFrame({
        "open_time": timestamps.tz_localize(None).astype("datetime64[ns]").astype("int64") // 10**6,
        "date": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "open": [100, 100, 100],
        "high": [102, 102, 102],
        "low": [98, 98, 98],
        "close": [101, 101, 101],
        "volume": [10, 10, 10],
        "trades_count": [5, 5, 5],
    })

    processed, metadata = processor.process_intraday_symbol_series("TESTUSDT", frame)
    quality = CryptoQualityValidator(
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
    ).validate_dataframe("TESTUSDT", processed, interval="4h")

    assert len(processed) == 3
    assert "is_imputed_gap" not in processed.columns
    assert metadata["missing_intervals_count"] == 1
    assert quality["missing_intervals"] == 1
    assert quality["status"] == "WARNING"


def test_admission_report_measures_history_without_auto_admitting(tmp_path):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    dates = pd.date_range("2022-01-01", periods=661, freq="D", tz="UTC")
    daily = pd.DataFrame({
        "date": dates,
        "open": 100.0,
        "high": 102.0,
        "low": 98.0,
        "close": 101.0,
        "volume": 10.0,
        "quote_volume": 1010.0,
        "is_imputed_gap": 0,
    })
    daily.to_csv(processed_dir / "TESTUSDT_processed.csv", index=False)
    reporter = CoinAdmissionReporter(
        processed_dir=processed_dir,
        reports_dir=tmp_path / "reports",
        minimum_median_quote_volume_usdt=1000,
    )

    metrics = reporter.analyze("TESTUSDT")
    report_path = reporter.write_report("TESTUSDT")

    assert metrics["usable_history_after_warmup_days"] == 541
    assert metrics["history_sufficient"] is True
    assert metrics["median_quote_volume_usdt"] == 1010
    assert metrics["review_status"] == "review_required"
    assert metrics["final_admission_decision"] == "requires_module_14_review"
    assert report_path.is_file()
    assert "no admite automáticamente" in report_path.read_text(encoding="utf-8")


def test_versioned_holdout_contains_approved_five_assets():
    assert load_reserved_assets() == [
        "AVAXUSDT",
        "NEARUSDT",
        "ETCUSDT",
        "NEOUSDT",
        "BTCUSDT",
    ]
