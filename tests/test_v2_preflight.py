import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.preflight_v2_pipeline import (
    inspect_feature_file,
    inspect_representation_sources,
    validate_cost_inputs,
)
from src.representation_engine.dataset import DEFAULT_FEATURE_COLS


def test_preflight_requires_all_three_explicit_costs():
    assert validate_cost_inputs(None, None, None).status == "BLOCKED"
    assert validate_cost_inputs(1.0, None, 2.0).status == "BLOCKED"
    assert validate_cost_inputs(1.0, 2.0, 3.0).status == "READY"
    assert validate_cost_inputs(-1.0, 2.0, 3.0).status == "BLOCKED"


def test_preflight_scans_feature_file_and_checks_reserved_assets(tmp_path):
    features_path = tmp_path / "features.csv"
    pd.DataFrame({
        "date": ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"],
        "symbol": ["BTCUSDT", "BTCUSDT", "BTCUSDT", "BTCUSDT"],
        "open": [1.0] * 4,
        "high": [1.0] * 4,
        "low": [1.0] * 4,
        "close": [1.0] * 4,
    }).to_csv(features_path, index=False)

    findings, profile = inspect_feature_file(
        features_path,
        reserved_assets=["BTCUSDT"],
        required_columns={"date", "symbol", "open", "high", "low", "close"},
        chunksize=2,
    )

    assert profile is not None
    assert profile["valid"] is True
    assert profile["row_count"] == 4
    assert all(finding.status == "READY" for finding in findings)


def test_preflight_blocks_missing_reserved_assets(tmp_path):
    features_path = tmp_path / "features.csv"
    pd.DataFrame({
        "date": ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"],
        "symbol": ["BTCUSDT"] * 4,
        "open": [1.0] * 4,
        "high": [1.0] * 4,
        "low": [1.0] * 4,
        "close": [1.0] * 4,
    }).to_csv(features_path, index=False)

    findings, profile = inspect_feature_file(
        features_path,
        reserved_assets=["MISSINGUSDT"],
        required_columns={"date", "symbol", "open", "high", "low", "close"},
        chunksize=2,
    )

    assert profile is not None
    assert profile["valid"] is False
    assert any(finding.name == "Activos reservados" and finding.status == "BLOCKED" for finding in findings)


def test_preflight_checks_per_asset_encoder_features(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    pd.DataFrame(columns=["date", *DEFAULT_FEATURE_COLS]).to_csv(
        features_dir / "BTCUSDT_features.csv",
        index=False,
    )

    findings = inspect_representation_sources(features_dir, ["BTCUSDT"])

    assert len(findings) == 2
    assert all(finding.status == "READY" for finding in findings)
