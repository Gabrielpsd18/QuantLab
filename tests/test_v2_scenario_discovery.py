import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_scenario_discovery import _select_retrieval_query


def test_scenario_query_supports_reserved_btc_in_holdout_partition():
    rows = pd.DataFrame({
        "date": ["2021-06-01", "2021-12-01", "2021-12-31"],
        "symbol": ["BTCUSDT", "BTCUSDT", "ETHUSDT"],
        "partition": ["holdout", "holdout", "val"],
        "scenario_name": ["reserved early", "reserved late", "validation late"],
    })

    selected = _select_retrieval_query(
        rows,
        pd.Timestamp("2021-01-01", tz="UTC"),
        pd.Timestamp("2021-12-31", tz="UTC"),
    )

    assert selected["symbol"] == "BTCUSDT"
    assert selected["scenario_name"] == "reserved late"


def test_scenario_query_falls_back_to_available_validation_asset():
    rows = pd.DataFrame({
        "date": ["2022-03-01"],
        "symbol": ["ETHUSDT"],
        "partition": ["val"],
        "scenario_name": ["validation"],
    })

    selected = _select_retrieval_query(
        rows,
        pd.Timestamp("2022-01-01", tz="UTC"),
        pd.Timestamp("2022-12-31", tz="UTC"),
    )

    assert selected["symbol"] == "ETHUSDT"
