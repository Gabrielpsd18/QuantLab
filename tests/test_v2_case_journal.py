import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.case_journal import CaseJournal
from src.data_engine.validators.coin_admission import CoinAdmissionReporter
from src.validation.admission import AssetAdmissionReviewer


def _case(case_id, decision, end, partition="train", symbol="ASSET", embedding=None):
    return {
        "episode_id": case_id,
        "symbol": symbol,
        "expert": "BreakoutExpert",
        "technique": "breakout",
        "decision_date": decision,
        "episode_end_date": end,
        "horizon_days": 14,
        "structure": {"compression": 0.3},
        "embedding": [1.0, 0.0] if embedding is None else embedding,
        "scenario_id": 3,
        "plan": {"direction": "largo"},
        "revisions": [],
        "outcome_status": "resolved",
        "episode_return_R": 1.2,
        "MAE_R": -0.2,
        "MFE_R": 1.4,
        "days_to_resolution": 4,
        "close_reason": "objetivo",
        "operated": True,
        "counterfactual": True,
    }


def test_journal_retrieval_only_returns_completed_prior_train_cases(tmp_path):
    journal = CaseJournal(tmp_path / "cases.sqlite3")
    train = pd.DataFrame([
        _case("prior", "2020-01-01", "2020-01-10"),
        _case("future", "2020-02-01", "2020-02-15"),
        _case("reserved", "2020-01-01", "2020-01-10", symbol="RESERVED"),
    ])
    journal.record_cases(train, partition="train", fold_id="F1", reserved_assets=["RESERVED"])
    journal.record_cases(
        pd.DataFrame([_case("validation", "2020-01-01", "2020-01-10")]),
        partition="validation",
        fold_id="F1",
    )

    cases = journal.retrieve(
        [1.0, 0.0],
        query_symbol="OTHER",
        query_date="2020-02-10",
        expert="BreakoutExpert",
        horizon_days=14,
        training_end="2020-02-09",
        fold_id="F1",
    )

    assert [case["episode_id"] for case in cases] == ["prior"]
    assert cases[0]["outcome"]["episode_return_R"] == 1.2


def test_journal_rejects_duplicate_ids_and_admission_rejects_far_ood(tmp_path):
    journal = CaseJournal(tmp_path / "cases.sqlite3")
    case = pd.DataFrame([_case("one", "2020-01-01", "2020-01-02")])
    journal.record_cases(case, partition="train")
    with pytest.raises(ValueError):
        journal.record_cases(case, partition="train")

    processed = tmp_path / "processed"
    processed.mkdir()
    dates = pd.date_range("2022-01-01", periods=661, freq="D", tz="UTC")
    pd.DataFrame({
        "date": dates,
        "open": 100.0,
        "high": 102.0,
        "low": 98.0,
        "close": 101.0,
        "volume": 10.0,
        "quote_volume": 1010.0,
        "is_imputed_gap": 0,
    }).to_csv(processed / "NEWUSDT_processed.csv", index=False)
    reporter = CoinAdmissionReporter(
        processed_dir=processed,
        reports_dir=tmp_path / "reports",
        minimum_median_quote_volume_usdt=1000,
    )
    rng = np.random.default_rng(42)
    train_embeddings = rng.normal(size=(100, 2))
    reviewer = AssetAdmissionReviewer(reporter, train_embeddings)
    result = reviewer.evaluate(
        "NEWUSDT",
        candidate_embeddings=np.array([[100.0, 100.0]]),
    )

    assert result["decision"] == "no_admitida"
    assert "fuera_de_soporte_de_entrenamiento" in result["hard_blockers"]
