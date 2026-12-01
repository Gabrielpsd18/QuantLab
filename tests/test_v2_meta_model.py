import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_v2_meta_model import _join_target_fold_scenarios
from src.meta_model.arbitration import arbitrate_candidates
from src.meta_model.competence import build_competence_matrix


def _training_rows():
    dates = pd.date_range("2020-01-01", periods=360, freq="D", tz="UTC")
    rows = []
    for symbol, scenario_id, returns in (
        ("ADAUSDT", 0, 1.0),
        ("ETHUSDT", 0, 1.0),
        ("XRPUSDT", 1, -0.5),
        ("LTCUSDT", 1, -0.5),
    ):
        for index, date in enumerate(dates):
            rows.append({
                "episode_id": f"{symbol}-{index}",
                "fold_id": "F1",
                "partition": "validation",
                "scenario_fold_id": "F3",
                "scenario_partition": "train",
                "scenario_id": scenario_id,
                "scenario_name": f"scenario-{scenario_id}",
                "is_ood": False,
                "symbol": symbol,
                "expert": "TrendExpert",
                "horizon_days": 7,
                "decision_date": date,
                "episode_end_date": date,
                "outcome_status": "resolved",
                "playbook_state": "disparado",
                "operated": True,
                "episode_return_R": returns,
            })
    return pd.DataFrame(rows)


def _candidate(expert, direction="largo", calibrated=True):
    return {
        "expert": expert,
        "horizon_days": 7,
        "state": "disparado",
        "direction": direction,
        "applicability": 0.8,
        "p_exito": 0.7,
        "p_equilibrio": 0.4,
        "p_exito_calibrado": calibrated,
        "plan": {"entry": "next_open"},
    }


def _competence_matrix(*experts):
    return pd.DataFrame([
        {
            "target_fold_id": "F3",
            "expert": expert,
            "horizon_days": 7,
            "scenario_id": 0,
            "status": "factible",
        }
        for expert in experts
    ])


def test_competence_matrix_requires_both_edges_and_marks_statuses():
    matrix = build_competence_matrix(
        _training_rows(),
        target_fold_id="F3",
        training_folds=("F1",),
        min_independent_episodes=30,
        n_bootstrap=100,
    )

    states = matrix.set_index("scenario_id")["status"].to_dict()
    assert states[0] == "factible"
    assert states[1] == "no_factible"
    assert matrix["q_vs_outside"].notna().all()
    assert matrix["shrunk_mean_R"].notna().all()


def test_competence_matrix_rejects_reserved_or_non_validation_training_rows():
    training = _training_rows()
    training.loc[0, "partition"] = "reserved_validation"

    with pytest.raises(ValueError, match="validation"):
        build_competence_matrix(
            training,
            target_fold_id="F3",
            training_folds=("F1",),
            n_bootstrap=10,
        )


def test_scenario_join_uses_target_fold_train_val_and_holdout(tmp_path):
    oof = pd.DataFrame([
        {
            "fold_id": "F1",
            "partition": "validation",
            "symbol": "ADAUSDT",
            "horizon_days": 7,
            "decision_date": "2021-06-01",
        },
        {
            "fold_id": "F2",
            "partition": "validation",
            "symbol": "ADAUSDT",
            "horizon_days": 7,
            "decision_date": "2022-03-01",
        },
        {
            "fold_id": "F2",
            "partition": "reserved_validation",
            "symbol": "BTCUSDT",
            "horizon_days": 7,
            "decision_date": "2022-03-01",
        },
    ])
    fold_dir = tmp_path / "fold_F2"
    scenario_dir = fold_dir / "window_30"
    scenario_dir.mkdir(parents=True)
    pd.DataFrame([
        {
            "date": "2021-06-01",
            "symbol": "ADAUSDT",
            "partition": "train",
            "primary_scenario": 0,
            "scenario_name": "trend",
            "is_ood": False,
        },
        {
            "date": "2022-03-01",
            "symbol": "ADAUSDT",
            "partition": "val",
            "primary_scenario": 1,
            "scenario_name": "range",
            "is_ood": False,
        },
        {
            "date": "2022-03-01",
            "symbol": "BTCUSDT",
            "partition": "holdout",
            "primary_scenario": -1,
            "scenario_name": "OOD",
            "is_ood": True,
        },
    ]).to_csv(scenario_dir / "market_scenarios_clustered.csv", index=False)
    for window in (60, 120):
        extra_dir = fold_dir / f"window_{window}"
        extra_dir.mkdir()
        pd.DataFrame(columns=[
            "date",
            "symbol",
            "partition",
            "primary_scenario",
            "scenario_name",
            "is_ood",
        ]).to_csv(extra_dir / "market_scenarios_clustered.csv", index=False)

    training, evaluation, coverage = _join_target_fold_scenarios(
        oof,
        "F2",
        tmp_path,
        ("BTCUSDT",),
    )

    assert len(training) == 1
    assert training.iloc[0]["scenario_partition"] == "train"
    assert len(evaluation) == 2
    assert set(evaluation["scenario_partition"]) == {"val", "holdout"}
    assert coverage["training_missing_scenario_rows"] == 0
    assert coverage["evaluation_missing_scenario_rows"] == 0


def test_arbitrator_abstains_for_ood_unknown_and_uncalibrated_models():
    matrix = _competence_matrix("TrendExpert")
    ood = arbitrate_candidates(
        matrix,
        fold_id="F3",
        scenario_id=-1,
        horizon_days=7,
        is_ood=True,
        candidates=[_candidate("TrendExpert")],
    )
    assert ood["decision"] == "abstain"
    assert ood["reason"] == "scenario_ood"

    unknown = arbitrate_candidates(
        matrix,
        fold_id="F3",
        scenario_id=1,
        horizon_days=7,
        is_ood=False,
        candidates=[_candidate("TrendExpert")],
    )
    assert unknown["decision"] == "abstain"

    uncalibrated = arbitrate_candidates(
        matrix,
        fold_id="F3",
        scenario_id=0,
        horizon_days=7,
        is_ood=False,
        candidates=[_candidate("TrendExpert", calibrated=False)],
    )
    assert uncalibrated["decision"] == "abstain"
    assert "TrendExpert:sin_calibracion" in uncalibrated["rejected"]


def test_arbitrator_returns_consensus_or_abstains_on_conflict():
    matrix = _competence_matrix("TrendExpert", "MomentumExpert")
    consensus = arbitrate_candidates(
        matrix,
        fold_id="F3",
        scenario_id=0,
        horizon_days=7,
        is_ood=False,
        candidates=[
            _candidate("TrendExpert", direction="largo"),
            _candidate("MomentumExpert", direction="largo"),
        ],
    )
    assert consensus["decision"] == "consensus"
    assert consensus["direction"] == "largo"
    assert [expert["weight"] for expert in consensus["experts"]] == [0.5, 0.5]

    conflict = arbitrate_candidates(
        matrix,
        fold_id="F3",
        scenario_id=0,
        horizon_days=7,
        is_ood=False,
        candidates=[
            _candidate("TrendExpert", direction="largo"),
            _candidate("MomentumExpert", direction="corto"),
        ],
    )
    assert conflict["decision"] == "abstain"
    assert conflict["reason"] == "conflicto_de_direccion"
    assert len(conflict["conditional_scenarios"]) == 2
