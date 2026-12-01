"""Read saved out-of-sample predictions and match them with their own scenarios."""

from pathlib import Path

import pandas as pd

from src.feature_engine.labels import HORIZON_WINDOWS
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS


OOF_COLUMNS = [
    "fold_id", "horizon_days", "symbol", "decision_date", "partition", "expert",
    "technique", "direction", "playbook_state", "p_exito", "p_exito_calibrado",
    "p_equilibrio", "operated", "outcome_status", "episode_return_R", "episode_end_date",
]
SCENARIO_COLUMNS = ["date", "symbol", "partition", "primary_scenario", "scenario_name", "is_ood"]


def available_folds(root: Path, horizon: int) -> list[str]:
    return [
        fold.fold_id
        for fold in DEFAULT_WALK_FORWARD_FOLDS
        if scenario_path(root, fold.fold_id, horizon).is_file()
    ]


def scenario_path(root: Path, fold: str, horizon: int) -> Path:
    return root / "data" / "scenarios" / f"fold_{fold}" / f"window_{HORIZON_WINDOWS[horizon]}" / "market_scenarios_clustered.csv"


def _date(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format="mixed", utc=True).dt.tz_localize(None).dt.normalize()


def _flag(values: pd.Series) -> pd.Series:
    return values.astype("string").str.lower().isin({"true", "1", "1.0"})


def read_predictions(path: Path) -> pd.DataFrame:
    predictions = pd.read_csv(path, usecols=OOF_COLUMNS)
    predictions["date"] = _date(predictions.pop("decision_date"))
    predictions["episode_end_date"] = _date(predictions["episode_end_date"])
    for key in ("operated", "p_exito_calibrado"):
        predictions[key] = _flag(predictions[key])
    predictions["p_exito"] = predictions["p_exito"].where(
        predictions["p_exito_calibrado"] & predictions["p_exito"].between(0, 1)
    )
    return predictions.loc[predictions["date"].lt("2025-01-01")]


def read_assignments(path: Path, fold: str) -> pd.DataFrame:
    spec = next(item for item in DEFAULT_WALK_FORWARD_FOLDS if item.fold_id == fold)
    rows = pd.read_csv(path, usecols=SCENARIO_COLUMNS)
    rows["date"] = _date(rows["date"])
    rows = rows.loc[rows["date"].between(spec.validation_start, spec.validation_end)].copy()
    rows["partition"] = rows["partition"].map({"val": "validation", "holdout": "reserved_validation"})
    rows = rows.dropna(subset=["partition"])
    rows["is_ood"] = _flag(rows["is_ood"])
    rows.loc[rows["is_ood"] | rows["primary_scenario"].lt(0), "scenario_name"] = "Fuera de los escenarios conocidos"
    return rows.sort_values("date")


def match_predictions(predictions: pd.DataFrame, assignments: pd.DataFrame, fold: str, horizon: int) -> pd.DataFrame:
    spec = next(item for item in DEFAULT_WALK_FORWARD_FOLDS if item.fold_id == fold)
    rows = predictions.loc[
        predictions["fold_id"].eq(fold) & predictions["horizon_days"].eq(horizon)
        & predictions["date"].between(spec.validation_start, spec.validation_end)
    ]
    return rows.merge(assignments, on=["date", "symbol", "partition"], how="inner", validate="many_to_one")


def rank_predictions(rows: pd.DataFrame) -> pd.DataFrame:
    ranked = rows.copy()
    ranked["rank_probability"] = ranked["p_exito"].where(
        ranked["playbook_state"].eq("disparado") & ranked["direction"].isin(["largo", "corto"])
    )
    return ranked.sort_values(["rank_probability", "expert"], ascending=[False, True], na_position="last")


def summarize_returns(rows: pd.DataFrame, *, by_scenario: bool = False) -> pd.DataFrame:
    realized = rows.loc[
        rows["operated"] & rows["outcome_status"].eq("resolved")
        & rows["episode_end_date"].lt("2025-01-01")
    ].dropna(subset=["episode_return_R"])
    groups = ["expert", "technique"]
    if by_scenario:
        groups.insert(0, "scenario_name")
    return realized.assign(
        gains=realized["episode_return_R"].clip(lower=0),
        losses=realized["episode_return_R"].clip(upper=0),
    ).groupby(groups, as_index=False).agg(
        operations=("episode_return_R", "size"),
        net=("episode_return_R", "sum"),
        mean=("episode_return_R", "mean"),
        gains=("gains", "sum"),
        losses=("losses", "sum"),
    ).sort_values(["mean", "operations"], ascending=False)
