"""Build and evaluate train-only competence matrices for V2 folds F3 and F4."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data_engine.reserved_assets import load_reserved_assets
from src.feature_engine.labels import HORIZON_WINDOWS
from src.meta_model.competence import (
    build_competence_matrix,
    select_non_overlapping_outcomes,
)
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS


_OOF_COLUMNS = (
    "episode_id",
    "fold_id",
    "partition",
    "symbol",
    "expert",
    "horizon_days",
    "decision_date",
    "episode_end_date",
    "outcome_status",
    "playbook_state",
    "operated",
    "episode_return_R",
    "direction",
    "applicability",
    "p_exito",
    "p_exito_calibrado",
    "p_equilibrio",
    "plan",
)


def _read_oof(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo OOF: {path}")
    header = pd.read_csv(path, nrows=0).columns
    missing = set(_OOF_COLUMNS).difference(header)
    if missing:
        raise ValueError(f"El archivo OOF no contiene las columnas requeridas: {sorted(missing)}")
    data = pd.read_csv(path, usecols=list(_OOF_COLUMNS))
    data["fold_id"] = data["fold_id"].astype(str)
    data["decision_date"] = pd.to_datetime(data["decision_date"], utc=True, errors="raise")
    data["episode_end_date"] = pd.to_datetime(
        data["episode_end_date"], utc=True, errors="raise"
    )
    if data["decision_date"].dt.year.max() >= 2025:
        raise ValueError("El constructor del módulo 06 solo admite folds OOF anteriores a 2025")
    fold_specs = {fold.fold_id: fold for fold in DEFAULT_WALK_FORWARD_FOLDS}
    unknown_folds = set(data["fold_id"]) - set(fold_specs)
    if unknown_folds:
        raise ValueError(f"Folds OOF no registrados: {sorted(unknown_folds)}")
    for fold_id, group in data.groupby("fold_id"):
        fold = fold_specs[fold_id]
        start = pd.Timestamp(fold.validation_start, tz="UTC")
        end = pd.Timestamp(fold.validation_end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(
            nanoseconds=1
        )
        if (
            (group["decision_date"] < start).any()
            or (group["decision_date"] > end).any()
            or (group["episode_end_date"] > end).any()
        ):
            raise ValueError(f"Las filas OOF no respetan el corte registrado de {fold_id}")
    unexpected_partitions = set(data["partition"].dropna()) - {
        "validation",
        "reserved_validation",
    }
    if unexpected_partitions:
        raise ValueError(f"Particiones OOF no admitidas: {sorted(unexpected_partitions)}")
    return data


def _join_target_fold_scenarios(
    oof: pd.DataFrame,
    target_fold_id: str,
    scenario_root: Path,
    reserved_assets: Tuple[str, ...],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    fold_order = {fold.fold_id: index for index, fold in enumerate(DEFAULT_WALK_FORWARD_FOLDS)}
    if target_fold_id not in fold_order or fold_order[target_fold_id] < 1:
        raise ValueError("El fold objetivo debe ser F2, F3 o F4")
    target_order = fold_order[target_fold_id]
    prior_folds = {
        fold_id for fold_id, index in fold_order.items() if index < target_order
    }
    is_reserved = oof["symbol"].isin(reserved_assets)
    is_training_source = (
        oof["fold_id"].isin(prior_folds)
        & oof["partition"].eq("validation")
        & ~is_reserved
    )
    is_target_evaluation = (
        oof["fold_id"].eq(target_fold_id)
        & oof["partition"].isin(("validation", "reserved_validation"))
    )
    source = oof.loc[is_training_source | is_target_evaluation].copy()
    if source.empty:
        raise ValueError(f"No hay predicciones OOF para construir el fold {target_fold_id}")
    source["decision_date"] = pd.to_datetime(
        source["decision_date"], utc=True, errors="raise"
    )
    source["_expected_scenario_partition"] = np.where(
        source["fold_id"].ne(target_fold_id),
        "train",
        source["partition"].map({
            "validation": "val",
            "reserved_validation": "holdout",
        }),
    )
    source["_date_key"] = source["decision_date"].dt.strftime("%Y-%m-%d")
    source["scenario_fold_id"] = target_fold_id

    joined_by_horizon: List[pd.DataFrame] = []
    for horizon, window in sorted(HORIZON_WINDOWS.items()):
        subset = source.loc[source["horizon_days"].eq(horizon)].copy()
        if subset.empty:
            continue
        scenario_path = (
            scenario_root
            / f"fold_{target_fold_id}"
            / f"window_{window}"
            / "market_scenarios_clustered.csv"
        )
        if not scenario_path.is_file():
            raise FileNotFoundError(f"No se encontró el catálogo del fold/escala: {scenario_path}")
        scenario_header = pd.read_csv(scenario_path, nrows=0).columns
        scenario_columns = {
            "date",
            "symbol",
            "partition",
            "primary_scenario",
            "scenario_name",
            "is_ood",
        }
        missing = scenario_columns.difference(scenario_header)
        if missing:
            raise ValueError(
                f"El catálogo {scenario_path} no contiene: {sorted(missing)}"
            )
        scenarios = pd.read_csv(
            scenario_path,
            usecols=[
                "date",
                "symbol",
                "partition",
                "primary_scenario",
                "scenario_name",
                "is_ood",
            ],
        )
        scenarios["_date_key"] = pd.to_datetime(
            scenarios["date"], utc=True, errors="raise"
        ).dt.strftime("%Y-%m-%d")
        if scenarios.duplicated(["symbol", "_date_key"]).any():
            raise ValueError(f"El catálogo contiene claves symbol/date duplicadas: {scenario_path}")
        scenarios = scenarios.rename(columns={
            "partition": "scenario_partition",
            "primary_scenario": "scenario_id",
        })
        merged = subset.merge(
            scenarios[
                [
                    "symbol",
                    "_date_key",
                    "scenario_partition",
                    "scenario_id",
                    "scenario_name",
                    "is_ood",
                ]
            ],
            on=["symbol", "_date_key"],
            how="left",
            validate="many_to_one",
        )
        mismatched = (
            merged["scenario_partition"].notna()
            & merged["scenario_partition"].ne(merged["_expected_scenario_partition"])
        )
        if mismatched.any():
            examples = merged.loc[
                mismatched,
                ["fold_id", "partition", "symbol", "decision_date", "scenario_partition"],
            ].head(3).to_dict("records")
            raise ValueError(
                f"Las particiones del escenario no respetan el corte OOF: {examples}"
            )
        merged["scenario_id"] = pd.to_numeric(merged["scenario_id"], errors="coerce")
        merged["is_ood"] = merged["is_ood"].fillna(False).astype(bool)
        merged["scenario_name"] = merged["scenario_name"].fillna("").astype(str)
        joined_by_horizon.append(merged.drop(columns=["_date_key", "_expected_scenario_partition"]))

    joined = pd.concat(joined_by_horizon, ignore_index=True)
    training = joined.loc[
        joined["fold_id"].ne(target_fold_id) & joined["partition"].eq("validation")
    ].copy()
    evaluation = joined.loc[joined["fold_id"].eq(target_fold_id)].copy()
    coverage = {
        "training_oof_rows": int(len(training)),
        "training_scenario_rows": int(training["scenario_partition"].eq("train").sum()),
        "training_missing_scenario_rows": int(training["scenario_partition"].isna().sum()),
        "evaluation_oof_rows": int(len(evaluation)),
        "evaluation_scenario_rows": int(evaluation["scenario_partition"].notna().sum()),
        "evaluation_missing_scenario_rows": int(evaluation["scenario_partition"].isna().sum()),
    }
    if set(training["scenario_partition"].dropna().astype(str)) - {"train"}:
        raise ValueError("Se detectó una partición no train al preparar el ajuste de competencia")
    return training, evaluation, coverage


def _evaluation_summary(
    matrix: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> pd.DataFrame:
    lookup = {
        (str(row.target_fold_id), str(row.expert), int(row.horizon_days), int(row.scenario_id)): str(row.status)
        for row in matrix.itertuples(index=False)
    }
    evaluated = evaluation.copy()

    def competence_status(row: pd.Series) -> str:
        scenario_id = row["scenario_id"]
        if pd.isna(scenario_id):
            return "scenario_missing"
        if bool(row["is_ood"]) or int(scenario_id) < 0:
            return "scenario_ood"
        return lookup.get(
            (
                str(row["scenario_fold_id"]),
                str(row["expert"]),
                int(row["horizon_days"]),
                int(scenario_id),
            ),
            "desconocido",
        )

    evaluated["competence_status"] = evaluated.apply(competence_status, axis=1)
    evaluated["operated"] = evaluated["operated"].fillna(False).astype(bool)
    evaluated["episode_return_R"] = pd.to_numeric(
        evaluated["episode_return_R"], errors="coerce"
    )
    outcomes = evaluated.loc[
        evaluated["operated"]
        & evaluated["outcome_status"].eq("resolved")
        & evaluated["playbook_state"].eq("disparado")
        & evaluated["episode_return_R"].notna()
    ].copy()
    independent = select_non_overlapping_outcomes(outcomes) if not outcomes.empty else outcomes

    statuses = (
        "factible",
        "no_factible",
        "desconocido",
        "scenario_ood",
        "scenario_missing",
    )
    records = []
    for partition, partition_data in evaluated.groupby("partition", sort=True):
        partition_outcomes = independent.loc[independent["partition"].eq(partition)]
        for status in statuses:
            rows = partition_data.loc[partition_data["competence_status"].eq(status)]
            trades = partition_outcomes.loc[
                partition_outcomes["competence_status"].eq(status)
            ]
            records.append({
                "target_fold_id": str(rows["scenario_fold_id"].iloc[0])
                if not rows.empty else str(evaluated["scenario_fold_id"].iloc[0]),
                "partition": str(partition),
                "competence_status": status,
                "oof_prediction_rows": int(len(rows)),
                "independent_operated_episodes": int(len(trades)),
                "mean_R": (
                    float(trades["episode_return_R"].mean()) if not trades.empty else None
                ),
                "positive_R_fraction": (
                    float((trades["episode_return_R"] > 0).mean())
                    if not trades.empty else None
                ),
            })
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construye matrices de competencia A y evaluación OOF para el módulo 06."
    )
    parser.add_argument(
        "--oof",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "v2_specialist_oof.csv",
    )
    parser.add_argument(
        "--scenario-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "scenarios",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "meta_model" / "v2_competence",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "experts" / "meta_model_v2_competence.csv",
    )
    parser.add_argument(
        "--target-folds",
        nargs="+",
        choices=("F2", "F3", "F4"),
        default=("F3", "F4"),
    )
    parser.add_argument("--min-independent-episodes", type=int, default=30)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    oof = _read_oof(args.oof)
    reserved_assets = tuple(load_reserved_assets())
    outputs: Dict[Path, pd.DataFrame] = {}
    summary_frames = []
    for target_fold_id in args.target_folds:
        training, evaluation, coverage = _join_target_fold_scenarios(
            oof,
            target_fold_id,
            args.scenario_root,
            reserved_assets,
        )
        prior_folds = tuple(sorted(training["fold_id"].astype(str).unique()))
        if not prior_folds:
            raise ValueError(f"No hay folds anteriores disponibles para {target_fold_id}")
        matrix = build_competence_matrix(
            training,
            target_fold_id=target_fold_id,
            training_folds=prior_folds,
            reserved_assets=reserved_assets,
            min_independent_episodes=args.min_independent_episodes,
            n_bootstrap=args.n_bootstrap,
        )
        evaluation_summary = _evaluation_summary(matrix, evaluation)
        evaluation_summary["training_oof_rows"] = coverage["training_oof_rows"]
        evaluation_summary["training_scenario_rows"] = coverage["training_scenario_rows"]
        evaluation_summary["training_missing_scenario_rows"] = coverage[
            "training_missing_scenario_rows"
        ]
        evaluation_summary["evaluation_oof_rows"] = coverage["evaluation_oof_rows"]
        evaluation_summary["evaluation_scenario_rows"] = coverage[
            "evaluation_scenario_rows"
        ]
        evaluation_summary["evaluation_missing_scenario_rows"] = coverage[
            "evaluation_missing_scenario_rows"
        ]
        outputs[args.output_dir / f"competence_{target_fold_id}.csv"] = matrix
        summary_frames.append(evaluation_summary)
        counts = matrix["status"].value_counts().to_dict()
        print(
            f"{target_fold_id}: {len(matrix)} celdas; "
            f"estados={counts}; cobertura={coverage}"
        )

    outputs[args.report] = pd.concat(summary_frames, ignore_index=True)
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Ya existen resultados del módulo 06; use --overwrite tras verificar: "
            + ", ".join(existing)
        )
    for path, frame in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        print(f"Escrito: {path}")


if __name__ == "__main__":
    main()
