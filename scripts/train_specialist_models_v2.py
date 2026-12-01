"""Train specialists on replay-in-R outcomes with global-date walk-forward folds."""

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Iterable, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data_engine.reserved_assets import load_reserved_assets
from src.experts import EXPERT_CLASSES
from src.simulator import EpisodeSimulator
from src.validation.splits import (
    DEFAULT_WALK_FORWARD_FOLDS,
    FINAL_TEST_END,
    FINAL_TEST_START,
    FinalTestGuard,
    WalkForwardFold,
    overlap_sample_weights,
    split_episode_fold,
    split_final_test,
    split_train_calibration,
)


def _read_episodes(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"No existe {path}. Ejecute primero scripts/build_v2_episodes.py "
            "con comisiones, spread y deslizamiento explícitos."
        )
    episodes = pd.read_csv(path)
    required = {
        "episode_id", "symbol", "expert", "horizon_days", "decision_date",
        "episode_end_date", "playbook_state", "outcome_status",
        "episode_return_R", "plan",
    }
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(f"El archivo de episodios no cumple el esquema V2: {sorted(missing)}")
    if episodes["episode_id"].duplicated().any():
        raise ValueError("episode_id debe ser único")
    episodes["decision_date"] = pd.to_datetime(episodes["decision_date"], utc=True, errors="raise")
    episodes["episode_end_date"] = pd.to_datetime(
        episodes["episode_end_date"], utc=True, errors="raise"
    )
    episodes["horizon_days"] = pd.to_numeric(episodes["horizon_days"], errors="raise").astype(int)
    episodes["episode_return_R"] = pd.to_numeric(
        episodes["episode_return_R"], errors="coerce"
    )
    return episodes


def _expert_class(expert_name: str):
    mapping = {expert_class().name: expert_class for expert_class in EXPERT_CLASSES}
    if expert_name not in mapping:
        raise ValueError(f"Experto no registrado: {expert_name}")
    return mapping[expert_name]


def _predict_and_apply_policy(model, episodes: pd.DataFrame) -> pd.DataFrame:
    if episodes.empty:
        return episodes.copy()
    result = episodes.copy()
    active = np.array([
        model.evaluate_playbook(row)["estado"] != "inactivo"
        for row in result.to_dict("records")
    ])
    probabilities = np.full(len(result), 0.5)
    quantiles = np.tile((-0.05, 0.0, 0.05), (len(result), 1))
    if active.any():
        columns = model.get_confirmation_feature_names()
        features = result.loc[active, columns].to_numpy(dtype=np.float32, na_value=np.nan)
        features = np.nan_to_num(features, nan=0.0)
        probabilities[active], quantiles[active] = model.predict_fitted_distribution(features)
    result["p_exito"] = [round(float(value), 4) for value in probabilities]
    result["p_exito_calibrado"] = model.calibrator is not None
    result["cuantiles_retorno_R"] = [
        json.dumps({key: round(float(value), 4) for key, value in zip(("p10", "p50", "p90"), row)})
        for row in quantiles
    ]
    return EpisodeSimulator.apply_probability_policy(result)


def _fit_fold_model(
    expert_name: str,
    horizon_days: int,
    train: pd.DataFrame,
    calibration_days: int,
):
    expert_class = _expert_class(expert_name)
    sets = split_train_calibration(train, calibration_days=calibration_days)
    fit_episodes = sets["fit"].copy()
    fit_episodes["sample_weight"] = overlap_sample_weights(fit_episodes)
    model = expert_class(horizon_days=horizon_days, version="V2")
    model.fit_episodes(fit_episodes, calibration_episodes=sets["calibration"])
    return model


def run_walk_forward(
    episodes: pd.DataFrame,
    model_dir: Path,
    calibration_days: int = 365,
    folds: Iterable[WalkForwardFold] = DEFAULT_WALK_FORWARD_FOLDS,
    reuse_models: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train one model per fold/expert/horizon and persist OOF predictions."""
    reserved_assets = load_reserved_assets()
    model_dir.mkdir(parents=True, exist_ok=True)
    predictions = []
    metrics = []

    for fold in folds:
        parts = split_episode_fold(
            episodes,
            fold,
            reserved_assets=reserved_assets,
            embargo_days=7,
        )
        for expert_name in sorted(episodes["expert"].unique()):
            for horizon in sorted(episodes["horizon_days"].unique()):
                train = parts["train"][
                    (parts["train"]["expert"] == expert_name)
                    & (parts["train"]["horizon_days"] == horizon)
                ].copy()
                validation = parts["validation"][
                    (parts["validation"]["expert"] == expert_name)
                    & (parts["validation"]["horizon_days"] == horizon)
                ].copy()
                reserved_validation = parts["reserved_validation"][
                    (parts["reserved_validation"]["expert"] == expert_name)
                    & (parts["reserved_validation"]["horizon_days"] == horizon)
                ].copy()
                if validation.empty and reserved_validation.empty:
                    continue
                model_path = model_dir / fold.fold_id / f"{expert_name}_{horizon}d.pkl"
                model = None
                if reuse_models and model_path.is_file():
                    try:
                        with model_path.open("rb") as model_file:
                            model = pickle.load(model_file)
                    except (EOFError, pickle.UnpicklingError):
                        pass
                    if model is not None and (
                        (model.name, model.horizon_days, model.version) != (expert_name, int(horizon), "V2")
                        or model.target_unit != "R"
                    ):
                        raise ValueError(f"Checkpoint incompatible con su pliegue y experto: {model_path}")
                if model is None:
                    model = _fit_fold_model(expert_name, int(horizon), train, calibration_days)
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = model_path.with_suffix(".tmp")
                    with temporary.open("wb") as model_file:
                        pickle.dump(model, model_file)
                    temporary.replace(model_path)
                for partition, partition_data in (
                    ("validation", validation),
                    ("reserved_validation", reserved_validation),
                ):
                    if partition_data.empty:
                        continue
                    scored = _predict_and_apply_policy(model, partition_data)
                    scored["fold_id"] = fold.fold_id
                    scored["partition"] = partition
                    predictions.append(scored)
                    metrics.append({
                        "fold_id": fold.fold_id,
                        "partition": partition,
                        "expert": expert_name,
                        "horizon_days": int(horizon),
                        **model.evaluate_episodes(scored),
                    })
                if reuse_models:
                    print(f"{fold.fold_id} {expert_name} {horizon} días: evaluado.", flush=True)

    if not predictions:
        raise ValueError("Ningún pliegue produjo predicciones OOF")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metrics)


def run_final_test(
    episodes: pd.DataFrame,
    model_dir: Path,
    guard_path: Path,
    model_identifier: str,
    confirmed: bool,
    calibration_days: int = 365,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the one-use 2025 test only after an explicit persistent claim."""
    reserved_assets = load_reserved_assets()
    fold = WalkForwardFold("FINAL", "2024-12-31", FINAL_TEST_START, FINAL_TEST_END)
    parts = split_episode_fold(
        episodes,
        fold,
        reserved_assets=reserved_assets,
        embargo_days=7,
    )
    final_parts = split_final_test(episodes, reserved_assets=reserved_assets)
    test_episodes = pd.concat(
        [final_parts["final_test"], final_parts["reserved_final_test"]],
        ignore_index=True,
    )

    fitted_models = {}
    for expert_name in sorted(episodes["expert"].unique()):
        for horizon in sorted(episodes["horizon_days"].unique()):
            train = parts["train"][
                (parts["train"]["expert"] == expert_name)
                & (parts["train"]["horizon_days"] == horizon)
            ].copy()
            test = test_episodes[
                (test_episodes["expert"] == expert_name)
                & (test_episodes["horizon_days"] == horizon)
            ].copy()
            if test.empty:
                continue
            fitted_models[(expert_name, int(horizon))] = _fit_fold_model(
                expert_name,
                int(horizon),
                train,
                calibration_days,
            )
    if not fitted_models:
        raise ValueError("El test final no contiene episodios elegibles")
    FinalTestGuard(guard_path).consume(
        test_episodes,
        model_identifier=model_identifier,
        confirmed=confirmed,
    )

    outputs = []
    metrics = []
    for (expert_name, horizon), model in fitted_models.items():
        test = test_episodes[
            (test_episodes["expert"] == expert_name)
            & (test_episodes["horizon_days"] == horizon)
        ].copy()
        scored = _predict_and_apply_policy(model, test)
        scored["partition"] = scored["symbol"].isin(reserved_assets).map(
            {True: "reserved_final_test", False: "final_test"}
        )
        outputs.append(scored)
        for partition, group in scored.groupby("partition"):
            metrics.append({
                "partition": partition,
                "expert": expert_name,
                "horizon_days": horizon,
                **model.evaluate_episodes(group),
            })
        final_model_dir = model_dir / "FINAL"
        final_model_dir.mkdir(parents=True, exist_ok=True)
        with (final_model_dir / f"{expert_name}_{horizon}d.pkl").open("wb") as model_file:
            pickle.dump(model, model_file)
    if not outputs:
        raise ValueError("El test final no contiene episodios elegibles")
    return pd.concat(outputs, ignore_index=True), pd.DataFrame(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena los especialistas V2 con resultados de replay y pliegues globales."
    )
    parser.add_argument(
        "--episodes",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "v2_episode_candidates.csv",
    )
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "v2_specialist_oof.csv",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "experts" / "specialist_walk_forward_v2.csv",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "specialists" / "v2_walk_forward",
    )
    parser.add_argument("--calibration-days", type=int, default=365)
    parser.add_argument("--reuse-models", action="store_true", help="Reusar checkpoints propios de esta misma ejecución")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--model-id", default="")
    parser.add_argument(
        "--final-test-guard",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "validation" / "final_test_v2_consumed.json",
    )
    args = parser.parse_args()
    if args.final_test and (not args.confirm_final_test or not args.model_id.strip()):
        parser.error("--final-test requiere --confirm-final-test y --model-id explícito")
    if args.confirm_final_test and not args.final_test:
        parser.error("--confirm-final-test solo aplica junto con --final-test")

    episodes = _read_episodes(args.episodes)
    oof, fold_metrics = run_walk_forward(
        episodes,
        args.model_dir,
        calibration_days=args.calibration_days,
        reuse_models=args.reuse_models,
    )
    args.oof_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.oof_output, index=False)
    fold_metrics.to_csv(args.metrics_output, index=False)
    print(f"Predicciones OOF: {len(oof):,} -> {args.oof_output}")
    print(f"Métricas por pliegue: {args.metrics_output}")

    if args.final_test:
        final_output, final_metrics = run_final_test(
            episodes,
            args.model_dir,
            args.final_test_guard,
            model_identifier=args.model_id,
            confirmed=args.confirm_final_test,
            calibration_days=args.calibration_days,
        )
        final_path = args.oof_output.with_name("v2_specialist_final_test.csv")
        final_metrics_path = args.metrics_output.with_name("specialist_final_test_v2.csv")
        final_output.to_csv(final_path, index=False)
        final_metrics.to_csv(final_metrics_path, index=False)
        print(f"Test final consumido una sola vez: {final_path}")


if __name__ == "__main__":
    main()
