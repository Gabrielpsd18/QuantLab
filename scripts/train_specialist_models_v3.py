"""Entrena y evalúa especialistas V3 en splits temporales sin fugas."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.experts import EXPERT_CLASSES
from src.experts.v3_trainer import SpecialistV3Trainer
from src.data_engine.reserved_assets import (
    DEFAULT_RESERVED_ASSETS_MANIFEST,
    load_reserved_assets,
)


STYLE_TIMEFRAMES = {
    "tactical": "1h",
    "swing_short": "4h",
    "swing_positional": "1d",
    "swing_3d": "3d",
    "swing_7d": "1w",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporal_split(episodes: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Split resolved episodes and purge outcomes crossing temporal boundaries."""
    data = episodes.copy()
    data["decision_dt"] = pd.to_datetime(data["decision_date"], utc=True, errors="raise")
    data["exit_dt"] = pd.to_datetime(data["exit_date"], utc=True, errors="coerce")
    dates = pd.DatetimeIndex(data["decision_dt"].drop_duplicates().sort_values())
    if len(dates) < 10:
        raise ValueError(f"Se requieren al menos 10 timestamps para dividir; hay {len(dates)}.")

    train_cut = dates[int(len(dates) * 0.70)]
    calibration_cut = dates[int(len(dates) * 0.85)]
    resolved = data["outcome_status"].eq("resolved") & data["exit_dt"].notna()
    train_mask = resolved & (data["decision_dt"] < train_cut) & (data["exit_dt"] < train_cut)
    calibration_mask = (
        resolved
        & (data["decision_dt"] >= train_cut)
        & (data["decision_dt"] < calibration_cut)
        & (data["exit_dt"] < calibration_cut)
    )
    test_mask = resolved & (data["decision_dt"] >= calibration_cut)
    cuts = {
        "train_end_exclusive": train_cut.isoformat(),
        "calibration_end_exclusive": calibration_cut.isoformat(),
        "test_end_inclusive": dates.max().isoformat(),
    }
    return (
        data.loc[train_mask].drop(columns=["decision_dt", "exit_dt"]),
        data.loc[calibration_mask].drop(columns=["decision_dt", "exit_dt"]),
        data.loc[test_mask].drop(columns=["decision_dt", "exit_dt"]),
        cuts,
    )


def _test_report_status(metrics: Dict[str, object], min_samples: int) -> Tuple[str, str]:
    if int(metrics.get("n_samples", 0)) < min_samples:
        return "trained_test_insufficient", f"Fewer than {min_samples} resolved test episodes."
    if metrics.get("auc") is None:
        return "trained_test_insufficient", "The held-out test contains only one target class."
    return "trained", "Chronological test has sufficient samples and both target classes."


def _mean_uniqueness(episodes: pd.DataFrame) -> float | None:
    scores = pd.to_numeric(episodes["uniqueness_score"], errors="raise").dropna()
    return float(scores.mean()) if not scores.empty else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento temporal de especialistas V3.")
    parser.add_argument("--style", choices=[*STYLE_TIMEFRAMES, "all"], default="all")
    parser.add_argument(
        "--episodes-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "causal_v3",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "v3" / "specialists",
    )
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    styles = list(STYLE_TIMEFRAMES) if args.style == "all" else [args.style]
    reserved_assets = set(load_reserved_assets())
    trainer = SpecialistV3Trainer(random_state=args.seed, min_samples=args.min_samples)
    report = {
        "architecture": "V3 event-label pipeline; HistGradientBoosting baseline (not TCN/GRU)",
        "deployment_policy": "diagnostic_only_pending_full_v3_validation_and_untouched_final_test",
        "reserved_asset_manifest": str(DEFAULT_RESERVED_ASSETS_MANIFEST.resolve()),
        "reserved_asset_manifest_sha256": _sha256(DEFAULT_RESERVED_ASSETS_MANIFEST),
        "reserved_assets_excluded_from_fit_and_temporal_test": sorted(reserved_assets),
        "seed": args.seed,
        "minimum_training_samples": args.min_samples,
        "styles": {},
    }

    for style in styles:
        episode_path = args.episodes_dir / f"v3_episodes_{style}.parquet"
        feature_path = args.features_dir / f"features_{STYLE_TIMEFRAMES[style]}.parquet"
        if not episode_path.is_file():
            raise FileNotFoundError(f"No existe el dataset de episodios V3: {episode_path}")
        if not feature_path.is_file():
            raise FileNotFoundError(f"No existe el dataset de features V3: {feature_path}")
        episodes = pd.read_parquet(episode_path)
        features = pd.read_parquet(feature_path)
        if "symbol" not in episodes:
            raise ValueError(f"El dataset de episodios no contiene symbol: {episode_path}")
        reserved_mask = episodes["symbol"].isin(reserved_assets)
        fit_universe = episodes.loc[~reserved_mask].copy()
        if fit_universe.empty:
            raise ValueError(f"No hay episodios de activos no reservados para {style}.")
        train, calibration, test, cuts = _temporal_split(fit_universe)
        train_calibration = pd.concat([train, calibration], ignore_index=True)
        expert_col = "expert_name" if "expert_name" in train_calibration.columns else "expert"
        style_record = {
            "timeframe": STYLE_TIMEFRAMES[style],
            "episodes_path": str(episode_path.resolve()),
            "episodes_sha256": _sha256(episode_path),
            "features_path": str(feature_path.resolve()),
            "features_sha256": _sha256(feature_path),
            "episode_rows": int(len(episodes)),
            "fit_universe_episode_rows": int(len(fit_universe)),
            "excluded_reserved_asset_episode_rows": int(reserved_mask.sum()),
            "fit_assets": sorted(fit_universe["symbol"].astype(str).unique().tolist()),
            "mean_uniqueness_train": _mean_uniqueness(train),
            "mean_uniqueness_calibration": _mean_uniqueness(calibration),
            "mean_uniqueness_train_calibration": _mean_uniqueness(train_calibration),
            "uniqueness_reference_threshold": 0.60,
            "cusum_parameters": (
                episodes[
                    ["cusum_atr_multiplier", "cusum_threshold_floor", "cusum_threshold_cap"]
                ]
                .drop_duplicates()
                .to_dict("records")
                if {"cusum_atr_multiplier", "cusum_threshold_floor", "cusum_threshold_cap"}
                .issubset(episodes.columns)
                else None
            ),
            "uniqueness_by_expert": {},
            "resolved_rows_by_split": {
                "train": int(len(train)),
                "calibration": int(len(calibration)),
                "test": int(len(test)),
            },
            "split_boundaries_utc": cuts,
            "models": {},
        }

        for expert_class in EXPERT_CLASSES:
            expert = expert_class(version="V1")
            expert_train = train.loc[train[expert_col].eq(expert.name)]
            expert_calibration = calibration.loc[calibration[expert_col].eq(expert.name)]
            expert_train_calibration = pd.concat(
                [expert_train, expert_calibration],
                ignore_index=True,
            )
            train_uniqueness = _mean_uniqueness(expert_train)
            calibration_uniqueness = _mean_uniqueness(expert_calibration)
            train_calibration_uniqueness = _mean_uniqueness(expert_train_calibration)
            style_record["uniqueness_by_expert"][expert.name] = {
                "train_mean": train_uniqueness,
                "calibration_mean": calibration_uniqueness,
                "train_calibration_mean": train_calibration_uniqueness,
                "target_threshold": 0.60,
                "target_met_in_train_calibration": (
                    train_calibration_uniqueness is not None
                    and train_calibration_uniqueness >= 0.60
                ),
            }
            model = trainer.train_expert(
                expert_name=expert.name,
                style=style,
                episodes_df=train,
                features_df=features,
                feature_names=expert.get_confirmation_feature_names(),
                use_curriculum=True,
                calibration_df=calibration,
            )
            if model is None:
                style_record["models"][expert.name] = {
                    "status": "not_trained",
                    "reason": "Insufficient aligned training samples or a single target class.",
                    "validation_status": "pending",
                    "mean_uniqueness_train": train_uniqueness,
                    "mean_uniqueness_calibration": calibration_uniqueness,
                    "uniqueness_target_met": (
                        train_calibration_uniqueness is not None
                        and train_calibration_uniqueness >= 0.60
                    ),
                    "deployment_eligible": False,
                }
                continue

            test_metrics = trainer.evaluate_expert(model, test, features)
            model_status, test_status_reason = _test_report_status(
                test_metrics,
                min_samples=args.min_samples,
            )
            expert_dir = args.output_dir / style
            expert_dir.mkdir(parents=True, exist_ok=True)
            model_path = expert_dir / f"{expert.name}.joblib"
            joblib.dump(
                {
                    "architecture": "V3 event-label training pipeline",
                    "model_family": "HistGradientBoosting baseline (not TCN/GRU)",
                    "style": style,
                    "expert_name": expert.name,
                    "feature_names": model.feature_names,
                    "model": model,
                    "test_metrics": test_metrics,
                    "validation_status": "pending",
                    "deployment_eligible": False,
                    "split_boundaries_utc": cuts,
                    "episodes_sha256": style_record["episodes_sha256"],
                    "features_sha256": style_record["features_sha256"],
                },
                model_path,
            )
            style_record["models"][expert.name] = {
                "status": model_status,
                "model_path": str(model_path.resolve()),
                "test_status_reason": test_status_reason,
                "validation_status": "pending",
                "mean_uniqueness_train": train_uniqueness,
                "mean_uniqueness_calibration": calibration_uniqueness,
                "uniqueness_target_met": (
                    train_calibration_uniqueness is not None
                    and train_calibration_uniqueness >= 0.60
                ),
                "validation_blocker": (
                    "The full V3 individual validation protocol and final untouched test "
                    "have not been completed."
                ),
                "deployment_eligible": False,
                "training_metrics_diagnostic_only": model.metrics,
                "test_metrics": test_metrics,
                "probability_calibrated": model.calibrator is not None,
            }

        report["styles"][style] = style_record

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"training_report_{args.style}.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Reporte de entrenamiento V3 guardado: {report_path}")
    for style, style_record in report["styles"].items():
        trained = sum(
            item["status"] == "trained" for item in style_record["models"].values()
        )
        test_insufficient = sum(
            item["status"] == "trained_test_insufficient"
            for item in style_record["models"].values()
        )
        print(
            f"{style}: {trained}/{len(EXPERT_CLASSES)} con test suficiente, "
            f"{test_insufficient} entrenados sin test suficiente; "
            f"train/cal/test={style_record['resolved_rows_by_split']}"
        )


if __name__ == "__main__":
    main()
