"""Compare V3 tabular and temporal specialists on purged, unseen-asset folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_representation_v3 import STYLE_CONFIG
from src.data_engine.reserved_assets import (
    DEFAULT_RESERVED_ASSETS_MANIFEST,
    load_reserved_assets,
)
from src.experts import EXPERT_CLASSES
from src.experts.v3_sequence_models import (
    SequenceScaler,
    V3SequenceExpert,
    align_episode_sequences,
    fit_sequence_expert,
)
from src.experts.v3_trainer import SpecialistV3Trainer


N_ASSET_FOLDS = 4
TRAIN_DATE_FRACTION = 0.60
CALIBRATION_DATE_FRACTION = 0.80
MIN_TRAIN_SAMPLES = 30
MIN_CALIBRATION_SAMPLES = 30
MIN_TEST_SAMPLES = 30
MIN_TEST_ASSETS = 3
MAX_EPOCHS = 30


def _asset_folds(assets: Iterable[str], n_folds: int = N_ASSET_FOLDS, seed: int = 42) -> List[List[str]]:
    unique_assets = sorted(set(map(str, assets)))
    if n_folds < 2 or len(unique_assets) < n_folds:
        raise ValueError(f"Se requieren al menos {n_folds} activos para evaluación por grupos.")
    ordered = sorted(
        unique_assets,
        key=lambda symbol: hashlib.sha256(f"{seed}:{symbol}".encode("utf-8")).hexdigest(),
    )
    folds = [ordered[index::n_folds] for index in range(n_folds)]
    if any(not fold for fold in folds):
        raise ValueError("La partición por activo produjo un fold vacío.")
    return folds


def _temporal_cuts(episodes: pd.DataFrame) -> Tuple[pd.Timestamp, pd.Timestamp]:
    resolved = episodes.loc[episodes["outcome_status"].eq("resolved")].copy()
    dates = pd.DatetimeIndex(
        pd.to_datetime(resolved["decision_date"], utc=True, errors="raise")
        .drop_duplicates()
        .sort_values()
    )
    if len(dates) < 10:
        raise ValueError(f"Se requieren al menos 10 timestamps resueltos; hay {len(dates)}.")
    train_cut = dates[min(len(dates) - 1, int(len(dates) * TRAIN_DATE_FRACTION))]
    calibration_cut = dates[min(len(dates) - 1, int(len(dates) * CALIBRATION_DATE_FRACTION))]
    if calibration_cut <= train_cut:
        raise ValueError("Los cortes de train y calibración no son crecientes.")
    return train_cut, calibration_cut


def _purged_fold_splits(
    episodes: pd.DataFrame,
    unseen_assets: Sequence[str],
    train_cut: pd.Timestamp,
    calibration_cut: pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = episodes.copy()
    data["decision_dt"] = pd.to_datetime(data["decision_date"], utc=True, errors="raise")
    data["exit_dt"] = pd.to_datetime(data["exit_date"], utc=True, errors="coerce")
    resolved = data["outcome_status"].eq("resolved") & data["exit_dt"].notna()
    unseen = data["symbol"].astype(str).isin(set(unseen_assets))
    train_mask = (
        resolved
        & ~unseen
        & (data["decision_dt"] < train_cut)
        & (data["exit_dt"] < train_cut)
    )
    calibration_mask = (
        resolved
        & ~unseen
        & (data["decision_dt"] >= train_cut)
        & (data["decision_dt"] < calibration_cut)
        & (data["exit_dt"] < calibration_cut)
    )
    test_mask = resolved & unseen & (data["decision_dt"] >= calibration_cut)
    split_columns = ["decision_dt", "exit_dt"]
    return (
        data.loc[train_mask].drop(columns=split_columns),
        data.loc[calibration_mask].drop(columns=split_columns),
        data.loc[test_mask].drop(columns=split_columns),
    )


def _normalized_weights(episodes: pd.DataFrame) -> np.ndarray:
    weights = pd.to_numeric(episodes["uniqueness_score"], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Los pesos de unicidad deben ser finitos, no negativos y tener suma positiva.")
    return (weights / weights.mean()).astype(np.float32)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values)
    ordered_values = values[order]
    ordered_weights = weights[order]
    cumulative = np.cumsum(ordered_weights) / ordered_weights.sum()
    return float(ordered_values[min(np.searchsorted(cumulative, quantile), len(ordered_values) - 1)])


def _fit_probability_calibrator(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> Tuple[object, str]:
    if len(targets) < MIN_CALIBRATION_SAMPLES or len(np.unique(targets)) < 2:
        raise ValueError("Calibración insuficiente: se requieren 30 muestras y ambas clases.")
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if len(targets) >= 50:
        return IsotonicRegression(out_of_bounds="clip").fit(probabilities, targets), "isotonic"
    logits = np.log(probabilities / (1.0 - probabilities)).reshape(-1, 1)
    return LogisticRegression(random_state=42).fit(logits, targets), "platt"


def _apply_calibrator(calibrator: object, method: str, probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if method == "isotonic":
        calibrated = calibrator.predict(probabilities)
    else:
        logits = np.log(probabilities / (1.0 - probabilities)).reshape(-1, 1)
        calibrated = calibrator.predict_proba(logits)[:, 1]
    return np.clip(np.asarray(calibrated, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _pinball(targets: np.ndarray, predictions: np.ndarray, tau: float) -> float:
    errors = targets - predictions
    return float(np.mean(np.maximum(tau * errors, (tau - 1.0) * errors)))


def _prediction_metrics(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    quantile_predictions: np.ndarray,
) -> Dict[str, Optional[float] | int]:
    targets = (frame["episode_return_R_net"].to_numpy(dtype=np.float64) > 0).astype(int)
    returns = frame["episode_return_R_net"].to_numpy(dtype=np.float64)
    q10, q50, q90 = quantile_predictions.T
    return {
        "n_samples": int(len(frame)),
        "n_assets": int(frame["symbol"].nunique()),
        "win_rate": float(targets.mean()) if len(targets) else None,
        "mean_R_net": float(returns.mean()) if len(returns) else None,
        "brier": float(brier_score_loss(targets, probabilities)) if len(targets) else None,
        "log_loss": (
            float(log_loss(targets, probabilities, labels=[0, 1]))
            if len(targets)
            else None
        ),
        "auc": (
            float(roc_auc_score(targets, probabilities))
            if len(np.unique(targets)) == 2
            else None
        ),
        "pinball_p10": _pinball(returns, q10, 0.10) if len(returns) else None,
        "pinball_p50": _pinball(returns, q50, 0.50) if len(returns) else None,
        "pinball_p90": _pinball(returns, q90, 0.90) if len(returns) else None,
        "coverage_p10_p90": (
            float(np.mean((returns >= q10) & (returns <= q90))) if len(returns) else None
        ),
        "quantile_crossing_rate": (
            float(np.mean((q10 > q50) | (q50 > q90))) if len(returns) else None
        ),
    }


def _make_prediction_rows(
    test: pd.DataFrame,
    model_name: str,
    probabilities: np.ndarray,
    quantile_predictions: np.ndarray,
    fold_index: int,
) -> pd.DataFrame:
    result = test[
        ["_episode_row_id", "symbol", "decision_date", "episode_return_R_net", "uniqueness_score"]
    ].copy()
    result["fold"] = fold_index
    result["model"] = model_name
    result["probability_win"] = probabilities
    result["p10"], result["p50"], result["p90"] = quantile_predictions.T
    return result


def _group_metrics(predictions: pd.DataFrame) -> List[Dict[str, object]]:
    rows = []
    for symbol, group in predictions.groupby("symbol", sort=True):
        quantiles = group[["p10", "p50", "p90"]].to_numpy(dtype=np.float64)
        metrics = _prediction_metrics(
            group,
            group["probability_win"].to_numpy(dtype=np.float64),
            quantiles,
        )
        rows.append({"symbol": str(symbol), **metrics, "sample_status": (
            "sufficient" if metrics["n_samples"] >= MIN_TEST_SAMPLES else "insufficient_samples"
        )})
    return rows


def _evaluate_fold_models(
    *,
    style: str,
    expert_name: str,
    fold_index: int,
    feature_names: List[str],
    features: pd.DataFrame,
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    train_windows: np.ndarray,
    calibration_windows: np.ndarray,
    test_windows: np.ndarray,
    output_dir: Path,
    seed: int,
) -> Tuple[Dict[str, Dict[str, object]], List[pd.DataFrame]]:
    train_returns = train["episode_return_R_net"].to_numpy(dtype=np.float32)
    calibration_returns = calibration["episode_return_R_net"].to_numpy(dtype=np.float32)
    test_returns = test["episode_return_R_net"].to_numpy(dtype=np.float32)
    train_weights = _normalized_weights(train)
    calibration_weights = _normalized_weights(calibration)
    results: Dict[str, Dict[str, object]] = {}
    prediction_frames: List[pd.DataFrame] = []
    fold_dir = output_dir / style / expert_name / f"fold_{fold_index}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    baseline_trainer = SpecialistV3Trainer(random_state=seed, min_samples=MIN_TRAIN_SAMPLES)
    baseline = baseline_trainer.train_expert(
        expert_name=expert_name,
        style=style,
        episodes_df=train,
        features_df=features,
        feature_names=feature_names,
    )
    if baseline is None:
        raise RuntimeError(f"El baseline no se ajustó pese a superar los filtros: {style}/{expert_name}/fold_{fold_index}")

    calibration_features = baseline_trainer._align_features(calibration, features, feature_names)
    calibration_x = baseline_trainer._feature_matrix(calibration_features, feature_names)
    calibration_raw_probabilities = baseline.classifier.predict_proba(calibration_x)[:, 1]
    calibration_targets = (calibration_features["episode_return_R_net"].to_numpy(dtype=float) > 0).astype(int)
    baseline_calibrator, baseline_calibrator_type = _fit_probability_calibrator(
        calibration_raw_probabilities,
        calibration_targets,
    )

    test_features = baseline_trainer._align_features(test, features, feature_names)
    if "_episode_row_id" in test_features:
        test_features = test_features.sort_values("_episode_row_id")
    test_x = baseline_trainer._feature_matrix(test_features, feature_names)
    baseline_probabilities = _apply_calibrator(
        baseline_calibrator,
        baseline_calibrator_type,
        baseline.classifier.predict_proba(test_x)[:, 1],
    )
    baseline_quantiles = np.column_stack(
        [
            baseline.regressor_p10.predict(test_x),
            baseline.regressor_p50.predict(test_x),
            baseline.regressor_p90.predict(test_x),
        ]
    )
    baseline_path = fold_dir / "hist_gradient_boosting.joblib"
    joblib.dump(
        {
            "model": baseline,
            "calibrator": baseline_calibrator,
            "calibrator_type": baseline_calibrator_type,
            "feature_names": feature_names,
            "deployment_eligible": False,
        },
        baseline_path,
    )
    results["HistGradientBoosting"] = {
        "status": "evaluated_diagnostic_only",
        "model_path": str(baseline_path.resolve()),
        "calibration": baseline_calibrator_type,
        "calibration_samples": int(len(calibration)),
        "metrics": _prediction_metrics(test_features, baseline_probabilities, baseline_quantiles),
        "deployment_eligible": False,
    }
    prediction_frames.append(
        _make_prediction_rows(
            test_features,
            "HistGradientBoosting",
            baseline_probabilities,
            baseline_quantiles,
            fold_index,
        )
    )

    scaler = SequenceScaler.fit(train_windows)
    train_x_seq = scaler.transform(train_windows)
    calibration_x_seq = scaler.transform(calibration_windows)
    test_x_seq = scaler.transform(test_windows)
    scaler_metadata = {"mean": scaler.mean, "scale": scaler.scale}

    for architecture_offset, architecture in enumerate(("tcn", "gru"), start=1):
        torch.manual_seed(seed + architecture_offset)
        model = V3SequenceExpert(
            input_size=len(feature_names),
            architecture=architecture,
        )
        history = fit_sequence_expert(
            model,
            train_x_seq,
            train_returns,
            train_weights,
            calibration_x_seq,
            calibration_returns,
            calibration_weights,
            epochs=MAX_EPOCHS,
            random_state=seed + architecture_offset,
        )
        model.eval()
        with torch.no_grad():
            calibration_logits, _ = model(torch.as_tensor(calibration_x_seq, dtype=torch.float32))
            calibration_probabilities = torch.sigmoid(calibration_logits).cpu().numpy()
            test_logits, test_quantiles_tensor = model(torch.as_tensor(test_x_seq, dtype=torch.float32))
            test_probabilities_raw = torch.sigmoid(test_logits).cpu().numpy()
            test_quantiles = test_quantiles_tensor.cpu().numpy()
        neural_calibrator, neural_calibrator_type = _fit_probability_calibrator(
            calibration_probabilities,
            calibration_targets,
        )
        test_probabilities = _apply_calibrator(
            neural_calibrator,
            neural_calibrator_type,
            test_probabilities_raw,
        )
        checkpoint_path = fold_dir / f"{architecture}.joblib"
        joblib.dump(
            {
                "architecture": architecture,
                "model_state_dict": model.state_dict(),
                "input_size": len(feature_names),
                "hidden_size": 32,
                "dropout": 0.2,
                "window_size": int(train_windows.shape[1]),
                "feature_names": feature_names,
                "scaler": scaler_metadata,
                "calibrator": neural_calibrator,
                "calibrator_type": neural_calibrator_type,
                "training_history": history,
                "deployment_eligible": False,
            },
            checkpoint_path,
        )
        results[architecture.upper()] = {
            "status": "evaluated_diagnostic_only",
            "model_path": str(checkpoint_path.resolve()),
            "calibration": neural_calibrator_type,
            "calibration_samples": int(len(calibration)),
            "best_epoch": history["best_epoch"],
            "metrics": _prediction_metrics(test, test_probabilities, test_quantiles),
            "deployment_eligible": False,
        }
        prediction_frames.append(
            _make_prediction_rows(
                test,
                architecture.upper(),
                test_probabilities,
                test_quantiles,
                fold_index,
            )
        )

    prior_probability = float(np.average((train_returns > 0).astype(float), weights=train_weights))
    null_quantiles = np.array(
        [_weighted_quantile(train_returns, train_weights, q) for q in (0.10, 0.50, 0.90)],
        dtype=np.float64,
    )
    null_probabilities = np.full(len(test), np.clip(prior_probability, 1e-6, 1.0 - 1e-6))
    null_quantiles_matrix = np.tile(null_quantiles, (len(test), 1))
    results["Null"] = {
        "status": "evaluated_diagnostic_only",
        "probability_reference": prior_probability,
        "return_quantiles_reference": null_quantiles.tolist(),
        "calibration": "training_prevalence",
        "metrics": _prediction_metrics(test, null_probabilities, null_quantiles_matrix),
        "deployment_eligible": False,
    }
    prediction_frames.append(
        _make_prediction_rows(
            test,
            "Null",
            null_probabilities,
            null_quantiles_matrix,
            fold_index,
        )
    )
    return results, prediction_frames


def _class_counts(frame: pd.DataFrame) -> Dict[str, int]:
    if frame.empty:
        return {"negative": 0, "positive": 0}
    positive = int((frame["episode_return_R_net"] > 0).sum())
    return {"negative": int(len(frame) - positive), "positive": positive}


def run_comparison(
    style: str,
    episodes_dir: Path,
    features_dir: Path,
    output_dir: Path,
    seed: int,
) -> Dict[str, object]:
    config = STYLE_CONFIG[style]
    episodes_path = episodes_dir / f"v3_episodes_{style}.parquet"
    features_path = features_dir / f"features_{config['timeframe']}.parquet"
    if not episodes_path.is_file():
        raise FileNotFoundError(f"No existe el dataset de episodios: {episodes_path}")
    if not features_path.is_file():
        raise FileNotFoundError(f"No existe el parquet de features: {features_path}")

    episodes = pd.read_parquet(episodes_path)
    features = pd.read_parquet(features_path)
    reserved_assets = set(load_reserved_assets())
    if "symbol" not in episodes:
        raise ValueError(f"El dataset no contiene symbol: {episodes_path}")
    eligible_episodes = episodes.loc[
        ~episodes["symbol"].astype(str).isin(reserved_assets)
    ].copy().reset_index(drop=True)
    eligible_episodes["_episode_row_id"] = np.arange(len(eligible_episodes), dtype=np.int64)
    assets = sorted(eligible_episodes["symbol"].astype(str).unique())
    folds = _asset_folds(assets, seed=seed)
    train_cut, calibration_cut = _temporal_cuts(eligible_episodes)
    fold_records: Dict[str, object] = {}
    all_predictions: Dict[str, List[pd.DataFrame]] = {}

    for fold_index, unseen_assets in enumerate(folds):
        train_all, calibration_all, test_all = _purged_fold_splits(
            eligible_episodes,
            unseen_assets,
            train_cut,
            calibration_cut,
        )
        fold_record: Dict[str, object] = {
            "unseen_assets": unseen_assets,
            "train_assets": sorted(set(assets).difference(unseen_assets)),
            "rows_by_split": {
                "train": int(len(train_all)),
                "calibration": int(len(calibration_all)),
                "unseen_asset_test": int(len(test_all)),
            },
            "experts": {},
        }

        for expert_index, expert_class in enumerate(EXPERT_CLASSES):
            expert = expert_class(version="V1")
            feature_names = expert.get_confirmation_feature_names()
            source = eligible_episodes.loc[
                eligible_episodes["expert_name"].eq(expert.name)
                & eligible_episodes["outcome_status"].eq("resolved")
            ].copy().reset_index(drop=True)
            source["_episode_row_id"] = np.arange(len(source), dtype=np.int64)
            aligned, windows = align_episode_sequences(
                source,
                features,
                feature_names,
                window_size=config["window_size"],
                interval=pd.Timedelta(config["interval"]),
            )
            aligned["decision_dt"] = pd.to_datetime(aligned["decision_date"], utc=True, errors="raise")
            aligned["exit_dt"] = pd.to_datetime(aligned["exit_date"], utc=True, errors="coerce")
            unseen_mask = aligned["symbol"].astype(str).isin(set(unseen_assets))
            resolved_mask = aligned["exit_dt"].notna()
            train_mask = (
                resolved_mask
                & ~unseen_mask
                & (aligned["decision_dt"] < train_cut)
                & (aligned["exit_dt"] < train_cut)
            )
            calibration_mask = (
                resolved_mask
                & ~unseen_mask
                & (aligned["decision_dt"] >= train_cut)
                & (aligned["decision_dt"] < calibration_cut)
                & (aligned["exit_dt"] < calibration_cut)
            )
            test_mask = resolved_mask & unseen_mask & (aligned["decision_dt"] >= calibration_cut)
            train_indices = np.flatnonzero(train_mask.to_numpy())
            calibration_indices = np.flatnonzero(calibration_mask.to_numpy())
            test_indices = np.flatnonzero(test_mask.to_numpy())
            train = aligned.iloc[train_indices].drop(columns=["decision_dt", "exit_dt"])
            calibration = aligned.iloc[calibration_indices].drop(columns=["decision_dt", "exit_dt"])
            test = aligned.iloc[test_indices].drop(columns=["decision_dt", "exit_dt"])

            fold_blockers = []
            if len(train) < MIN_TRAIN_SAMPLES:
                fold_blockers.append(f"train samples {len(train)} < {MIN_TRAIN_SAMPLES}")
            if len(np.unique(train["episode_return_R_net"].to_numpy() > 0)) < 2:
                fold_blockers.append("train has one target class")
            if len(calibration) < MIN_CALIBRATION_SAMPLES:
                fold_blockers.append(
                    f"calibration samples {len(calibration)} < {MIN_CALIBRATION_SAMPLES}"
                )
            if len(np.unique(calibration["episode_return_R_net"].to_numpy() > 0)) < 2:
                fold_blockers.append("calibration has one target class")
            if not len(test):
                fold_blockers.append("no future episodes for unseen assets")
            expert_fold: Dict[str, object] = {
                "rows": {
                    "train": int(len(train)),
                    "calibration": int(len(calibration)),
                    "unseen_asset_test": int(len(test)),
                },
                "target_counts": {
                    "train": _class_counts(train),
                    "calibration": _class_counts(calibration),
                    "unseen_asset_test": _class_counts(test),
                },
                "status": "blocked_insufficient_data" if fold_blockers else "ready",
                "blocking_reasons": fold_blockers,
                "architectures": {},
            }
            if fold_blockers:
                fold_record["experts"][expert.name] = expert_fold
                continue

            seed_value = seed + fold_index * 1000 + expert_index * 10
            architecture_results, prediction_frames = _evaluate_fold_models(
                style=style,
                expert_name=expert.name,
                fold_index=fold_index,
                feature_names=feature_names,
                features=features,
                train=train,
                calibration=calibration,
                test=test,
                train_windows=windows[train_indices],
                calibration_windows=windows[calibration_indices],
                test_windows=windows[test_indices],
                output_dir=output_dir,
                seed=seed_value,
            )
            expert_fold["architectures"] = architecture_results
            fold_record["experts"][expert.name] = expert_fold
            all_predictions.setdefault(expert.name, []).extend(prediction_frames)
        fold_records[f"fold_{fold_index}"] = fold_record

    overall_experts: Dict[str, object] = {}
    for expert_class in EXPERT_CLASSES:
        expert = expert_class(version="V1")
        candidate_records: Dict[str, object] = {}
        predictions_for_expert = all_predictions.get(expert.name, [])
        if predictions_for_expert:
            combined = pd.concat(predictions_for_expert, ignore_index=True)
            for model_name, model_predictions in combined.groupby("model", sort=False):
                model_predictions = model_predictions.copy()
                quantiles = model_predictions[["p10", "p50", "p90"]].to_numpy(dtype=np.float64)
                metrics = _prediction_metrics(
                    model_predictions,
                    model_predictions["probability_win"].to_numpy(dtype=np.float64),
                    quantiles,
                )
                enough_samples = (
                    metrics["n_samples"] >= MIN_TEST_SAMPLES
                    and metrics["n_assets"] >= MIN_TEST_ASSETS
                )
                candidate_records[model_name] = {
                    "status": (
                        "evaluated_diagnostic_only"
                        if enough_samples
                        else "blocked_insufficient_unseen_asset_samples"
                    ),
                    "metrics": metrics,
                    "per_asset": _group_metrics(model_predictions),
                    "deployment_eligible": False,
                }
            prediction_path = output_dir / f"oof_predictions_{style}_{expert.name}.parquet"
            pd.concat(predictions_for_expert, ignore_index=True).to_parquet(
                prediction_path,
                index=False,
            )
        else:
            prediction_path = None

        ready_folds = sum(
            fold_records[f"fold_{index}"]["experts"][expert.name]["status"] == "ready"
            for index in range(len(folds))
        )
        has_sufficient_oof_result = any(
            candidate["status"] == "evaluated_diagnostic_only"
            for candidate in candidate_records.values()
        )
        if ready_folds == 0:
            expert_status = "blocked_insufficient_training_or_calibration_data"
        elif not has_sufficient_oof_result:
            expert_status = "blocked_insufficient_unseen_asset_samples"
        elif ready_folds < len(folds):
            expert_status = "blocked_incomplete_asset_folds"
        else:
            expert_status = "evaluated_diagnostic_only"
        overall_experts[expert.name] = {
            "status": expert_status,
            "ready_folds": int(ready_folds),
            "total_folds": int(len(folds)),
            "blocking_reasons_by_fold": {
                fold_name: fold["experts"][expert.name]["blocking_reasons"]
                for fold_name, fold in fold_records.items()
                if fold["experts"][expert.name]["blocking_reasons"]
            },
            "prediction_path": str(prediction_path.resolve()) if prediction_path else None,
            "architectures": candidate_records,
            "deployment_eligible": False,
        }

    report = {
        "architecture": "V3 per-expert comparison: HistGradientBoosting vs TCN vs GRU vs null",
        "style": style,
        "episodes_path": str(episodes_path.resolve()),
        "features_path": str(features_path.resolve()),
        "random_state_seed": seed,
        "fold_seed_derivation": "seed + 1000*fold_index + 10*expert_index (+ architecture offset)",
        "reserved_asset_manifest": str(DEFAULT_RESERVED_ASSETS_MANIFEST.resolve()),
        "reserved_assets_excluded_from_all_folds": sorted(reserved_assets),
        "reserved_asset_manifest_role": "untouched final holdout; not used for comparison",
        "asset_fold_count": len(folds),
        "asset_fold_policy": "deterministic SHA256 ordering; each non-reserved asset tested once",
        "date_split_policy": {
            "train_fraction": TRAIN_DATE_FRACTION,
            "calibration_fraction_end": CALIBRATION_DATE_FRACTION,
            "train_cut_utc": train_cut.isoformat(),
            "calibration_cut_utc": calibration_cut.isoformat(),
            "purge": "train and calibration episodes must exit before their split boundary",
            "unseen_asset_test": "held-out assets after calibration_cut only",
        },
        "sequence_policy": {
            "window_size": config["window_size"],
            "interval": config["interval"],
            "ends_at_decision_bar": True,
            "requires_contiguous_bars": True,
            "scaler_fit_partition": "train only, independently per fold",
        },
        "minimum_samples": {
            "train_per_fold": MIN_TRAIN_SAMPLES,
            "calibration_per_fold": MIN_CALIBRATION_SAMPLES,
            "oof_test": MIN_TEST_SAMPLES,
            "minimum_oof_assets": MIN_TEST_ASSETS,
        },
        "candidate_selection": "none; all reported test metrics are diagnostic only",
        "folds": fold_records,
        "experts": overall_experts,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"architecture_comparison_{style}.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara especialistas V3 con activos no vistos y splits temporales purgados."
    )
    parser.add_argument("--style", choices=["all", *STYLE_CONFIG], default="all")
    parser.add_argument(
        "--episodes-dir",
        type=Path,
        default=ROOT / "data" / "episodes" / "identity_invariant",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "features" / "crypto",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "v3" / "specialists" / "architecture_comparison",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    styles = list(STYLE_CONFIG) if args.style == "all" else [args.style]
    summaries = []
    for style in styles:
        report = run_comparison(
            style,
            args.episodes_dir,
            args.features_dir,
            args.output_dir,
            args.seed,
        )
        summaries.append({
            "style": style,
            "report": str((args.output_dir / f"architecture_comparison_{style}.json").resolve()),
            "experts": {
                name: record["status"] for name, record in report["experts"].items()
            },
        })
        print(f"[V3] comparación completada: {style}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "architecture_comparison_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V3] resumen guardado: {summary_path}")


if __name__ == "__main__":
    main()
