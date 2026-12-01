"""Entrena representaciones V3 desde los parquets de features V3."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch
import joblib
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.representation_engine.dataset import (  # noqa: E402
    DEFAULT_FEATURE_COLS,
    DEFAULT_HOLDOUT_ASSETS,
    MarketWindowDataset,
)
from src.representation_engine.models import V3TemporalAutoencoder  # noqa: E402
from src.representation_engine.trainer import RepresentationTrainer  # noqa: E402
from src.representation_engine.validation import validate_identity_leakage  # noqa: E402
from src.scenario_engine.clustering import ScenarioClusterer  # noqa: E402
from src.scenario_engine.hmm_regime import MarketRegimeDetector  # noqa: E402
from src.scenario_engine.ood import OODDetector  # noqa: E402


STYLE_CONFIG = {
    "tactical": {"timeframe": "1h", "window_size": 24, "latent_dim": 16, "interval": "1h"},
    "swing_short": {"timeframe": "4h", "window_size": 30, "latent_dim": 32, "interval": "4h"},
    "swing_positional": {"timeframe": "1d", "window_size": 60, "latent_dim": 32, "interval": "1D"},
    "swing_3d": {"timeframe": "3d", "window_size": 20, "latent_dim": 32, "interval": "3D"},
    "swing_7d": {"timeframe": "1w", "window_size": 9, "latent_dim": 32, "interval": "7D"},
}
MACD_FEATURES = ("macd_line", "macd_signal", "macd_histogram")
ROLLING_NORMALIZATION_WINDOW = 60
ROLLING_NORMALIZATION_MIN_PERIODS = 20


def causal_rolling_normalize(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    window_size: int = ROLLING_NORMALIZATION_WINDOW,
    min_periods: int = ROLLING_NORMALIZATION_MIN_PERIODS,
    interval: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Express each feature as a causal, per-asset deviation from its own recent history."""
    if window_size < 1 or min_periods < 1 or min_periods > window_size:
        raise ValueError("La ventana y los períodos mínimos de normalización no son válidos")
    if not {"date", "symbol", *feature_cols}.issubset(frame.columns):
        raise ValueError("Faltan columnas para normalización causal por activo")

    normalized = frame.sort_values(["symbol", "date"]).copy()
    if interval is not None:
        if interval <= pd.Timedelta(0):
            raise ValueError("El intervalo de normalización debe ser positivo")
        deltas = normalized.groupby("symbol", sort=False)["date"].diff()
        segment_start = deltas.ne(interval)
        normalized["_normalization_segment"] = (
            segment_start.groupby(normalized["symbol"], sort=False).cumsum()
        )
        normalization_groups = normalized.groupby(
            ["symbol", "_normalization_segment"], sort=False
        )
    else:
        normalization_groups = normalized.groupby("symbol", sort=False)
    for column in feature_cols:
        values = pd.to_numeric(normalized[column], errors="coerce")
        rolling_mean = normalization_groups[column].transform(
            lambda series: series.rolling(window_size, min_periods=min_periods).mean().shift(1)
        )
        rolling_std = normalization_groups[column].transform(
            lambda series: series.rolling(window_size, min_periods=min_periods).std().shift(1)
        )
        usable_std = rolling_std.where(rolling_std >= 1e-8)
        z_score = (values - rolling_mean) / usable_std
        z_score = z_score.mask(rolling_mean.notna() & rolling_std.lt(1e-8), 0.0)
        normalized[column] = z_score.clip(-5.0, 5.0)
    if "_normalization_segment" in normalized:
        normalized = normalized.drop(columns="_normalization_segment")
    return normalized


def build_v3_datasets(
    features: pd.DataFrame,
    feature_cols: Sequence[str],
    window_size: int,
    interval: pd.Timedelta,
    holdout_assets: Iterable[str],
    normalization_window: int = ROLLING_NORMALIZATION_WINDOW,
    normalization_min_periods: int = ROLLING_NORMALIZATION_MIN_PERIODS,
) -> Dict[str, object]:
    """Build causal windows with rolling asset normalization and train-only scaling."""
    required = {"date", "symbol", "close", *feature_cols}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas para representación V3: {sorted(missing)}")
    if window_size <= 1:
        raise ValueError("window_size debe ser mayor que uno")
    if interval <= pd.Timedelta(0):
        raise ValueError("interval debe ser positivo")

    frame = features[["date", "symbol", "close", *feature_cols]].copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce").dt.tz_localize(None)
    frame["symbol"] = frame["symbol"].astype(str)
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    for column in feature_cols:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in MACD_FEATURES:
        if column in feature_cols:
            frame[column] = frame[column] / frame["close"]
    frame = frame.dropna(subset=["date", "symbol"]).sort_values(["symbol", "date"])
    if frame.duplicated(["symbol", "date"]).any():
        raise ValueError("Features duplicadas por símbolo y timestamp; no se generan ventanas ambiguas")
    frame = causal_rolling_normalize(
        frame,
        feature_cols,
        window_size=normalization_window,
        min_periods=normalization_min_periods,
        interval=interval,
    )

    timestamps = np.sort(frame["date"].drop_duplicates().to_numpy(dtype="datetime64[ns]"))
    if len(timestamps) < 10:
        raise ValueError("No hay suficientes timestamps para una partición temporal V3")
    train_cutoff = timestamps[max(0, int(len(timestamps) * 0.70) - 1)]
    validation_cutoff = timestamps[max(0, int(len(timestamps) * 0.85) - 1)]
    holdout = set(holdout_assets)

    valid_rows = np.isfinite(frame[list(feature_cols)].to_numpy(dtype=np.float64)).all(axis=1)
    frame = frame.loc[valid_rows].copy()
    train_bars = frame.loc[
        frame["date"].le(train_cutoff) & ~frame["symbol"].isin(holdout),
        list(feature_cols),
    ].to_numpy(dtype=np.float64)
    if train_bars.size == 0:
        raise ValueError("No hay barras de entrenamiento V3 fuera de los activos reservados")
    mean = train_bars.mean(axis=0)
    std = train_bars.std(axis=0)
    std[~np.isfinite(std) | (std < 1e-8)] = 1.0

    split_data = {
        name: {"windows": [], "dates": [], "symbols": []}
        for name in ("train", "val", "test", "holdout")
    }
    expected_ns = interval.value
    for symbol, group in frame.groupby("symbol", sort=False):
        group = group.sort_values("date")
        dates = group["date"].to_numpy(dtype="datetime64[ns]")
        values = group[list(feature_cols)].to_numpy(dtype=np.float32)
        if len(values) < window_size:
            continue
        normalized = np.clip((values - mean.astype(np.float32)) / std.astype(np.float32), -5.0, 5.0)
        windows = sliding_window_view(normalized, window_size, axis=0).transpose(0, 2, 1)
        end_dates = dates[window_size - 1 :]
        deltas = np.diff(dates.astype("datetime64[ns]").astype(np.int64))
        contiguous = (sliding_window_view(deltas, window_size - 1) == expected_ns).all(axis=1)
        if symbol in holdout:
            masks = {"holdout": contiguous}
        else:
            masks = {
                "train": contiguous & (end_dates <= train_cutoff),
                "val": contiguous & (end_dates > train_cutoff) & (end_dates <= validation_cutoff),
                "test": contiguous & (end_dates > validation_cutoff),
            }
        for split, mask in masks.items():
            if not mask.any():
                continue
            selected = windows[mask]
            split_data[split]["windows"].append(selected)
            split_data[split]["dates"].extend(pd.to_datetime(end_dates[mask], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"))
            split_data[split]["symbols"].extend([symbol] * len(selected))

    datasets: Dict[str, object] = {}
    for split, data in split_data.items():
        if data["windows"]:
            arrays = np.concatenate(data["windows"], axis=0).astype(np.float32, copy=False)
            data["windows"].clear()
        else:
            arrays = np.empty((0, window_size, len(feature_cols)), dtype=np.float32)
        datasets[split] = MarketWindowDataset(arrays, data["dates"], data["symbols"])
    if len(datasets["train"]) == 0 or len(datasets["val"]) == 0 or len(datasets["test"]) == 0:
        raise ValueError(
            "La cobertura local no permite crear train/val/test temporales no vacíos "
            f"(train={len(datasets['train'])}, val={len(datasets['val'])}, test={len(datasets['test'])})"
        )
    datasets["feature_cols"] = list(feature_cols)
    datasets["scaler_mean"] = mean.tolist()
    datasets["scaler_std"] = std.tolist()
    datasets["train_cutoff"] = pd.Timestamp(train_cutoff, tz="UTC").isoformat()
    datasets["validation_cutoff"] = pd.Timestamp(validation_cutoff, tz="UTC").isoformat()
    datasets["holdout_assets"] = sorted(holdout)
    datasets["normalization_policy"] = {
        "method": "causal_per_asset_rolling_zscore",
        "window_size": normalization_window,
        "min_periods": normalization_min_periods,
        "shift_bars": 1,
        "clip": [-5.0, 5.0],
        "global_scaler_fit_partition": "train_non_holdout_only",
    }
    return datasets


def extract_embeddings(
    model: V3TemporalAutoencoder,
    datasets: Dict[str, object],
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    rows = []
    model.eval()
    with torch.no_grad():
        for split in ("train", "val", "test", "holdout"):
            dataset = datasets[split]
            for start in range(0, len(dataset), batch_size):
                end = min(start + batch_size, len(dataset))
                batch = dataset.windows[start:end].to(device)
                reconstructed, z_tensor = model(batch)
                z = z_tensor.cpu().numpy()
                reconstruction_error = torch.nn.functional.smooth_l1_loss(
                    reconstructed, batch, reduction="none"
                ).mean(dim=(1, 2)).cpu().numpy()
                for offset, embedding in enumerate(z, start=start):
                    rows.append({
                        "date": dataset.dates[offset],
                        "symbol": dataset.symbols[offset],
                        "partition": split,
                        "reconstruction_error": float(reconstruction_error[offset - start]),
                        **{f"emb_{index:02d}": float(value) for index, value in enumerate(embedding)},
                    })
    return pd.DataFrame(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_style(
    style: str,
    features_dir: Path,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    device_name: str,
) -> Dict[str, object]:
    config = STYLE_CONFIG[style]
    feature_path = features_dir / f"features_{config['timeframe']}.parquet"
    if not feature_path.is_file():
        raise FileNotFoundError(f"No existe el parquet V3 esperado: {feature_path}")
    frame = pd.read_parquet(feature_path)
    feature_cols = [column for column in DEFAULT_FEATURE_COLS if column in frame.columns]
    if len(feature_cols) != len(DEFAULT_FEATURE_COLS):
        missing = sorted(set(DEFAULT_FEATURE_COLS).difference(feature_cols))
        raise ValueError(f"El parquet V3 no contiene el esquema completo de features: {missing}")

    datasets = build_v3_datasets(
        frame,
        feature_cols,
        config["window_size"],
        pd.Timedelta(config["interval"]),
        DEFAULT_HOLDOUT_ASSETS,
    )
    device = torch.device(device_name)
    torch.manual_seed(42)
    model = V3TemporalAutoencoder(
        num_features=len(feature_cols),
        latent_dim=config["latent_dim"],
        window_size=config["window_size"],
    )
    style_dir = output_dir / style
    style_dir.mkdir(parents=True, exist_ok=True)
    trainer = RepresentationTrainer(model, device=str(device), checkpoint_dir=style_dir)
    regime_data = frame.loc[
        frame["symbol"].eq("BTCUSDT"),
        ["date", "log_return", "vol_realized_20d"],
    ].copy()
    regime_data["date"] = pd.to_datetime(regime_data["date"], utc=True, errors="raise")
    regime_cutoff = pd.Timestamp(datasets["train_cutoff"])
    regime_train = regime_data.loc[regime_data["date"].le(regime_cutoff)]
    regime_valid = np.isfinite(
        regime_train[["log_return", "vol_realized_20d"]].to_numpy(dtype=np.float64)
    ).all(axis=1)
    regime_train = regime_train.loc[regime_valid]
    regime_detector = MarketRegimeDetector(random_state=42).fit(
        regime_train["log_return"],
        regime_train["vol_realized_20d"],
    )
    regime_model_path = style_dir / f"market_regime_hmm_{style}.joblib"
    joblib.dump(regime_detector, regime_model_path)
    metadata = {
        "architecture": "V3TemporalAutoencoder",
        "style": style,
        "timeframe": config["timeframe"],
        "window_size": config["window_size"],
        "latent_dim": config["latent_dim"],
        "feature_cols": feature_cols,
        "feature_source": str(feature_path.resolve()),
        "feature_sha256": sha256_file(feature_path),
        "input_normalization": datasets["normalization_policy"],
        "holdout_manifest": str((ROOT / "config" / "reserved_assets_v2.json").resolve()),
        "holdout_manifest_sha256": sha256_file(ROOT / "config" / "reserved_assets_v2.json"),
        "holdout_manifest_role": "asset split only; no V2 trained artifacts are reused",
        "train_cutoff": datasets["train_cutoff"],
        "validation_cutoff": datasets["validation_cutoff"],
        "scaler_mean": datasets["scaler_mean"],
        "scaler_std": datasets["scaler_std"],
        "holdout_assets": datasets["holdout_assets"],
        "training_windows": len(datasets["train"]),
        "validation_windows": len(datasets["val"]),
        "test_windows": len(datasets["test"]),
        "holdout_windows": len(datasets["holdout"]),
        "regime_training_rows": int(len(regime_train)),
        "regime_model_path": str(regime_model_path.resolve()),
        "regime_state_means": regime_detector.hmm.means_.tolist(),
        "regime_transition_matrix": regime_detector.hmm.transmat_.tolist(),
    }
    history = trainer.fit(
        datasets["train"],
        datasets["val"],
        test_dataset=datasets["test"],
        holdout_dataset=datasets["holdout"],
        epochs=epochs,
        batch_size=batch_size,
        checkpoint_metadata=metadata,
    )
    embeddings = extract_embeddings(trainer.model, datasets, device, batch_size)
    embeddings_path = style_dir / f"embeddings_{style}.parquet"
    embeddings.to_parquet(embeddings_path, index=False)
    leakage = validate_identity_leakage(embeddings)

    embedding_cols = [column for column in embeddings.columns if column.startswith("emb_")]
    train_rows = embeddings.loc[embeddings["partition"].eq("train")]
    val_rows = embeddings.loc[embeddings["partition"].eq("val")]
    train_z = train_rows[embedding_cols].to_numpy(dtype=np.float64)
    val_z = val_rows[embedding_cols].to_numpy(dtype=np.float64)
    clusterer = ScenarioClusterer(
        min_cluster_size=250,
        min_samples=30,
        pca_components=16 if config["latent_dim"] > 16 else None,
    ).fit(train_z)
    stability = clusterer.evaluate_stability(
        train_z,
        n_bootstraps=5,
        evaluation_z=val_z,
        groups=train_rows["date"].to_numpy(),
        block_size=config["window_size"],
    )
    detector = OODDetector(clusterer).fit(
        train_z,
        train_recon_errors=train_rows["reconstruction_error"].to_numpy(dtype=np.float64),
    )
    ood = detector.score_ood(
        embeddings[embedding_cols].to_numpy(dtype=np.float64),
        recon_errors=embeddings["reconstruction_error"].to_numpy(dtype=np.float64),
    )
    scenario_path = style_dir / f"scenario_assignments_{style}.parquet"
    assignments = pd.concat([embeddings.reset_index(drop=True), ood], axis=1)
    representation_eligible = leakage["leakage_status"] == "MINIMAL (PASSED)"
    scenario_models_eligible = (
        representation_eligible
        and stability.get("stability_status") == "ALTA"
    )
    assignments["representation_eligible"] = representation_eligible
    assignments["scenario_models_eligible"] = scenario_models_eligible
    assignments.to_parquet(scenario_path, index=False)
    clusterer_path = style_dir / f"scenario_clusterer_{style}.joblib"
    joblib.dump({"clusterer": clusterer, "ood_detector": detector}, clusterer_path)
    result = {
        **metadata,
        "device": str(device),
        "best_checkpoint": str(trainer.best_checkpoint_path.resolve()),
        "embeddings_path": str(embeddings_path.resolve()),
        "scenario_assignments_path": str(scenario_path.resolve()),
        "scenario_models_path": str(clusterer_path.resolve()),
        "regime_model_path": str(regime_model_path.resolve()),
        "scenario_count": len(clusterer.cluster_ids_),
        "scenario_stability": stability,
        "scenario_stability_minimum_ari": ScenarioClusterer.MIN_STABILITY_ARI,
        "identity_leakage": leakage,
        "representation_eligible": representation_eligible,
        "scenario_models_eligible": scenario_models_eligible,
        "history": history,
    }
    (style_dir / "training_manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"[V3] {style}: fuga de activo {leakage['leakage_status']} ({leakage['classifier_eval_accuracy']})")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el motor de representación de mercado V3")
    parser.add_argument("--style", choices=["all", *STYLE_CONFIG], default="all")
    parser.add_argument("--features-dir", type=Path, default=ROOT / "data" / "features" / "crypto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "v3" / "representation")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Dispositivo PyTorch, por ejemplo cpu o cuda",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs y --batch-size deben ser positivos")
    styles = list(STYLE_CONFIG) if args.style == "all" else [args.style]
    results = [
        train_style(style, args.features_dir, args.output_dir, args.epochs, args.batch_size, args.device)
        for style in styles
    ]
    summary_path = args.output_dir / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[V3] Resumen de entrenamiento guardado en {summary_path}")


if __name__ == "__main__":
    main()
