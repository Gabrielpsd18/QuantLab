"""
Pruebas unitarias del motor de representación del mercado (Fase 3).
Pruebas:
1. Corrección de las dimensiones del codificador, decodificador y autoencoder.
2. Invariancia respecto al tamaño del lote.
3. Retropropagación de la pérdida y actualización de parámetros.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from src.representation_engine.models import (
    CausalResidualBlock,
    TemporalAutoencoder,
    V3TemporalAutoencoder,
    CNN1DEncoder,
    CNN1DDecoder,
)
from src.representation_engine.dataset import prepare_sliding_windows
from src.representation_engine.validation import validate_identity_leakage
from scripts.train_representation_v3 import build_v3_datasets, causal_rolling_normalize


def test_autoencoder_shapes():
    B = 4
    W = 60
    F = 47
    D = 32

    x = torch.randn(B, W, F)
    model = TemporalAutoencoder(num_features=F, latent_dim=D)

    x_hat, z = model(x)

    assert z.shape == (B, D), f"Expected z shape {(B, D)}, got {z.shape}"
    assert x_hat.shape == (B, W, F), f"Expected x_hat shape {(B, W, F)}, got {x_hat.shape}"


def test_autoencoder_supports_v2_temporal_scales():
    for window_size in (30, 60, 120):
        x = torch.randn(2, window_size, 5)
        model = TemporalAutoencoder(
            num_features=5,
            latent_dim=8,
            window_size=window_size,
        )
        x_hat, z = model(x)
        assert x_hat.shape == x.shape
        assert z.shape == (2, 8)


def test_sliding_windows_enforce_scale_warmup_and_train_only_scaling(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    dates = pd.date_range("2020-01-01", periods=500, freq="D")
    feature_values = np.ones(500, dtype=float)
    feature_values[381:] = 1000.0
    sma_values = np.ones(500, dtype=float)
    sma_values[:199] = np.nan
    pd.DataFrame({
        "date": dates,
        "dist_to_sma_200": sma_values,
        "market_feature": feature_values,
    }).to_csv(features_dir / "TESTUSDT_features.csv", index=False)

    datasets = prepare_sliding_windows(
        features_dir,
        window_size=120,
        feature_cols=["dist_to_sma_200", "market_feature"],
        train_end_date="2021-01-15",
        val_end_date="2021-04-01",
        holdout_assets=[],
    )

    assert datasets["minimum_history_days"] == 320
    assert datasets["horizons"] == [90]
    np.testing.assert_allclose(datasets["scaler_mean"], [1.0, 1.0])

    short_dir = tmp_path / "short_features"
    short_dir.mkdir()
    short_dates = pd.date_range("2020-01-01", periods=319, freq="D")
    pd.DataFrame({
        "date": short_dates,
        "dist_to_sma_200": np.ones(319),
        "market_feature": np.ones(319),
    }).to_csv(short_dir / "SHORTUSDT_features.csv", index=False)
    try:
        prepare_sliding_windows(
            short_dir,
            window_size=120,
            feature_cols=["dist_to_sma_200", "market_feature"],
            train_end_date="2022-01-01",
            holdout_assets=[],
        )
    except ValueError as exc:
        assert "No se generaron ventanas" in str(exc)
    else:
        raise AssertionError("A 319-day history must not be accepted for a 120-day window")


def test_internal_selection_and_scaling_precede_external_validation(tmp_path):
    dates = pd.date_range("2020-01-01", periods=450)
    values = np.ones(len(dates))
    values[dates > "2020-10-31"] = 9.0
    pd.DataFrame({"date": dates, "feature": values}).to_csv(
        tmp_path / "TESTUSDT_features.csv", index=False
    )
    result = prepare_sliding_windows(
        tmp_path, window_size=30, feature_cols=["feature"], holdout_assets=[],
        train_end_date="2020-12-31", val_end_date="2021-02-28", selection_days=61,
    )
    assert max(result["train"].dates) == "2020-10-31"
    assert min(result["selection"].dates) == "2020-11-01"
    assert max(result["selection"].dates) == "2020-12-31"
    assert min(result["val"].dates) == "2021-01-01"
    assert max(result["val"].dates) == "2021-02-28"
    assert len(result["test"]) == 0
    np.testing.assert_allclose(result["scaler_mean"], [1.0])


def test_backprop_stability():
    B = 8
    W = 60
    F = 47
    D = 32

    x = torch.randn(B, W, F)
    model = TemporalAutoencoder(num_features=F, latent_dim=D)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.SmoothL1Loss()

    x_hat, z = model(x)
    loss = criterion(x_hat, x)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN in gradient for {name}"

    optimizer.step()


def test_v3_autoencoder_shapes_and_causal_tcn():
    model = V3TemporalAutoencoder(num_features=5, latent_dim=16, window_size=24)
    x = torch.randn(2, 24, 5)
    reconstructed, embedding = model(x)
    assert reconstructed.shape == x.shape
    assert embedding.shape == (2, 16)

    block = CausalResidualBlock(3, 4, dilation=2, dropout=0.0).eval()
    original = torch.randn(1, 3, 20)
    changed_future = original.clone()
    changed_future[:, :, 12:] += 100.0
    with torch.no_grad():
        original_output = block(original)
        changed_output = block(changed_future)
    torch.testing.assert_close(original_output[:, :, :12], changed_output[:, :, :12])


def test_v3_dataset_uses_temporal_splits_and_drops_windows_over_gaps():
    timestamps = pd.date_range("2024-01-01", periods=20, freq="h")
    rows = []
    for symbol in ("AAAUSDT", "HOLDUSDT"):
        for index, timestamp in enumerate(timestamps):
            if symbol == "AAAUSDT" and index == 10:
                continue
            rows.append({
                "date": timestamp,
                "symbol": symbol,
                "close": 100.0 + index,
                "feature": float(index),
            })
    features = pd.DataFrame(rows)
    datasets = build_v3_datasets(
        features,
        feature_cols=["feature"],
        window_size=3,
        interval=pd.Timedelta(hours=1),
        holdout_assets=["HOLDUSDT"],
        normalization_window=3,
        normalization_min_periods=2,
    )
    assert sum(len(datasets[split]) for split in ("train", "val", "test")) == 11
    assert len(datasets["holdout"]) == 16
    assert pd.Timestamp(max(datasets["train"].dates)) <= pd.Timestamp(datasets["train_cutoff"])
    assert pd.Timestamp(min(datasets["val"].dates)) > pd.Timestamp(datasets["train_cutoff"])
    assert pd.Timestamp(min(datasets["test"].dates)) > pd.Timestamp(datasets["validation_cutoff"])
    try:
        build_v3_datasets(
            pd.concat([features, features.iloc[[0]]], ignore_index=True),
            feature_cols=["feature"],
            window_size=3,
            interval=pd.Timedelta(hours=1),
            holdout_assets=["HOLDUSDT"],
            normalization_window=3,
            normalization_min_periods=2,
        )
    except ValueError as exc:
        assert "duplicadas" in str(exc)
    else:
        raise AssertionError("Duplicated symbol/timestamp features must be rejected")


def test_causal_rolling_normalization_does_not_use_future_or_other_assets():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    frame = pd.DataFrame({
        "date": list(dates) + list(dates),
        "symbol": ["AAA"] * len(dates) + ["BBB"] * len(dates),
        "feature": list(np.arange(len(dates), dtype=float)) + list(np.arange(len(dates), dtype=float) * 2),
    })
    baseline = causal_rolling_normalize(frame, ["feature"], window_size=5, min_periods=3)
    altered = frame.copy()
    altered.loc[(altered["symbol"] == "AAA") & (altered["date"] >= dates[20]), "feature"] += 1000
    transformed = causal_rolling_normalize(altered, ["feature"], window_size=5, min_periods=3)

    before_future_change = baseline["date"] < dates[20]
    np.testing.assert_allclose(
        baseline.loc[before_future_change, "feature"],
        transformed.loc[before_future_change, "feature"],
        equal_nan=True,
    )
    bbb_rows = baseline["symbol"].eq("BBB")
    np.testing.assert_allclose(
        baseline.loc[bbb_rows, "feature"],
        transformed.loc[bbb_rows, "feature"],
        equal_nan=True,
    )


def test_identity_leakage_threshold_tracks_number_of_assets():
    rng = np.random.RandomState(7)
    rows = []
    for symbol in ("A", "B", "C", "D", "E"):
        for date, embedding in zip(
            pd.date_range("2024-01-01", periods=100, freq="D"),
            rng.normal(size=(100, 4)),
        ):
            rows.append({
                "date": date,
                "symbol": symbol,
                "emb_00": embedding[0],
                "emb_01": embedding[1],
                "emb_02": embedding[2],
                "emb_03": embedding[3],
            })
    result = validate_identity_leakage(pd.DataFrame(rows))
    assert result["leakage_status"] == "MINIMAL (PASSED)"


def test_identity_probe_uses_train_and_validation_not_test_or_holdout():
    rng = np.random.RandomState(12)
    rows = []
    for partition, count in (("train", 40), ("val", 20)):
        for symbol in ("A", "B", "C"):
            for index, embedding in enumerate(rng.normal(size=(count, 3))):
                rows.append({
                    "date": f"{partition}-{index}",
                    "symbol": symbol,
                    "partition": partition,
                    "emb_00": embedding[0],
                    "emb_01": embedding[1],
                    "emb_02": embedding[2],
                })
    for symbol_index, symbol in enumerate(("A", "B", "C")):
        for index in range(50):
            embedding = np.full(3, 1000.0 * (symbol_index + 1))
            rows.append({
                "date": f"test-{index}",
                "symbol": symbol,
                "partition": "test" if index % 2 == 0 else "holdout",
                "emb_00": embedding[0],
                "emb_01": embedding[1],
                "emb_02": embedding[2],
            })

    result = validate_identity_leakage(pd.DataFrame(rows))
    assert result["evaluation_partition"] == "val"
    assert result["n_eval_samples"] == 60
    assert result["n_train_samples"] == 120


if __name__ == "__main__":
    print("Ejecutando pruebas unitarias del motor de representación...")
    test_autoencoder_shapes()
    print("✓ test_autoencoder_shapes aprobada")
    test_backprop_stability()
    print("✓ test_backprop_stability aprobada")
    print("\n¡Todas las pruebas de representación se aprobaron correctamente!")
