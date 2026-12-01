"""
Pruebas unitarias del motor de descubrimiento de escenarios (Fase 4).
Plataforma de investigación QuantLab ML.

Verifica:
1. Agrupamiento con reducción PCA, HDBSCAN y asignación blanda con GMM.
2. Detección fuera de distribución (OOD) ante vectores anómalos o ruido.
3. Purga temporal de eventos solapados (embargo) para independencia estadística.
4. Registro de escenarios y recuperación de casos análogos con exclusión temporal.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.scenario_engine.clustering import ScenarioClusterer
from src.scenario_engine.ood import OODDetector
from src.scenario_engine.scenario_analysis import (
    ScenarioAnalyzer,
    benjamini_hochberg,
    purge_overlapping_episodes,
)
from src.scenario_engine.scenario_registry import ScenarioRegistry
from src.feature_engine.labels import MAX_HORIZON_DAYS


def test_scenario_clusterer_fit_predict():
    """Verifica el agrupamiento en el espacio latente y probabilidades blandas."""
    np.random.seed(42)
    # Generar 600 puntos latentes en 32 dimensiones distribuidos en 3 grupos
    c1 = np.random.normal(loc=-1.0, scale=0.3, size=(200, 32))
    c2 = np.random.normal(loc=0.0, scale=0.3, size=(200, 32))
    c3 = np.random.normal(loc=1.0, scale=0.3, size=(200, 32))
    z_train = np.vstack([c1, c2, c3])

    clusterer = ScenarioClusterer(
        min_cluster_size=50,
        min_samples=15,
        pca_components=8,
        n_clusters_gmm=3,
        random_state=42,
    )
    clusterer.fit(z_train)

    assert clusterer.is_fitted
    assert len(clusterer.cluster_ids_) == 3
    assert len(clusterer.centroids_) == 3

    # Probar predicción dura y blanda
    preds = clusterer.predict(z_train)
    probs = clusterer.predict_proba(z_train)

    assert preds.shape == (600,)
    assert probs.shape == (600, 3)
    # Las probabilidades deben sumar ~1.0
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(600), rtol=1e-5)

    # Evaluación de estabilidad
    stability = clusterer.evaluate_stability(z_train, n_bootstraps=3, subsample_ratio=0.8)
    assert "mean_ari" in stability
    assert stability["mean_ari"] >= 0.50


def test_scenario_stability_uses_fixed_validation_and_contiguous_date_blocks():
    rng = np.random.RandomState(17)
    train = np.vstack([
        rng.normal(loc=-2.0, scale=0.25, size=(240, 6)),
        rng.normal(loc=0.0, scale=0.25, size=(240, 6)),
        rng.normal(loc=2.0, scale=0.25, size=(240, 6)),
    ])
    validation = np.vstack([
        rng.normal(loc=-2.0, scale=0.25, size=(80, 6)),
        rng.normal(loc=0.0, scale=0.25, size=(80, 6)),
        rng.normal(loc=2.0, scale=0.25, size=(80, 6)),
    ])
    clusterer = ScenarioClusterer(
        min_cluster_size=40,
        min_samples=10,
        pca_components=None,
        n_clusters_gmm=3,
        random_state=17,
    ).fit(train)

    stability = clusterer.evaluate_stability(
        train,
        n_bootstraps=2,
        evaluation_z=validation,
        groups=np.repeat(np.arange(240), 3),
        block_size=12,
    )

    assert stability["evaluation_partition"] == "fixed_validation"
    assert stability["bootstrap_sampling"] == "contiguous_group_blocks"
    assert stability["evaluation_samples"] == len(validation)
    assert stability["mean_ari"] is not None


def test_scenario_stability_does_not_report_success_for_too_little_data():
    rng = np.random.RandomState(5)
    train = rng.normal(size=(120, 4))
    clusterer = ScenarioClusterer(
        min_cluster_size=20,
        min_samples=5,
        pca_components=None,
        n_clusters_gmm=2,
    ).fit(train)

    stability = clusterer.evaluate_stability(train[:80], evaluation_z=train[:80])

    assert stability["mean_ari"] is None
    assert stability["stability_status"] == "INSUFFICIENT_DATA"


def test_ood_detector():
    """Verifica que vectores anómalos sean etiquetados como estructura desconocida."""
    np.random.seed(42)
    z_normal = np.random.normal(loc=0.0, scale=0.5, size=(400, 32))

    clusterer = ScenarioClusterer(min_cluster_size=40, n_clusters_gmm=2, random_state=42)
    clusterer.fit(z_normal)

    ood = OODDetector(clusterer=clusterer, density_quantile=0.05, dist_multiplier=1.2)
    ood.fit(z_normal)

    # Vector normal vs vector extremo anómalo
    z_test_normal = np.random.normal(loc=0.0, scale=0.5, size=(10, 32))
    z_test_extreme = np.random.normal(loc=15.0, scale=1.0, size=(10, 32))  # Muy lejano

    res_normal = ood.score_ood(z_test_normal)
    res_extreme = ood.score_ood(z_test_extreme)

    assert len(res_normal) == 10
    assert len(res_extreme) == 10

    # Los vectores extremos deben marcarse como OOD (estructura desconocida)
    assert res_extreme["is_ood"].all()
    assert (res_extreme["verdict"] == "estructura_desconocida").all()
    assert (res_extreme["primary_scenario"] == -1).all()
    assert (res_extreme["ood_score"] > 0.5).all()


def test_purge_overlapping_episodes():
    """Verifica que observaciones consecutivas o cercanas del mismo activo se unifiquen."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    df_symbol_a = pd.DataFrame({
        "symbol": ["BTCUSDT"] * 10,
        "date": dates,
        "confidence": [0.7, 0.8, 0.95, 0.85, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2],
        "primary_scenario": [1] * 10,
        "fwd_return_14d": [0.05] * 10,
    })

    # Con un embargo de 15 días, las 10 velas consecutivas deben colapsar en 1 único episodio representativo
    purged = purge_overlapping_episodes(df_symbol_a, embargo_days=15, score_col="confidence")
    assert len(purged) == 1
    # La fila seleccionada debe ser la de máxima confianza (0.95)
    assert purged.iloc[0]["confidence"] == 0.95


def test_default_embargo_covers_longest_forecast_horizon():
    dates = pd.date_range("2024-01-01", periods=200, freq="D")
    frame = pd.DataFrame({
        "symbol": ["BTCUSDT"] * len(dates),
        "date": dates,
        "confidence": np.linspace(0.0, 1.0, len(dates)),
        "primary_scenario": [1] * len(dates),
    })

    purged = purge_overlapping_episodes(frame)

    assert MAX_HORIZON_DAYS == 90
    assert len(purged) == 2
    assert (purged["date"].diff().dropna().dt.days > MAX_HORIZON_DAYS).all()


def test_benjamini_hochberg_adjusts_scenario_p_values():
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.04, 0.04])


def test_scenario_catalog_statistics_use_training_data_only():
    train_dates = pd.date_range("2020-01-01", periods=5, freq="D")
    test_dates = pd.date_range("2021-01-01", periods=30, freq="D")
    train = pd.DataFrame({
        "date": train_dates,
        "symbol": "BTCUSDT",
        "partition": "train",
        "primary_scenario": 0,
        "confidence": 0.9,
        "feature": 1.0,
        **{f"fwd_return_{h}d": 0.01 for h in (7, 14, 30, 90)},
    })
    test = pd.DataFrame({
        "date": test_dates,
        "symbol": "BTCUSDT",
        "partition": "test",
        "primary_scenario": 0,
        "confidence": 0.9,
        "feature": 100.0,
        **{f"fwd_return_{h}d": 0.9 for h in (7, 14, 30, 90)},
    })
    all_data = pd.concat([train, test], ignore_index=True)

    profile = ScenarioAnalyzer(embargo_days=0).profile_scenario(
        df_all=all_data,
        scenario_id=0,
        feature_cols=["feature"],
        unconditional_means={"feature": 1.0},
    )

    assert profile["estadisticas_estructurales"]["feature"] == 1.0
    assert profile["frecuencia_historica"] == 1.0
    assert profile["resultados_posteriores"]["14d"]["media"] == 0.01


def test_scenario_registry_and_similar_cases():
    """Verifica la persistencia y recuperación de casos análogos con embargo temporal."""
    registry = ScenarioRegistry(version="test_v1")

    # Registrar escenario
    registry.register_scenario(
        scenario_id=1,
        nombre_interpretado="Consolidación alcista y compresión",
        embedding_centroide=np.zeros(32),
        duracion_media_velas=12.5,
        activos_donde_aparece={"BTCUSDT": 20, "ETHUSDT": 15},
        frecuencia_historica=0.15,
        resultados_posteriores={
            "7d": {"n": 50, "media": 0.02, "mediana": 0.015, "prob_pos": 0.62},
            "14d": {"n": 50, "media": 0.04, "mediana": 0.035, "prob_pos": 0.65},
            "30d": {"n": 50, "media": 0.08, "mediana": 0.06, "prob_pos": 0.58},
            "90d": {"n": 50, "media": 0.12, "mediana": 0.10, "prob_pos": 0.58},
        },
        estabilidad_entre_versiones=0.89,
        es_valido_oos=True,
    )

    assert 1 in registry.scenarios
    assert registry.scenarios[1]["nombre_interpretado"] == "Consolidación alcista y compresión"

    # Configurar base histórica
    emb_cols = [f"emb_{i:02d}" for i in range(32)]
    mock_data = []
    for i in range(20):
        row = {
            "symbol": "BTCUSDT" if i < 10 else "ETHUSDT",
            "date": f"2024-01-{(i % 10) + 1:02d}",
            "primary_scenario": 1,
            "scenario_name": "Consolidación alcista",
            "fwd_return_7d": 0.02,
            "fwd_return_14d": 0.04,
            "fwd_return_30d": 0.07,
            "fwd_return_90d": 0.10,
        }
        for col_idx, col_name in enumerate(emb_cols):
            row[col_name] = 0.1 * (col_idx + 1) + (0.01 * i)
        mock_data.append(row)

    df_cases = pd.DataFrame(mock_data)
    registry.set_historical_database(df_cases)

    # Consulta con embargo temporal:
    # El embargo de 90 días excluye casos cercanos del mismo activo.
    q_vec = np.array([0.1 * (col_idx + 1) for col_idx in range(32)], dtype=np.float32)
    similar = registry.retrieve_similar_cases(
        query_z=q_vec,
        query_symbol="BTCUSDT",
        query_date="2024-01-05",
        k=3,
        embargo_days=MAX_HORIZON_DAYS,
    )

    assert len(similar) > 0
    # No debe haber casos de BTCUSDT en el rango de embargo
    assert (similar["symbol"] == "ETHUSDT").all()
    assert (pd.to_datetime(similar["date"], utc=True) < pd.Timestamp("2024-01-05", tz="UTC")).all()


def test_case_retrieval_excludes_future_and_nontraining_rows():
    registry = ScenarioRegistry()
    registry.set_historical_database(pd.DataFrame({
        "symbol": ["BTCUSDT", "ETHUSDT", "ETHUSDT", "ETHUSDT"],
        "date": ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-01"],
        "partition": ["train", "train", "train", "test"],
        "primary_scenario": [0, 0, 0, 0],
        "scenario_name": ["trend"] * 4,
        **{f"fwd_return_{h}d": [0.01] * 4 for h in (7, 14, 30, 90)},
        "emb_00": [1.0, 1.0, 1.0, 1.0],
        "emb_01": [0.0, 0.0, 0.0, 0.0],
    }))

    cases = registry.retrieve_similar_cases(
        query_z=np.array([1.0, 0.0]),
        query_symbol="BTCUSDT",
        query_date="2024-01-03",
        k=5,
        embargo_days=90,
    )

    assert cases["symbol"].tolist() == ["ETHUSDT"]
    assert cases["date"].tolist() == ["2024-01-02"]


if __name__ == "__main__":
    print("Ejecutando pruebas unitarias del motor de escenarios (Fase 4)...")
    test_scenario_clusterer_fit_predict()
    print("✓ test_scenario_clusterer_fit_predict aprobada")
    test_ood_detector()
    print("✓ test_ood_detector aprobada")
    test_purge_overlapping_episodes()
    print("✓ test_purge_overlapping_episodes aprobada")
    test_scenario_registry_and_similar_cases()
    print("✓ test_scenario_registry_and_similar_cases aprobada")
    print("\n¡Todas las pruebas del Módulo 4 fueron aprobadas exitosamente!")
