"""
Pruebas unitarias de los Modelos Especialistas de Trading (Módulo 05).
Plataforma de investigación cuantitativa QuantLab ML.

Verifica:
1. Contrato de salida unificado para los 5 expertos especialistas.
2. Coherencia de rangos: aplicabilidad [0, 1], p_exito [0, 1], cuantiles P10 <= P50 <= P90.
3. Evaluación y entrenamiento de las versiones V1 y V2 (Meta-labeling).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.experts import (
    TrendExpert,
    ReversalExpert,
    BreakoutExpert,
    VolatilityExpert,
    MomentumExpert,
)


def make_dummy_market_row(custom_vals=None) -> pd.Series:
    """Crea una observación sintética con todas las variables necesarias."""
    base = {
        "date": "2024-05-10",
        "symbol": "BTCUSDT",
        "close": 60000.0,
        "adx_14": 28.5,
        "dist_to_sma_20": 0.015,
        "dist_to_sma_50": 0.045,
        "dist_to_sma_200": 0.12,
        "sma_slope_20": 0.002,
        "macd_histogram": 0.0015,
        "macd_line": 0.003,
        "rsi_14": 58.0,
        "stoch_k_14": 62.0,
        "bollinger_pctb": 0.75,
        "bollinger_bandwidth": 0.28,
        "bollinger_squeeze": 0.0,
        "donchian_width_20": 0.22,
        "donchian_dist_upper_20": 0.008,
        "donchian_dist_lower_20": 0.15,
        "volume_relative_20": 1.35,
        "taker_buy_ratio": 0.54,
        "obv_zscore_60": 0.85,
        "roc_5": 0.02,
        "roc_10": 0.045,
        "roc_20": 0.08,
        "volatility_ratio_20": 1.15,
        "vol_realized_10d": 0.035,
        "vol_realized_20d": 0.038,
        "volume_change": 0.25,
        "range_compression_20": 0.42,
        "atr_relative": 0.042,
        "sr_dist_support": 0.05,
        "sr_dist_resistance": 0.02,
        "fwd_return_14d": 0.035,
        "fwd_threshold_14d": 0.025,
        "cost_in_r": 0.05,
    }
    if custom_vals:
        base.update(custom_vals)
    return pd.Series(base)


def test_standard_output_contract():
    """Verifica el contrato de salida estándar en todos los expertos."""
    experts = [
        TrendExpert(version="V1"),
        ReversalExpert(version="V1"),
        BreakoutExpert(version="V1"),
        VolatilityExpert(version="V1"),
        MomentumExpert(version="V1"),
    ]

    row = make_dummy_market_row()

    for expert in experts:
        signal = expert.predict_instance(row)

        # Campos obligatorios del contrato de salida
        assert "experto" in signal
        assert "version" in signal
        assert "estado" in signal
        assert "aplicabilidad" in signal
        assert "direccion" in signal
        assert "p_exito" in signal
        assert "cuantiles_retorno" in signal
        assert "invalidacion" in signal
        assert "objetivo" in signal
        assert "incertidumbre" in signal
        assert "traza_reglas" in signal
        assert "plan" in signal
        assert "espera" in signal
        assert "p_equilibrio" in signal
        assert "p_exito_calibrado" in signal

        # Rangos válidos
        assert signal["estado"] in ("inactivo", "setup", "disparado")
        assert 0.0 <= signal["aplicabilidad"] <= 1.0
        assert signal["direccion"] in ("largo", "corto", "neutral")
        assert 0.0 <= signal["p_exito"] <= 1.0
        assert 0.0 <= signal["incertidumbre"] <= 1.0

        q = signal["cuantiles_retorno"]
        assert q["p10"] <= q["p50"] <= q["p90"]

    trend = TrendExpert(version="V1", horizon_days=14)
    trend_signal = trend.predict_instance(row)
    assert trend_signal["plan"]["entrada"]["tipo"] == "apertura_siguiente"
    assert trend_signal["espera"]["dias_maximos"] == 14
    assert np.isclose(trend_signal["p_equilibrio"], 0.39375)
    assert trend_signal["p_exito_calibrado"] is False


def test_meta_labeling_training_and_evaluation():
    """Verifica el ajuste y evaluación de la versión V2 (Meta-labeling con ML)."""
    np.random.seed(42)
    rows = []
    for i in range(150):
        # Generar datos simulados con tendencia alcista
        ret = np.random.normal(0.02, 0.04)
        c_vals = {
            "adx_14": np.random.uniform(22.0, 35.0),
            "dist_to_sma_20": np.random.normal(0.01, 0.02),
            "dist_to_sma_50": np.random.uniform(0.02, 0.08),
            "sma_slope_20": 0.002,
            "macd_histogram": 0.001,
            "fwd_return_14d": ret,
            "fwd_threshold_14d": 0.025,
        }
        rows.append(make_dummy_market_row(c_vals))

    df_train = pd.DataFrame(rows)

    trend_v2 = TrendExpert(version="V2", horizon_days=14)
    trend_v2.fit(df_train, calibration_df=df_train)

    assert trend_v2.is_fitted
    assert trend_v2.classifier is not None
    assert trend_v2.calibrator is not None

    # Evaluar desempeño
    metrics = trend_v2.evaluate_dataset(df_train)
    assert metrics["n_eventos"] > 0
    assert 0.0 <= metrics["hit_rate"] <= 1.0
    assert metrics["profit_factor"] >= 0.0
    assert trend_v2.predict_instance(df_train.iloc[0])["p_exito_calibrado"] is True


def test_v3_is_not_mislabeled_as_gradient_boosting():
    try:
        TrendExpert(version="V3")
    except NotImplementedError as exc:
        assert "modelo temporal" in str(exc)
    else:
        raise AssertionError("V3 should remain unavailable until its temporal model exists")


def test_v2_episode_training_uses_net_R_targets():
    rows = []
    for index in range(120):
        row = make_dummy_market_row().to_dict()
        row.update({
            "playbook_state": "disparado",
            "outcome_status": "resolved",
            "episode_return_R": 1.0 if index % 2 else -0.8,
            "sample_weight": 1.0,
            "adx_14": 24.0 + index / 20,
            "higher_highs_ratio_20": 0.6,
            "lower_lows_ratio_20": 0.2,
        })
        rows.append(row)
    episodes = pd.DataFrame(rows)

    expert = TrendExpert(horizon_days=14, version="V2")
    expert.fit_episodes(episodes.iloc[:60], calibration_episodes=episodes.iloc[60:])

    assert expert.is_fitted
    assert expert.calibrator is not None
    assert expert.predict_instance(episodes.iloc[0])["p_exito_calibrado"] is True
    metrics = expert.evaluate_episodes(episodes.iloc[60:])
    assert metrics["n_episodes"] == 60
    assert metrics["mean_R"] == pytest.approx(0.1)


if __name__ == "__main__":
    print("Ejecutando pruebas unitarias de los Modelos Especialistas (Módulo 05)...")
    test_standard_output_contract()
    print("✓ test_standard_output_contract aprobada (todos los expertos cumplen el contrato)")
    test_meta_labeling_training_and_evaluation()
    print("✓ test_meta_labeling_training_and_evaluation aprobada (V2 entrenado y evaluado)")
    print("\n¡Todas las pruebas de especialistas fueron aprobadas correctamente!")
