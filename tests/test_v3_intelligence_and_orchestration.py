"""Tests unitarios para el Núcleo de Inteligencia y Meta-Orquestación V3 (Pilares 1 a 4)."""

import numpy as np
import pandas as pd
import pytest

from src.experts.v3_trainer import SpecialistV3Trainer
from src.meta_model.level1_shrinkage import HierarchicalCompetenceMatrix
from src.meta_model.arbitration_v3 import ArbitrationV3Engine
from src.meta_model.specialist_orchestrator import SpecialistOrchestratorV3
from src.forecasting.forecast_engine_v3 import ForecastEngineV3, ForecastV3Output
from scripts.train_specialist_models_v3 import _test_report_status


def test_specialist_v3_trainer_curriculum():
    trainer = SpecialistV3Trainer(min_samples=15)
    rng = np.random.RandomState(42)

    n = 40
    dates = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    episodes = pd.DataFrame({
        "symbol": ["BTCUSDT"] * n,
        "expert_name": ["BreakoutExpert"] * n,
        "style": ["swing_short"] * n,
        "decision_date": dates,
        "outcome_status": ["resolved"] * n,
        "episode_return_R_net": rng.normal(0.2, 1.0, size=n),
        "uniqueness_score": rng.uniform(0.3, 0.9, size=n),
    })

    features = pd.DataFrame({
        "symbol": ["BTCUSDT"] * n,
        "date": dates,
        "donchian_width_20": rng.uniform(0.1, 0.4, size=n),
        "volume_relative_20": rng.uniform(0.8, 2.0, size=n),
        "atr_relative": rng.uniform(0.01, 0.05, size=n),
    })

    model = trainer.train_expert(
        expert_name="BreakoutExpert",
        style="swing_short",
        episodes_df=episodes,
        features_df=features,
        feature_names=["donchian_width_20", "volume_relative_20", "atr_relative"],
        use_curriculum=True,
    )

    assert model is not None
    assert model.classifier is not None
    assert model.regressor_p10 is not None
    assert "auc" in model.metrics
    assert model.metrics["n_samples"] == n


def test_specialist_report_does_not_mark_sparse_test_as_validated():
    assert _test_report_status({"n_samples": 12, "auc": 0.8}, 30)[0] == "trained_test_insufficient"
    assert _test_report_status({"n_samples": 40, "auc": None}, 30)[0] == "trained_test_insufficient"
    assert _test_report_status({"n_samples": 40, "auc": 0.6}, 30)[0] == "trained"


def test_orchestrator_falls_back_to_style_report_for_new_style(tmp_path):
    models_dir = tmp_path / "specialists"
    models_dir.mkdir()
    (models_dir / "training_report_all.json").write_text(
        '{"styles": {"tactical": {}}}', encoding="utf-8"
    )
    (models_dir / "training_report_swing_3d.json").write_text(
        '{"styles": {"swing_3d": {"split_boundaries_utc": '
        '{"train_end_exclusive": "2024-01-04T00:00:00+00:00"}}}}',
        encoding="utf-8",
    )
    orchestrator = SpecialistOrchestratorV3(models_dir, tmp_path / "representation")

    assert orchestrator._train_boundary("swing_3d") == pd.Timestamp(
        "2024-01-04T00:00:00+00:00"
    )


def test_hierarchical_shrinkage_matrix():
    matrix = HierarchicalCompetenceMatrix(min_cell_samples=10, target_edge_threshold_R=0.05)

    # DataFrame con 2 celdas: una con 3 muestras (debe contraerse fuertemente, B alto)
    # y otra con 30 muestras (debe conservar su media empírica, B bajo)
    df_ep = pd.DataFrame({
        "expert_name": ["TrendExpert"] * 33,
        "scenario_id": [0] * 3 + [1] * 30,
        "regime_state": [2] * 33, # Régimen alcista
        "outcome_status": ["resolved"] * 33,
        "episode_return_R_net": [0.8] * 3 + [0.4] * 30,
    })

    matrix.fit(df_ep)
    cell_small = matrix.get_cell("TrendExpert", scenario_id=0, regime_state=2)
    cell_large = matrix.get_cell("TrendExpert", scenario_id=1, regime_state=2)

    # B de celda pequeña debe ser mayor que B de celda grande
    assert cell_small.shrinkage_factor_B > cell_large.shrinkage_factor_B
    assert cell_small.sample_size_n == 3
    assert cell_small.status == "desconocido" # Muestra < min_cell_samples
    assert cell_large.status == "factible"

    # Pesos Nivel 1
    weights = matrix.compute_weights(["TrendExpert"], scenario_id=1, regime_state=2)
    assert weights["TrendExpert"] == pytest.approx(1.0)


def test_arbitration_v3_ood_abstention():
    arbitrator = ArbitrationV3Engine()
    fake_outputs = [{
        "experto": "TrendExpert",
        "estado": "disparado",
        "aplicabilidad": 0.80,
        "direccion": "largo",
    }]

    decision = arbitrator.arbitrate(
        symbol="BTCUSDT",
        expert_outputs=fake_outputs,
        weights_by_expert={"TrendExpert": 1.0},
        is_ood=True, # Out of distribution
    )

    assert decision.is_abstention
    assert decision.decision == "abstencion"
    assert decision.abstention_reason == "escenario_fuera_de_distribucion_ood"


def test_arbitration_v3_conflict_resolution():
    arbitrator = ArbitrationV3Engine()
    # Trend indica largo y Reversal indica corto con pesos balanceados
    fake_outputs = [
        {"experto": "TrendExpert", "estado": "disparado", "aplicabilidad": 0.85, "direccion": "largo", "plan": {"stop": 98.0}},
        {"experto": "ReversalExpert", "estado": "disparado", "aplicabilidad": 0.80, "direccion": "corto", "plan": {"stop": 102.0}},
    ]

    decision = arbitrator.arbitrate(
        symbol="ETHUSDT",
        expert_outputs=fake_outputs,
        weights_by_expert={"TrendExpert": 0.50, "ReversalExpert": 0.50},
        is_ood=False,
    )

    assert not decision.is_abstention
    assert decision.decision == "conflicto"
    assert len(decision.conditional_scenarios) == 2
    directions = [sc["direccion"] for sc in decision.conditional_scenarios]
    assert "largo" in directions and "corto" in directions


def test_forecast_engine_budgeting_btc_limit():
    forecaster = ForecastEngineV3(weekly_budget_top_n=3, max_btc_correlated_fraction=0.34) # máx 1 slot para alta corr BTC

    f1 = ForecastV3Output(
        symbol="ETHUSDT", style="swing_short", horizon_hours=168.0, decision_type="concordancia",
        direction="largo", p_positive=0.75, p_negative=0.10, p_lateral=0.15,
        quantiles={"p10": -0.01, "p25": 0.0, "p50": 0.02, "p75": 0.04, "p90": 0.06},
        expected_magnitude_pct=3.5, expected_net_R=0.60, cost_in_R=0.05,
        is_actionable=True, filter_status="passed", dominant_expert="TrendExpert",
    )
    f2 = ForecastV3Output(
        symbol="SOLUSDT", style="swing_short", horizon_hours=168.0, decision_type="concordancia",
        direction="largo", p_positive=0.70, p_negative=0.15, p_lateral=0.15,
        quantiles={"p10": -0.01, "p25": 0.0, "p50": 0.02, "p75": 0.04, "p90": 0.06},
        expected_magnitude_pct=4.0, expected_net_R=0.50, cost_in_R=0.05,
        is_actionable=True, filter_status="passed", dominant_expert="BreakoutExpert",
    )
    f3 = ForecastV3Output(
        symbol="DOGEUSDT", style="swing_short", horizon_hours=168.0, decision_type="concordancia",
        direction="largo", p_positive=0.65, p_negative=0.20, p_lateral=0.15,
        quantiles={"p10": -0.02, "p25": 0.0, "p50": 0.01, "p75": 0.03, "p90": 0.05},
        expected_magnitude_pct=5.0, expected_net_R=0.40, cost_in_R=0.05,
        is_actionable=True, filter_status="passed", dominant_expert="MomentumExpert",
    )

    correlations = {
        "ETHUSDT": 0.88,  # Alta correlación con BTC (>0.70)
        "SOLUSDT": 0.85,  # Alta correlación con BTC (>0.70)
        "DOGEUSDT": 0.42, # Baja correlación con BTC (<=0.70)
    }

    selected = forecaster.select_budgeted_portfolio(
        candidate_forecasts=[f1, f2, f3],
        candidate_plans={"ETHUSDT": {}, "SOLUSDT": {}, "DOGEUSDT": {}},
        btc_correlations=correlations,
    )

    # ETH entra primero por mayor E[R neto].
    # SOL queda fuera porque el cupo de alta correlación con BTC está lleno (máx 1 slot).
    # DOGE entra como segundo activo por tener baja correlación.
    symbols_selected = [s.symbol for s in selected]
    assert "ETHUSDT" in symbols_selected
    assert "DOGEUSDT" in symbols_selected
    assert "SOLUSDT" not in symbols_selected


def test_forecast_uses_calibrated_specialist_probability():
    arbitration = ArbitrationV3Engine().arbitrate(
        "TESTUSDT",
        [{"experto": "TrendExpert", "estado": "disparado",
          "aplicabilidad": .8, "direccion": "largo"}],
        {"TrendExpert": 1.0},
    )
    forecast = ForecastEngineV3().generate_forecast(
        "TESTUSDT", "swing_3d", 72.0, arbitration, .02,
        calibrated_p_win=.78,
    )

    assert forecast.p_positive == pytest.approx(.78)
    assert forecast.p_negative + forecast.p_positive + forecast.p_lateral == pytest.approx(1.0)


def test_forecast_budget_matches_plans_by_symbol_and_style():
    arbitration = ArbitrationV3Engine().arbitrate(
        "TESTUSDT",
        [{"experto": "TrendExpert", "estado": "disparado",
          "aplicabilidad": .8, "direccion": "largo"}],
        {"TrendExpert": 1.0},
    )
    engine = ForecastEngineV3(weekly_budget_top_n=2, max_btc_correlated_fraction=1.0)
    forecasts = [
        engine.generate_forecast("TESTUSDT", style, 72.0, arbitration, .02)
        for style in ("swing_3d", "swing_7d")
    ]
    plans = {
        ("TESTUSDT", "swing_3d"): {"style": "swing_3d"},
        ("TESTUSDT", "swing_7d"): {"style": "swing_7d"},
    }

    selected = engine.select_budgeted_portfolio(forecasts, plans, {"TESTUSDT": .2})

    assert [item.plan["style"] for item in selected] == ["swing_3d", "swing_7d"]
