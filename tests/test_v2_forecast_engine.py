import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.forecasting import (
    ForecastComponent,
    ForecastEngine,
    ForecastEstimate,
    ForecastRequest,
)
from src.meta_model.forecast import forecast_for_decision


def _estimate(
    *,
    kind="conditional",
    observations=120,
    blocks=8,
    quantiles_calibrated=True,
    probabilities_calibrated=True,
    training_end="2023-06-30",
    calibration_end="2023-12-01",
):
    return ForecastEstimate(
        horizon_days=7,
        source="test-provider",
        distribution_kind=kind,
        return_quantiles={
            "p10": -0.10,
            "p25": -0.03,
            "p50": 0.01,
            "p75": 0.05,
            "p90": 0.12,
        },
        class_probabilities={
            "positive": 0.55,
            "negative": 0.30,
            "lateral": 0.15,
        },
        quantiles_calibrated=quantiles_calibrated,
        probabilities_calibrated=probabilities_calibrated,
        calibration_observations=observations,
        calibration_date_blocks=blocks,
        training_data_end=pd.Timestamp(training_end, tz="UTC"),
        calibration_data_end=pd.Timestamp(calibration_end, tz="UTC"),
    )


def _request(**updates):
    values = {
        "symbol": "ADAUSDT",
        "decision_date": pd.Timestamp("2024-01-01", tz="UTC"),
        "horizon_days": 7,
        "spot_price": 100.0,
        "orchestration_decision": "single_expert",
        "aggregate_estimate": _estimate(),
    }
    values.update(updates)
    return ForecastRequest(**values)


def test_forecast_returns_calibrated_distribution_and_price_ranges():
    result = ForecastEngine().forecast(_request())

    assert result.status == "forecast"
    assert result.forecast.return_quantiles["p10"] == pytest.approx(-0.10)
    assert result.forecast.price_quantiles["p10"] == pytest.approx(90.0)
    assert result.forecast.price_quantiles["p90"] == pytest.approx(112.0)
    assert result.forecast.class_probabilities["positive"] == pytest.approx(0.55)
    assert result.input_window == 30
    assert result.research_only is True


def test_forecast_uses_arbitration_and_requires_the_selected_distribution():
    request = _request()
    abstention = forecast_for_decision(request, {
        "decision": "abstain", "reason": "sin_experto_factible",
    })
    assert abstention.status == "abstain"
    assert abstention.reason == "sin_experto_factible"
    assert abstention.forecast is None

    decision = {
        "decision": "single_expert",
        "experts": [{"expert": "TrendExpert", "direction": "largo", "weight": 1.0}],
    }
    assert forecast_for_decision(request, decision).reason == "sin_distribucion_de_expertos"
    selected = replace(
        request, aggregate_estimate=None,
        conditional_scenarios=(ForecastComponent("TrendExpert", 1.0, "largo", _estimate()),),
    )
    assert forecast_for_decision(selected, decision).status == "forecast"


def test_forecast_abstains_when_calibration_support_is_insufficient():
    estimate = _estimate(observations=29, blocks=8)

    result = ForecastEngine().forecast(_request(aggregate_estimate=estimate))

    assert result.status == "abstain"
    assert result.reason == "uncalibrated_or_insufficient_evidence"
    assert result.forecast is None


def test_ood_abstains_and_only_exposes_calibrated_reference():
    result = ForecastEngine().forecast(_request(
        is_ood=True,
        reference_estimate=_estimate(kind="unconditional"),
    ))

    assert result.status == "abstain"
    assert result.reason == "scenario_ood"
    assert result.forecast is None
    assert result.reference.class_probabilities["positive"] == pytest.approx(0.55)


def test_conflict_preserves_conditional_scenarios_without_averaging():
    components = (
        ForecastComponent("TrendExpert", 0.5, "largo", _estimate()),
        ForecastComponent("MomentumExpert", 0.5, "corto", _estimate()),
    )

    result = ForecastEngine().forecast(_request(
        orchestration_decision="conflict",
        orchestration_reason="direction_conflict",
        aggregate_estimate=None,
        conditional_scenarios=components,
    ))

    assert result.status == "abstain"
    assert result.reason == "direction_conflict"
    assert result.forecast is None
    assert len(result.conditional_scenarios) == 2
    assert "TrendExpert" in result.conditional_scenarios[0].source
    assert "MomentumExpert" in result.conditional_scenarios[1].source


def test_conflict_uses_precomputed_mixture_and_preserves_each_expert():
    components = (
        ForecastComponent("TrendExpert", 0.5, "largo", _estimate()),
        ForecastComponent("MomentumExpert", 0.5, "corto", _estimate()),
    )

    result = ForecastEngine().forecast(_request(
        orchestration_decision="conflict",
        aggregate_estimate=_estimate(kind="mixture"),
        conditional_scenarios=components,
    ))

    assert result.status == "forecast"
    assert result.reason == "expert_conflict_mixture"
    assert result.forecast.distribution_kind == "mixture"
    assert len(result.conditional_scenarios) == 2


def test_consensus_requires_a_precomputed_mixture_distribution():
    components = (
        ForecastComponent("TrendExpert", 0.5, "largo", _estimate()),
        ForecastComponent("MomentumExpert", 0.5, "largo", _estimate()),
    )
    result = ForecastEngine().forecast(_request(
        orchestration_decision="consensus",
        aggregate_estimate=_estimate(kind="mixture"),
        conditional_scenarios=components,
    ))

    assert result.status == "forecast"
    assert result.forecast.distribution_kind == "mixture"


def test_engine_rejects_reserved_2025_and_calibration_lookahead():
    with pytest.raises(ValueError, match="test final 2025"):
        ForecastEngine().forecast(_request(
            decision_date=pd.Timestamp("2025-06-01", tz="UTC"),
        ))

    with pytest.raises(ValueError, match="deben preceder"):
        ForecastEngine().forecast(_request(
            aggregate_estimate=_estimate(calibration_end="2024-01-01"),
        ))


def test_engine_rejects_crossed_quantiles_and_invalid_probability_mass():
    crossed = replace(
        _estimate(),
        return_quantiles={
            "p10": -0.10,
            "p25": 0.02,
            "p50": 0.01,
            "p75": 0.05,
            "p90": 0.12,
        },
    )
    with pytest.raises(ValueError, match="no pueden cruzarse"):
        ForecastEngine().forecast(_request(aggregate_estimate=crossed))

    invalid_probabilities = replace(
        _estimate(),
        class_probabilities={
            "positive": 0.55,
            "negative": 0.30,
            "lateral": 0.10,
        },
    )
    with pytest.raises(ValueError, match="sumar 1"):
        ForecastEngine().forecast(_request(aggregate_estimate=invalid_probabilities))
