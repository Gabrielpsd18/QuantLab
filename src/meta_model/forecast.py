"""Connect the orchestration decision to the probabilistic forecast contract."""

from dataclasses import replace
from typing import Mapping

from src.forecasting.forecast_engine import ForecastEngine, ForecastRequest, ForecastResult


def forecast_for_decision(request: ForecastRequest, decision: Mapping) -> ForecastResult:
    """Keep only estimates that correspond to the experts selected by A/C."""
    status = decision["decision"]
    reason = decision.get("reason")
    if status == "abstain":
        return ForecastEngine().forecast(replace(
            request,
            orchestration_decision="abstain",
            orchestration_reason=reason,
            aggregate_estimate=None,
            conditional_scenarios=(),
        ))

    selected = {expert["expert"]: expert for expert in decision["experts"]}
    components = tuple(
        replace(component, weight=selected[component.expert]["weight"])
        for component in request.conditional_scenarios
        if component.expert in selected and component.direction == selected[component.expert]["direction"]
    )
    if status not in {"single_expert", "consensus"}:
        raise ValueError(f"Decisión A/C desconocida: {status}")
    if {component.expert for component in components} != set(selected):
        return forecast_for_decision(request, {
            "decision": "abstain", "reason": "sin_distribucion_de_expertos",
        })
    if status == "single_expert":
        aggregate = components[0].estimate
    else:
        # An aggregate mixture must come from a provider, with weights and provenance
        # attached to the same components. Quantile averaging is not a mixture.
        original = {component.expert: component for component in request.conditional_scenarios}
        if request.aggregate_estimate is None or set(original) != set(selected) or any(
            abs(component.weight - original[component.expert].weight) > 1e-6
            for component in components
        ):
            return forecast_for_decision(request, {
                "decision": "abstain", "reason": "mezcla_no_coincide_con_arbitraje",
            })
        aggregate = request.aggregate_estimate
    return ForecastEngine().forecast(replace(
        request,
        orchestration_decision=status,
        orchestration_reason=reason,
        aggregate_estimate=aggregate,
        conditional_scenarios=components,
    ))
