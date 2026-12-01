"""Fail-closed research forecast output validation for V2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.feature_engine.labels import HORIZON_WINDOWS as HORIZON_INPUT_WINDOWS

QUANTILE_KEYS = ("p10", "p25", "p50", "p75", "p90")
CLASS_KEYS = ("positive", "negative", "lateral")
FINAL_TEST_YEAR = 2025
MIN_CALIBRATION_OBSERVATIONS = 30
MIN_CALIBRATION_DATE_BLOCKS = 6
_DISTRIBUTION_KINDS = {"conditional", "mixture", "unconditional"}


@dataclass(frozen=True)
class ForecastEstimate:
    """A model/provider estimate with explicit calibration provenance."""

    horizon_days: int
    source: str
    distribution_kind: str
    return_quantiles: Optional[Mapping[str, float]]
    class_probabilities: Optional[Mapping[str, float]]
    quantiles_calibrated: bool
    probabilities_calibrated: bool
    calibration_observations: int
    calibration_date_blocks: int
    training_data_end: pd.Timestamp
    calibration_data_end: pd.Timestamp


@dataclass(frozen=True)
class ForecastComponent:
    """One conditional expert distribution kept separate in a mixture."""

    expert: str
    weight: float
    direction: str
    estimate: ForecastEstimate


@dataclass(frozen=True)
class ForecastRequest:
    """Point-in-time inputs and precomputed forecasts for one asset/horizon."""

    symbol: str
    decision_date: pd.Timestamp
    horizon_days: int
    spot_price: float
    orchestration_decision: str
    scenario_id: Optional[int] = None
    is_ood: bool = False
    orchestration_reason: Optional[str] = None
    source_partition: str = "inference"
    aggregate_estimate: Optional[ForecastEstimate] = None
    conditional_scenarios: Tuple[ForecastComponent, ...] = ()
    reference_estimate: Optional[ForecastEstimate] = None


@dataclass(frozen=True)
class ForecastView:
    """Only calibrated estimates are exposed to consumers."""

    source: str
    distribution_kind: str
    return_quantiles: Optional[Mapping[str, float]]
    price_quantiles: Optional[Mapping[str, float]]
    class_probabilities: Optional[Mapping[str, float]]
    quantiles_status: str
    probabilities_status: str
    calibration_observations: int
    calibration_date_blocks: int
    training_data_end: pd.Timestamp
    calibration_data_end: pd.Timestamp


@dataclass(frozen=True)
class ForecastResult:
    """Research forecast result; abstention is explicit and never fabricated."""

    symbol: str
    decision_date: pd.Timestamp
    horizon_days: int
    input_window: int
    status: str
    reason: Optional[str]
    scenario_id: Optional[int]
    is_ood: bool
    forecast: Optional[ForecastView]
    reference: Optional[ForecastView]
    conditional_scenarios: Tuple[ForecastView, ...]
    research_only: bool = True


def _utc_timestamp(value: object, field: str) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} debe ser una fecha válida") from exc
    if timestamp.tzinfo is None:
        raise ValueError(f"{field} debe incluir zona horaria")
    return timestamp.tz_convert("UTC")


class ForecastEngine:
    """Validate and present calibrated provider outputs without training a model."""

    def forecast(self, request: ForecastRequest) -> ForecastResult:
        decision_date = self._validate_request(request)
        reference = self._view(
            request.reference_estimate,
            request=request,
            decision_date=decision_date,
            expected_kind="unconditional",
        )
        conditional = tuple(
            self._component_view(
                component,
                request=request,
                decision_date=decision_date,
            )
            for component in request.conditional_scenarios
        )

        if request.is_ood:
            return self._result(
                request,
                decision_date,
                status="abstain",
                reason="scenario_ood",
                reference=reference,
                conditional=conditional,
            )
        if request.orchestration_decision == "conflict":
            if request.aggregate_estimate is None:
                return self._result(
                    request,
                    decision_date,
                    status="abstain",
                    reason=request.orchestration_reason or "conflict_mixture_missing",
                    reference=reference,
                    conditional=conditional,
                )
            forecast = self._view(
                request.aggregate_estimate,
                request=request,
                decision_date=decision_date,
                expected_kind="mixture",
            )
            if (
                forecast is None
                or (
                    forecast.return_quantiles is None
                    and forecast.class_probabilities is None
                )
            ):
                return self._result(
                    request,
                    decision_date,
                    status="abstain",
                    reason="conflict_mixture_uncalibrated",
                    reference=reference,
                    conditional=conditional,
                )
            has_quantiles = forecast.return_quantiles is not None
            has_probabilities = forecast.class_probabilities is not None
            return self._result(
                request,
                decision_date,
                status="forecast" if has_quantiles and has_probabilities else "partial",
                reason="expert_conflict_mixture",
                forecast=forecast,
                reference=reference,
                conditional=conditional,
            )
        if request.orchestration_decision == "abstain":
            return self._result(
                request,
                decision_date,
                status="abstain",
                reason=request.orchestration_reason or "orchestrator_abstained",
                reference=reference,
                conditional=conditional,
            )

        expected_kind = (
            "mixture"
            if request.orchestration_decision == "consensus"
            else "conditional"
        )
        forecast = self._view(
            request.aggregate_estimate,
            request=request,
            decision_date=decision_date,
            expected_kind=expected_kind,
        )
        if forecast is None:
            return self._result(
                request,
                decision_date,
                status="abstain",
                reason="forecast_distribution_missing",
                reference=reference,
                conditional=conditional,
            )
        has_quantiles = forecast.return_quantiles is not None
        has_probabilities = forecast.class_probabilities is not None
        if not has_quantiles and not has_probabilities:
            return self._result(
                request,
                decision_date,
                status="abstain",
                reason="uncalibrated_or_insufficient_evidence",
                reference=reference,
                conditional=conditional,
            )
        status = "forecast" if has_quantiles and has_probabilities else "partial"
        reason = None if status == "forecast" else "partial_calibrated_outputs"
        return self._result(
            request,
            decision_date,
            status=status,
            reason=reason,
            forecast=forecast,
            reference=reference,
            conditional=conditional,
        )

    def _validate_request(self, request: ForecastRequest) -> pd.Timestamp:
        if not isinstance(request, ForecastRequest):
            raise TypeError("request debe ser ForecastRequest")
        if not isinstance(request.symbol, str) or not request.symbol.strip():
            raise ValueError("symbol es obligatorio")
        if request.horizon_days not in HORIZON_INPUT_WINDOWS:
            raise ValueError(
                f"horizon_days debe ser uno de {sorted(HORIZON_INPUT_WINDOWS)}"
            )
        if request.orchestration_decision not in {
            "single_expert",
            "consensus",
            "conflict",
            "abstain",
        }:
            raise ValueError("orchestration_decision no está soportada")
        if not isinstance(request.is_ood, (bool, np.bool_)):
            raise ValueError("is_ood debe ser booleano")
        try:
            spot_price = float(request.spot_price)
        except (TypeError, ValueError) as exc:
            raise ValueError("spot_price debe ser positivo y finito") from exc
        if not np.isfinite(spot_price) or spot_price <= 0:
            raise ValueError("spot_price debe ser positivo y finito")
        decision_date = _utc_timestamp(request.decision_date, "decision_date")
        if decision_date.year == FINAL_TEST_YEAR:
            raise ValueError("El test final 2025 está reservado y no puede consultarse")
        if not isinstance(request.source_partition, str):
            raise ValueError("source_partition debe ser texto")
        if request.source_partition.strip().lower() in {
            "test",
            "final_test",
            "test_final",
        }:
            raise ValueError("El Forecast Engine no admite la partición del test final")
        self._validate_components(request)
        if request.aggregate_estimate is not None:
            self._validate_estimate(
                request.aggregate_estimate,
                request=request,
                decision_date=decision_date,
            )
        if request.reference_estimate is not None:
            self._validate_estimate(
                request.reference_estimate,
                request=request,
                decision_date=decision_date,
                expected_kind="unconditional",
            )
        for component in request.conditional_scenarios:
            self._validate_estimate(
                component.estimate,
                request=request,
                decision_date=decision_date,
                expected_kind="conditional",
            )
        if request.orchestration_decision == "consensus":
            if len(request.conditional_scenarios) < 2:
                raise ValueError("consensus requiere al menos dos expertos")
            if (
                request.aggregate_estimate is not None
                and request.aggregate_estimate.distribution_kind != "mixture"
            ):
                raise ValueError("consensus requiere una distribución mixture")
        if request.orchestration_decision == "single_expert":
            if (
                request.aggregate_estimate is not None
                and request.aggregate_estimate.distribution_kind != "conditional"
            ):
                raise ValueError("single_expert requiere una distribución conditional")
        if request.orchestration_decision == "conflict" and len(
            request.conditional_scenarios
        ) < 2:
            raise ValueError("conflict requiere preservar al menos dos escenarios")
        if (
            request.orchestration_decision == "conflict"
            and request.aggregate_estimate is not None
            and request.aggregate_estimate.distribution_kind != "mixture"
        ):
            raise ValueError("conflict requiere una distribución mixture")
        return decision_date

    @staticmethod
    def _validate_components(request: ForecastRequest) -> None:
        if not request.conditional_scenarios:
            return
        if any(
            not isinstance(component, ForecastComponent)
            for component in request.conditional_scenarios
        ):
            raise TypeError("conditional_scenarios debe contener ForecastComponent")
        experts = [component.expert for component in request.conditional_scenarios]
        if any(not expert or not expert.strip() for expert in experts):
            raise ValueError("Cada escenario debe identificar un experto")
        if len(set(experts)) != len(experts):
            raise ValueError("Los expertos de escenarios condicionales deben ser únicos")
        weights = []
        for component in request.conditional_scenarios:
            if component.direction not in {"largo", "corto", "neutral"}:
                raise ValueError("direction debe ser largo, corto o neutral")
            weight = float(component.weight)
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("Los pesos de expertos deben ser positivos y finitos")
            weights.append(weight)
        if not np.isclose(sum(weights), 1.0, atol=1e-6):
            raise ValueError("Los pesos de expertos deben sumar 1")

    @staticmethod
    def _validate_estimate(
        estimate: ForecastEstimate,
        *,
        request: ForecastRequest,
        decision_date: pd.Timestamp,
        expected_kind: Optional[str] = None,
    ) -> None:
        if not isinstance(estimate, ForecastEstimate):
            raise TypeError("Cada estimación debe ser ForecastEstimate")
        if estimate.horizon_days != request.horizon_days:
            raise ValueError("La estimación y la solicitud deben compartir horizonte")
        if estimate.distribution_kind not in _DISTRIBUTION_KINDS:
            raise ValueError("distribution_kind no está soportado")
        if expected_kind and estimate.distribution_kind != expected_kind:
            raise ValueError(
                f"Se esperaba una distribución {expected_kind}, no "
                f"{estimate.distribution_kind}"
            )
        if not estimate.source or not estimate.source.strip():
            raise ValueError("source es obligatorio")
        if not isinstance(estimate.quantiles_calibrated, (bool, np.bool_)):
            raise ValueError("quantiles_calibrated debe ser booleano")
        if not isinstance(estimate.probabilities_calibrated, (bool, np.bool_)):
            raise ValueError("probabilities_calibrated debe ser booleano")
        if (
            isinstance(estimate.calibration_observations, bool)
            or not isinstance(estimate.calibration_observations, (int, np.integer))
            or estimate.calibration_observations < 0
        ):
            raise ValueError("calibration_observations debe ser entero no negativo")
        if (
            isinstance(estimate.calibration_date_blocks, bool)
            or not isinstance(estimate.calibration_date_blocks, (int, np.integer))
            or estimate.calibration_date_blocks < 0
        ):
            raise ValueError("calibration_date_blocks debe ser entero no negativo")
        training_end = _utc_timestamp(
            estimate.training_data_end,
            "training_data_end",
        )
        calibration_end = _utc_timestamp(
            estimate.calibration_data_end,
            "calibration_data_end",
        )
        if training_end >= decision_date or calibration_end >= decision_date:
            raise ValueError("Los datos de entrenamiento/calibración deben preceder al pronóstico")
        if training_end.year == FINAL_TEST_YEAR or calibration_end.year == FINAL_TEST_YEAR:
            raise ValueError("El test final 2025 no puede usarse para entrenamiento/calibración")

        if estimate.return_quantiles is not None:
            if set(estimate.return_quantiles) != set(QUANTILE_KEYS):
                raise ValueError(f"return_quantiles debe contener {QUANTILE_KEYS}")
            quantiles = [
                float(estimate.return_quantiles[key]) for key in QUANTILE_KEYS
            ]
            if not np.isfinite(quantiles).all() or any(value < -1.0 for value in quantiles):
                raise ValueError("Los cuantiles de retorno deben ser finitos y >= -100%")
            if any(left > right for left, right in zip(quantiles, quantiles[1:])):
                raise ValueError("Los cuantiles de retorno no pueden cruzarse")
        elif estimate.quantiles_calibrated:
            raise ValueError("No se puede marcar como calibrada una salida de cuantiles ausente")

        if estimate.class_probabilities is not None:
            if set(estimate.class_probabilities) != set(CLASS_KEYS):
                raise ValueError(f"class_probabilities debe contener {CLASS_KEYS}")
            probabilities = [
                float(estimate.class_probabilities[key]) for key in CLASS_KEYS
            ]
            if (
                not np.isfinite(probabilities).all()
                or any(value < 0.0 or value > 1.0 for value in probabilities)
                or not np.isclose(sum(probabilities), 1.0, atol=1e-6)
            ):
                raise ValueError("Las probabilidades deben estar en [0, 1] y sumar 1")
        elif estimate.probabilities_calibrated:
            raise ValueError(
                "No se puede marcar como calibrada una salida de probabilidades ausente"
            )

    @staticmethod
    def _view(
        estimate: Optional[ForecastEstimate],
        *,
        request: ForecastRequest,
        decision_date: pd.Timestamp,
        expected_kind: Optional[str] = None,
    ) -> Optional[ForecastView]:
        if estimate is None:
            return None
        ForecastEngine._validate_estimate(
            estimate,
            request=request,
            decision_date=decision_date,
            expected_kind=expected_kind,
        )
        enough_support = (
            estimate.calibration_observations >= MIN_CALIBRATION_OBSERVATIONS
            and estimate.calibration_date_blocks >= MIN_CALIBRATION_DATE_BLOCKS
        )
        quantiles_available = estimate.quantiles_calibrated and enough_support
        probabilities_available = estimate.probabilities_calibrated and enough_support
        return_quantiles = (
            {key: float(estimate.return_quantiles[key]) for key in QUANTILE_KEYS}
            if quantiles_available and estimate.return_quantiles is not None else None
        )
        price_quantiles = (
            {
                key: float(request.spot_price) * (1.0 + value)
                for key, value in return_quantiles.items()
            }
            if return_quantiles is not None else None
        )
        class_probabilities = (
            {
                key: float(estimate.class_probabilities[key])
                for key in CLASS_KEYS
            }
            if probabilities_available and estimate.class_probabilities is not None
            else None
        )
        return ForecastView(
            source=estimate.source,
            distribution_kind=estimate.distribution_kind,
            return_quantiles=return_quantiles,
            price_quantiles=price_quantiles,
            class_probabilities=class_probabilities,
            quantiles_status=ForecastEngine._calibration_status(
                estimate.quantiles_calibrated,
                enough_support,
            ),
            probabilities_status=ForecastEngine._calibration_status(
                estimate.probabilities_calibrated,
                enough_support,
            ),
            calibration_observations=estimate.calibration_observations,
            calibration_date_blocks=estimate.calibration_date_blocks,
            training_data_end=_utc_timestamp(
                estimate.training_data_end,
                "training_data_end",
            ),
            calibration_data_end=_utc_timestamp(
                estimate.calibration_data_end,
                "calibration_data_end",
            ),
        )

    @staticmethod
    def _calibration_status(calibrated: bool, enough_support: bool) -> str:
        if not calibrated:
            return "uncalibrated"
        if not enough_support:
            return "insufficient_sample"
        return "available"

    def _component_view(
        self,
        component: ForecastComponent,
        *,
        request: ForecastRequest,
        decision_date: pd.Timestamp,
    ) -> ForecastView:
        view = self._view(
            component.estimate,
            request=request,
            decision_date=decision_date,
            expected_kind="conditional",
        )
        if view is None:
            raise ValueError("El escenario condicional requiere una estimación")
        return ForecastView(
            source=f"{component.expert}:{component.direction}:w={component.weight:.6f}",
            distribution_kind=view.distribution_kind,
            return_quantiles=view.return_quantiles,
            price_quantiles=view.price_quantiles,
            class_probabilities=view.class_probabilities,
            quantiles_status=view.quantiles_status,
            probabilities_status=view.probabilities_status,
            calibration_observations=view.calibration_observations,
            calibration_date_blocks=view.calibration_date_blocks,
            training_data_end=view.training_data_end,
            calibration_data_end=view.calibration_data_end,
        )

    @staticmethod
    def _result(
        request: ForecastRequest,
        decision_date: pd.Timestamp,
        *,
        status: str,
        reason: Optional[str],
        forecast: Optional[ForecastView] = None,
        reference: Optional[ForecastView] = None,
        conditional: Tuple[ForecastView, ...] = (),
    ) -> ForecastResult:
        return ForecastResult(
            symbol=request.symbol.strip().upper(),
            decision_date=decision_date,
            horizon_days=request.horizon_days,
            input_window=HORIZON_INPUT_WINDOWS[request.horizon_days],
            status=status,
            reason=reason,
            scenario_id=request.scenario_id,
            is_ood=bool(request.is_ood),
            forecast=forecast,
            reference=reference,
            conditional_scenarios=conditional,
        )
