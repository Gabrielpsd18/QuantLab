"""Capa C: Arbitraje de conflictos, concordancia y reglas de abstención (V3).

Implementa (Módulo 06 §3 & §6):
1. Detección de abstención activa ante escenarios OOD o incertidumbre epistémica alta.
2. Concordancia: Refuerzo direccional cuando múltiples expertos factibles coinciden.
3. Arbitraje de conflicto: Generación de escenarios condicionales independientes
   en vez de promedios ciegos que cancelen la señal.
4. Trazabilidad completa de la decisión para explicabilidad operativa.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np


@dataclass
class ArbitrationV3Decision:
    """Decisión final consolidada y explicable del Orquestador V3."""

    symbol: str
    decision: str                  # "concordancia", "conflicto", "abstencion", "neutral"
    chosen_direction: Optional[str] # "largo", "corto", o None
    confidence_score: float        # Puntuación de confianza en [0, 1]
    is_abstention: bool
    abstention_reason: Optional[str]
    dominant_expert: Optional[str]
    expert_weights_used: Dict[str, float]
    conditional_scenarios: List[Dict[str, Any]] = field(default_factory=list)
    consolidated_plan: Optional[Dict[str, Any]] = None
    explanation: str = ""


class ArbitrationV3Engine:
    """Motor de arbitraje y resolución de conflictos entre especialistas para QuantLab ML V3."""

    def __init__(
        self,
        min_applicability_threshold: float = 0.25,
        max_uncertainty_threshold: float = 0.85,
    ):
        self.min_applicability = min_applicability_threshold
        self.max_uncertainty = max_uncertainty_threshold

    def arbitrate(
        self,
        symbol: str,
        expert_outputs: Sequence[Dict[str, Any]],
        weights_by_expert: Dict[str, float],
        is_ood: bool = False,
        regime_label: str = "neutral",
    ) -> ArbitrationV3Decision:
        """Arbitra entre los contratos de salida emitidos por los expertos activos."""
        # 1. Regla de oro: Abstención inmediata ante escenario fuera de distribución (OOD)
        if is_ood:
            return ArbitrationV3Decision(
                symbol=symbol,
                decision="abstencion",
                chosen_direction=None,
                confidence_score=0.0,
                is_abstention=True,
                abstention_reason="escenario_fuera_de_distribucion_ood",
                dominant_expert=None,
                expert_weights_used=weights_by_expert,
                explanation="El mercado presenta una estructura matemática no vista en entrenamiento. El sistema se abstiene por preservación de capital.",
            )

        # 2. Filtrar expertos con estado válido (setup o disparado)
        active_outputs = [
            out for out in expert_outputs
            if out.get("estado") in ("setup", "disparado") and out.get("direccion") in ("largo", "corto")
        ]

        if not active_outputs:
            return ArbitrationV3Decision(
                symbol=symbol,
                decision="abstencion",
                chosen_direction=None,
                confidence_score=0.0,
                is_abstention=True,
                abstention_reason="sin_expertos_activos",
                dominant_expert=None,
                expert_weights_used=weights_by_expert,
                explanation="Ningún especialista identifica condiciones de aplicabilidad suficientes en este momento.",
            )

        # 3. Comprobar aplicabilidad mínima agregada
        max_app = max(float(out.get("aplicabilidad", out.get("score_aplicabilidad", 0.0))) for out in active_outputs)
        if max_app < self.min_applicability:
            return ArbitrationV3Decision(
                symbol=symbol,
                decision="abstencion",
                chosen_direction=None,
                confidence_score=0.0,
                is_abstention=True,
                abstention_reason="aplicabilidad_insuficiente",
                dominant_expert=None,
                expert_weights_used=weights_by_expert,
                explanation=f"La aplicabilidad máxima ({max_app:.2f}) está por debajo del umbral mínimo de seguridad ({self.min_applicability}).",
            )

        # 4. Agrupar peso por dirección
        weights_long = 0.0
        weights_short = 0.0
        long_experts = []
        short_experts = []

        for out in active_outputs:
            exp_name = out.get("experto") or out.get("expert_name", "Unknown")
            w = weights_by_expert.get(exp_name, 1.0 / len(active_outputs))
            d = out.get("direccion")
            if d == "largo":
                weights_long += w
                long_experts.append((exp_name, out, w))
            elif d == "corto":
                weights_short += w
                short_experts.append((exp_name, out, w))

        total_weight = weights_long + weights_short
        if total_weight > 0:
            p_long = weights_long / total_weight
            p_short = weights_short / total_weight
        else:
            p_long, p_short = 0.5, 0.5

        # 5. Detección de CONCORDANCIA vs CONFLICTO
        # Si un lado domina por mayoría ponderada (> 60% del peso) -> Concordancia
        if p_long >= 0.60:
            dominant_exp, best_out, _ = max(long_experts, key=lambda x: x[2])
            return ArbitrationV3Decision(
                symbol=symbol,
                decision="concordancia",
                chosen_direction="largo",
                confidence_score=round(p_long, 4),
                is_abstention=False,
                abstention_reason=None,
                dominant_expert=dominant_exp,
                expert_weights_used=weights_by_expert,
                consolidated_plan=best_out.get("plan"),
                explanation=f"Concordancia alcista respaldada por {len(long_experts)} especialista(s) en régimen {regime_label}.",
            )

        elif p_short >= 0.60:
            dominant_exp, best_out, _ = max(short_experts, key=lambda x: x[2])
            return ArbitrationV3Decision(
                symbol=symbol,
                decision="concordancia",
                chosen_direction="corto",
                confidence_score=round(p_short, 4),
                is_abstention=False,
                abstention_reason=None,
                dominant_expert=dominant_exp,
                expert_weights_used=weights_by_expert,
                consolidated_plan=best_out.get("plan"),
                explanation=f"Concordancia bajista respaldada por {len(short_experts)} especialista(s) en régimen {regime_label}.",
            )

        else:
            # CONFLICTO: Discrepancia real entre especialistas factibles
            # Generar escenarios condicionales independientes (no promediar a ciegas)
            scenarios = []
            if long_experts:
                best_long_name, best_long_out, _ = max(long_experts, key=lambda x: x[2])
                scenarios.append({
                    "direccion": "largo",
                    "experto": best_long_name,
                    "condicion": "Activación solo si rompe resistencia o nivel superior del plan",
                    "plan": best_long_out.get("plan"),
                    "peso_relativo": round(p_long, 3),
                })
            if short_experts:
                best_short_name, best_short_out, _ = max(short_experts, key=lambda x: x[2])
                scenarios.append({
                    "direccion": "corto",
                    "experto": best_short_name,
                    "condicion": "Activación solo si pierde soporte o nivel inferior del plan",
                    "plan": best_short_out.get("plan"),
                    "peso_relativo": round(p_short, 3),
                })

            return ArbitrationV3Decision(
                symbol=symbol,
                decision="conflicto",
                chosen_direction=None,
                confidence_score=round(max(p_long, p_short), 4),
                is_abstention=False,
                abstention_reason=None,
                dominant_expert=None,
                expert_weights_used=weights_by_expert,
                conditional_scenarios=scenarios,
                explanation="Discrepancia entre especialistas. Se emiten escenarios condicionales independientes en lugar de forzar una señal direccional única.",
            )
