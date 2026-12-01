"""Conservative rule-based arbitration for the first V2 orchestrator increment."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


_CANDIDATE_FIELDS = {
    "expert",
    "horizon_days",
    "state",
    "direction",
    "applicability",
    "p_exito",
    "p_equilibrio",
    "p_exito_calibrado",
    "plan",
}


def arbitrate_candidates(
    competence_matrix: pd.DataFrame,
    *,
    fold_id: str,
    scenario_id: Optional[int],
    horizon_days: int,
    is_ood: bool,
    candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Select only calibrated, triggered experts with train-only feasible cells."""
    if not fold_id:
        raise ValueError("fold_id es obligatorio para la matriz de competencia")
    if horizon_days <= 0:
        raise ValueError("horizon_days debe ser positivo")
    if scenario_id is None:
        return {
            "decision": "abstain",
            "reason": "scenario_missing",
            "experts": [],
            "conditional_scenarios": [],
        }
    if is_ood or scenario_id < 0:
        return {
            "decision": "abstain",
            "reason": "scenario_ood",
            "experts": [],
            "conditional_scenarios": [],
        }
    required_matrix = {"target_fold_id", "expert", "horizon_days", "scenario_id", "status"}
    missing_matrix = required_matrix.difference(competence_matrix.columns)
    if missing_matrix:
        raise ValueError(f"Faltan columnas en la matriz: {sorted(missing_matrix)}")
    matching = competence_matrix.loc[
        competence_matrix["target_fold_id"].astype(str).eq(fold_id)
        & pd.to_numeric(competence_matrix["horizon_days"], errors="coerce").eq(horizon_days)
        & pd.to_numeric(competence_matrix["scenario_id"], errors="coerce").eq(scenario_id)
    ]
    statuses = {
        str(row["expert"]): str(row["status"])
        for _, row in matching.iterrows()
    }

    selected: List[Dict[str, Any]] = []
    rejected_reasons = []
    seen_experts = set()
    for candidate in candidates:
        missing = _CANDIDATE_FIELDS.difference(candidate)
        if missing:
            raise ValueError(f"Faltan campos de experto para arbitraje: {sorted(missing)}")
        expert = str(candidate["expert"])
        if expert in seen_experts:
            raise ValueError(f"El experto {expert} aparece más de una vez")
        seen_experts.add(expert)
        if int(candidate["horizon_days"]) != horizon_days:
            raise ValueError("Todos los expertos deben corresponder al horizonte solicitado")
        if statuses.get(expert) != "factible":
            rejected_reasons.append(f"{expert}:celda_no_factible")
            continue
        if candidate["state"] != "disparado":
            rejected_reasons.append(f"{expert}:sin_disparador")
            continue
        calibrated = candidate["p_exito_calibrado"]
        if not isinstance(calibrated, (bool, np.bool_)):
            raise ValueError(f"{expert}: p_exito_calibrado debe ser booleano")
        if not calibrated:
            rejected_reasons.append(f"{expert}:sin_calibracion")
            continue
        applicability = float(candidate["applicability"])
        probability = float(candidate["p_exito"])
        break_even = candidate["p_equilibrio"]
        if (
            not np.isfinite(applicability)
            or applicability <= 0
            or not np.isfinite(probability)
            or not 0 <= probability <= 1
            or break_even is None
            or not np.isfinite(float(break_even))
            or not 0 <= float(break_even) <= 1
        ):
            rejected_reasons.append(f"{expert}:salida_no_ejecutable")
            continue
        if probability <= float(break_even):
            rejected_reasons.append(f"{expert}:sin_ventaja_sobre_equilibrio")
            continue
        direction = str(candidate["direction"])
        if direction not in {"largo", "corto"}:
            rejected_reasons.append(f"{expert}:direccion_no_operable")
            continue
        if not isinstance(candidate["plan"], Mapping):
            rejected_reasons.append(f"{expert}:plan_no_ejecutable")
            continue
        selected.append({
            "expert": expert,
            "direction": direction,
            "applicability": applicability,
            "p_exito": probability,
            "p_equilibrio": float(break_even),
            "plan": candidate["plan"],
        })

    if not selected:
        return {
            "decision": "abstain",
            "reason": "sin_experto_factible",
            "experts": [],
            "rejected": rejected_reasons,
            "conditional_scenarios": [],
        }

    directions = {candidate["direction"] for candidate in selected}
    if len(directions) > 1:
        return {
            "decision": "abstain",
            "reason": "conflicto_de_direccion",
            "experts": [candidate["expert"] for candidate in selected],
            "rejected": rejected_reasons,
            "conditional_scenarios": selected,
        }

    weight = 1.0 / len(selected)
    experts = [
        {**candidate, "weight": weight}
        for candidate in selected
    ]
    return {
        "decision": "consensus" if len(selected) > 1 else "single_expert",
        "reason": None,
        "direction": next(iter(directions)),
        "experts": experts,
        "rejected": rejected_reasons,
        "conditional_scenarios": [],
    }
