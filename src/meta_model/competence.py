"""Train-only, interpretable expert competence matrices for the V2 orchestrator."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.data_engine.reserved_assets import load_reserved_assets
from src.scenario_engine.scenario_analysis import benjamini_hochberg
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS


_REQUIRED_COLUMNS = {
    "fold_id",
    "partition",
    "scenario_fold_id",
    "scenario_partition",
    "scenario_id",
    "is_ood",
    "symbol",
    "expert",
    "horizon_days",
    "decision_date",
    "episode_end_date",
    "outcome_status",
    "playbook_state",
    "operated",
    "episode_return_R",
}


def _boolean_series(values: pd.Series, column: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False)
    normalized = values.astype("string").str.strip().str.lower()
    parsed = normalized.map({"true": True, "false": False, "1": True, "0": False})
    invalid = values.notna() & parsed.isna()
    if invalid.any():
        raise ValueError(f"{column} debe contener valores booleanos")
    return parsed.fillna(False).astype(bool)


def select_non_overlapping_outcomes(data: pd.DataFrame) -> pd.DataFrame:
    ordered = data.sort_values(
        ["symbol", "expert", "horizon_days", "decision_date", "episode_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    kept: List[int] = []
    for _, group in ordered.groupby(
        ["symbol", "expert", "horizon_days"], sort=False, dropna=False
    ):
        active_until: Optional[pd.Timestamp] = None
        for index, row in group.iterrows():
            if active_until is None or row["decision_date"] > active_until:
                kept.append(index)
                active_until = row["episode_end_date"]
    return ordered.iloc[kept].copy().reset_index(drop=True)


def _date_blocks(
    data: pd.DataFrame,
    origin: pd.Timestamp,
    block_days: int,
) -> pd.Series:
    return ((data["decision_date"] - origin).dt.days // block_days).astype(int)


def _block_mean_interval(
    data: pd.DataFrame,
    origin: pd.Timestamp,
    block_days: int,
    n_bootstrap: int,
    confidence: float,
    random_state: int,
) -> Tuple[Optional[float], Optional[float], int]:
    block_data = data.assign(_block=_date_blocks(data, origin, block_days))
    grouped = block_data.groupby("_block")["episode_return_R"].agg(["sum", "count"])
    if len(grouped) < 2:
        return None, None, int(len(grouped))
    sums = grouped["sum"].to_numpy(dtype=float)
    counts = grouped["count"].to_numpy(dtype=float)
    rng = np.random.default_rng(random_state)
    selections = rng.integers(0, len(grouped), size=(n_bootstrap, len(grouped)))
    sampled_sums = sums[selections].sum(axis=1)
    sampled_counts = counts[selections].sum(axis=1)
    means = sampled_sums / sampled_counts
    tail = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(means, tail)),
        float(np.quantile(means, 1.0 - tail)),
        int(len(grouped)),
    )


def _paired_block_p_value(
    cell: pd.DataFrame,
    baseline: pd.DataFrame,
    origin: pd.Timestamp,
    block_days: int,
    minimum_blocks: int,
) -> Tuple[Optional[float], int]:
    cell_blocks = cell.assign(_block=_date_blocks(cell, origin, block_days))
    baseline_blocks = baseline.assign(_block=_date_blocks(baseline, origin, block_days))
    cell_means = cell_blocks.groupby("_block")["episode_return_R"].mean()
    baseline_means = baseline_blocks.groupby("_block")["episode_return_R"].mean()
    paired = pd.concat(
        [cell_means.rename("cell"), baseline_means.rename("baseline")],
        axis=1,
        join="inner",
    ).dropna()
    if len(paired) < minimum_blocks:
        return None, int(len(paired))
    differences = (paired["cell"] - paired["baseline"]).to_numpy(dtype=float)
    mean_difference = float(differences.mean())
    if np.allclose(differences, differences[0]):
        return (0.0 if mean_difference > 0 else 1.0), int(len(paired))
    result = stats.ttest_1samp(differences, popmean=0.0, alternative="greater")
    p_value = float(result.pvalue)
    return (p_value if np.isfinite(p_value) else 1.0), int(len(paired))


def build_competence_matrix(
    training_data: pd.DataFrame,
    *,
    target_fold_id: str,
    training_folds: Sequence[str],
    reserved_assets: Iterable[str] = (),
    min_independent_episodes: int = 30,
    fdr_alpha: float = 0.05,
    shrinkage_strength: float = 30.0,
    block_days: int = 30,
    min_comparison_blocks: int = 6,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> pd.DataFrame:
    """Estimate scenario/expert/horizon competence from prior OOF outcomes only."""
    missing = _REQUIRED_COLUMNS.difference(training_data.columns)
    if missing:
        raise ValueError(f"Faltan columnas para la matriz de competencia: {sorted(missing)}")
    if not target_fold_id or not training_folds:
        raise ValueError("Se requieren target_fold_id y training_folds")
    if min_independent_episodes <= 0 or min_comparison_blocks < 2 or block_days <= 0:
        raise ValueError("Los mínimos de episodios y bloques deben ser positivos")
    if shrinkage_strength < 0 or not 0 < fdr_alpha < 1:
        raise ValueError("Los parámetros de shrinkage/FDR no son válidos")
    if n_bootstrap <= 0 or not 0 < confidence < 1:
        raise ValueError("Los parámetros de bootstrap no son válidos")

    source_folds = set(training_data["fold_id"].dropna().astype(str))
    allowed_folds = set(training_folds)
    if not source_folds or not source_folds.issubset(allowed_folds):
        raise ValueError("La matriz solo puede usar los folds OOF declarados como entrenamiento")
    fold_order = {
        fold.fold_id: index for index, fold in enumerate(DEFAULT_WALK_FORWARD_FOLDS)
    }
    if target_fold_id not in fold_order or any(
        fold_id not in fold_order or fold_order[fold_id] >= fold_order[target_fold_id]
        for fold_id in allowed_folds
    ):
        raise ValueError("Los folds de entrenamiento deben preceder al fold objetivo")
    if target_fold_id in source_folds:
        raise ValueError("El fold objetivo no puede participar en su propia matriz")
    if not training_data["partition"].eq("validation").all():
        raise ValueError("La matriz solo puede entrenarse con particiones OOF validation")
    if not training_data["scenario_fold_id"].astype(str).eq(target_fold_id).all():
        raise ValueError("Los escenarios deben pertenecer al fold objetivo de la matriz")
    scenario_partitions = set(training_data["scenario_partition"].dropna().astype(str))
    if not scenario_partitions.issubset({"train"}):
        raise ValueError("Los escenarios de entrenamiento solo pueden provenir de train")
    reserved = set(load_reserved_assets()) | set(reserved_assets)
    if reserved.intersection(training_data["symbol"].astype(str)):
        raise ValueError("Los activos reservados no pueden entrenar la matriz de competencia")

    data = training_data.copy().reset_index(drop=True)
    data["decision_date"] = pd.to_datetime(data["decision_date"], utc=True, errors="raise")
    data["episode_end_date"] = pd.to_datetime(
        data["episode_end_date"], utc=True, errors="raise"
    )
    if (data["episode_end_date"] < data["decision_date"]).any():
        raise ValueError("Un episodio no puede terminar antes de su decisión")
    data["operated"] = _boolean_series(data["operated"], "operated")
    data["is_ood"] = _boolean_series(data["is_ood"], "is_ood")
    data["scenario_id"] = pd.to_numeric(data["scenario_id"], errors="coerce")
    data["episode_return_R"] = pd.to_numeric(data["episode_return_R"], errors="coerce")
    data["horizon_days"] = pd.to_numeric(data["horizon_days"], errors="raise").astype(int)
    data = data.loc[
        data["operated"]
        & data["outcome_status"].eq("resolved")
        & data["playbook_state"].eq("disparado")
        & data["episode_return_R"].notna()
    ].copy()
    if data.empty:
        raise ValueError("No hay episodios OOF operados y resueltos para entrenar la matriz")

    if "episode_id" not in data:
        data["episode_id"] = data.index.astype(str)
    data = select_non_overlapping_outcomes(data)
    if data.empty:
        raise ValueError("No quedan resultados independientes después de purgar solapamientos")

    if "scenario_name" not in data:
        data["scenario_name"] = ""
    data["scenario_name"] = data["scenario_name"].fillna("").astype(str)
    known_scenario = (
        data["scenario_id"].notna()
        & data["scenario_id"].ge(0)
        & ~data["is_ood"]
    )
    data["_known_scenario"] = known_scenario
    origin = data["decision_date"].min().normalize()

    scenario_means = (
        data.loc[known_scenario]
        .groupby(["horizon_days", "scenario_id"])["episode_return_R"]
        .mean()
        .to_dict()
    )
    records: List[Dict[str, object]] = []
    p_value_locations: List[Tuple[int, str]] = []

    grouped = data.loc[known_scenario].groupby(
        ["expert", "horizon_days", "scenario_id"], sort=True
    )
    for cell_index, ((expert, horizon, scenario_id), cell) in enumerate(grouped):
        expert_data = data.loc[
            data["expert"].eq(expert) & data["horizon_days"].eq(horizon)
        ]
        outside = expert_data.loc[
            ~(
                expert_data["_known_scenario"]
                & expert_data["scenario_id"].eq(scenario_id)
            )
        ]
        n_cell = len(cell)
        n_outside = len(outside)
        n_unconditional = len(expert_data)
        cell_mean = float(cell["episode_return_R"].mean())
        outside_mean = float(outside["episode_return_R"].mean()) if n_outside else None
        unconditional_mean = float(expert_data["episode_return_R"].mean())
        expert_mean = unconditional_mean
        scenario_mean = float(scenario_means[(horizon, scenario_id)])
        prior_mean = (expert_mean + scenario_mean) / 2.0
        shrunk_mean = (
            (n_cell * cell_mean + shrinkage_strength * prior_mean)
            / (n_cell + shrinkage_strength)
            if n_cell + shrinkage_strength > 0
            else cell_mean
        )
        ci_lower, ci_upper, n_cell_blocks = _block_mean_interval(
            cell,
            origin,
            block_days,
            n_bootstrap,
            confidence,
            random_state + cell_index,
        )
        p_outside, n_outside_blocks = _paired_block_p_value(
            cell, outside, origin, block_days, min_comparison_blocks
        ) if n_outside else (None, 0)
        p_unconditional, n_unconditional_blocks = _paired_block_p_value(
            cell, expert_data, origin, block_days, min_comparison_blocks
        )
        scenario_names = cell["scenario_name"].loc[
            cell["scenario_name"].ne("")
        ]
        record: Dict[str, object] = {
            "target_fold_id": target_fold_id,
            "training_folds": ",".join(sorted(allowed_folds)),
            "expert": str(expert),
            "horizon_days": int(horizon),
            "scenario_id": int(scenario_id),
            "scenario_name": (
                str(scenario_names.mode().iloc[0]) if not scenario_names.empty else ""
            ),
            "n_independent": int(n_cell),
            "n_outside": int(n_outside),
            "n_unconditional": int(n_unconditional),
            "cell_mean_R": cell_mean,
            "outside_mean_R": outside_mean,
            "unconditional_mean_R": unconditional_mean,
            "scenario_mean_R": scenario_mean,
            "shrunk_mean_R": float(shrunk_mean),
            "cell_ci_lower": ci_lower,
            "cell_ci_upper": ci_upper,
            "cell_n_blocks": n_cell_blocks,
            "outside_comparison_blocks": n_outside_blocks,
            "unconditional_comparison_blocks": n_unconditional_blocks,
            "p_vs_outside": p_outside,
            "p_vs_unconditional": p_unconditional,
            "q_vs_outside": None,
            "q_vs_unconditional": None,
            "status": "desconocido",
        }
        record_index = len(records)
        if p_outside is not None:
            p_value_locations.append((record_index, "q_vs_outside"))
        if p_unconditional is not None:
            p_value_locations.append((record_index, "q_vs_unconditional"))
        records.append(record)

    if not records:
        raise ValueError("No hay escenarios conocidos para estimar la matriz")
    p_values = [
        float(records[index][column.replace("q_", "p_")])
        for index, column in p_value_locations
    ]
    if p_values:
        adjusted = benjamini_hochberg(p_values)
        for (index, column), q_value in zip(p_value_locations, adjusted):
            records[index][column] = float(q_value)

    for record in records:
        enough_samples = (
            int(record["n_independent"]) >= min_independent_episodes
            and int(record["n_outside"]) >= min_independent_episodes
            and int(record["n_unconditional"]) >= min_independent_episodes
        )
        enough_blocks = (
            int(record["cell_n_blocks"]) >= min_comparison_blocks
            and int(record["outside_comparison_blocks"]) >= min_comparison_blocks
            and int(record["unconditional_comparison_blocks"]) >= min_comparison_blocks
        )
        reasons = []
        if not enough_samples:
            reasons.append("episodios_insuficientes")
        if not enough_blocks:
            reasons.append("bloques_insuficientes")
        if reasons:
            record["blocking_reasons"] = "|".join(reasons)
            continue
        q_outside = record["q_vs_outside"]
        q_unconditional = record["q_vs_unconditional"]
        positive_edges = (
            float(record["cell_mean_R"]) > float(record["outside_mean_R"])
            and float(record["cell_mean_R"]) > float(record["unconditional_mean_R"])
            and float(record["shrunk_mean_R"]) > float(record["outside_mean_R"])
            and float(record["shrunk_mean_R"]) > float(record["unconditional_mean_R"])
        )
        if record["cell_ci_lower"] is None or float(record["cell_ci_lower"]) <= 0:
            reasons.append("intervalo_no_positivo")
        if not positive_edges:
            reasons.append("sin_ventaja_frente_a_referencias")
        if any(q is None or float(q) > fdr_alpha for q in (q_outside, q_unconditional)):
            reasons.append("sin_significancia_ajustada")
        record["status"] = "no_factible" if reasons else "factible"
        record["blocking_reasons"] = "|".join(reasons)

    return pd.DataFrame.from_records(records)
