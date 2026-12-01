"""Fold-safe V2 policy comparison using specialist OOF and replay artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.feature_engine.labels import HORIZON_WINDOWS
from src.simulator.returns import gross_return as trade_return
from src.validation.splits import (
    DEFAULT_WALK_FORWARD_FOLDS,
)


EVALUATION_FOLDS = ("F3", "F4")
EVALUATION_HORIZONS = (7, 14)
POSITION_FRACTION = 0.10
MAX_GROSS_EXPOSURE = 1.0
BLOCK_DAYS = 30
_POLICIES = (
    "abstain",
    "ac_matrix",
    "ml_equal_weight",
    "best_prior_expert",
    "playbook_rules",
    "random_playbook_expert",
    "buy_and_hold",
    "sma20_above_sma50",
)
_REQUIRED_OOF_COLUMNS = {
    "episode_id",
    "fold_id",
    "partition",
    "symbol",
    "expert",
    "horizon_days",
    "decision_date",
    "episode_end_date",
    "outcome_status",
    "playbook_state",
    "direction",
    "applicability",
    "plan",
    "p_exito",
    "p_exito_calibrado",
    "p_equilibrio",
    "episode_return_R",
    "gross_return",
    "cost_fraction",
    "MAE_R",
}


def _utc_dates(values: pd.Series, column: str) -> pd.Series:
    try:
        return pd.to_datetime(values, utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} debe contener fechas válidas") from exc


def _boolean_series(values: pd.Series, column: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False)
    parsed = values.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if (values.notna() & parsed.isna()).any():
        raise ValueError(f"{column} debe contener valores booleanos")
    return parsed.fillna(False).astype(bool)


def _read_oof(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo OOF: {path}")
    header = pd.read_csv(path, nrows=0).columns
    missing = _REQUIRED_OOF_COLUMNS.difference(header)
    if missing:
        raise ValueError(f"El archivo OOF no contiene las columnas requeridas: {sorted(missing)}")
    data = pd.read_csv(path, usecols=sorted(_REQUIRED_OOF_COLUMNS), low_memory=False)
    data["fold_id"] = data["fold_id"].astype(str)
    data["partition"] = data["partition"].astype(str)
    data["decision_date"] = _utc_dates(data["decision_date"], "decision_date")
    data["episode_end_date"] = _utc_dates(data["episode_end_date"], "episode_end_date")
    data["horizon_days"] = pd.to_numeric(data["horizon_days"], errors="raise").astype(int)
    for column in (
        "p_exito",
        "p_equilibrio",
        "episode_return_R",
        "gross_return",
        "cost_fraction",
        "MAE_R",
    ):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["p_exito_calibrado"] = _boolean_series(
        data["p_exito_calibrado"], "p_exito_calibrado"
    )

    if data["decision_date"].dt.year.max() >= 2025:
        raise ValueError("La evaluación OOF excluye el test final 2025")
    if set(data["partition"].dropna()) - {"validation", "reserved_validation"}:
        raise ValueError("Solo se admiten particiones validation y reserved_validation")
    unknown_folds = set(data["fold_id"]) - {
        fold.fold_id for fold in DEFAULT_WALK_FORWARD_FOLDS
    }
    if unknown_folds:
        raise ValueError(f"Folds OOF no registrados: {sorted(unknown_folds)}")
    duplicate_keys = [
        "fold_id",
        "partition",
        "expert",
        "horizon_days",
        "symbol",
        "decision_date",
    ]
    if data.duplicated(duplicate_keys).any():
        raise ValueError("El OOF contiene más de una predicción por activo/fecha/experto")
    if (data["episode_end_date"] < data["decision_date"]).any():
        raise ValueError("Un episodio no puede terminar antes de su decisión")
    return data


def _parse_plan(value: object) -> Optional[Mapping[str, object]]:
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, Mapping):
        raise ValueError("Cada plan debe ser un objeto JSON")
    return parsed


def _actionable_rows(data: pd.DataFrame) -> pd.Series:
    mask = data["playbook_state"].eq("disparado") & data["direction"].isin(
        ("largo", "corto")
    )
    actionable = pd.Series(False, index=data.index)
    for index, value in data.loc[mask, "plan"].items():
        plan = _parse_plan(value)
        if plan is None:
            continue
        try:
            risk = abs(float(plan["invalidation"]))
            reward = abs(float(plan["target"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Un plan disparado debe incluir invalidation y target numéricos") from exc
        if np.isfinite(risk) and np.isfinite(reward) and risk > 0 and reward > 0:
            actionable.loc[index] = True
    return actionable


def _prediction_signals(
    data: pd.DataFrame,
    actionable: Optional[pd.Series] = None,
) -> pd.Series:
    probability = data["p_exito"]
    threshold = data["p_equilibrio"]
    actionable_rows = actionable if actionable is not None else _actionable_rows(data)
    return (
        actionable_rows
        & data["p_exito_calibrado"]
        & probability.notna()
        & threshold.notna()
        & probability.between(0.0, 1.0)
        & threshold.between(0.0, 1.0)
        & probability.gt(threshold)
    )


def _valid_outcomes(data: pd.DataFrame) -> pd.Series:
    return (
        data["outcome_status"].eq("resolved")
        & data["episode_return_R"].notna()
        & data["gross_return"].notna()
        & data["cost_fraction"].notna()
        & np.isfinite(data["episode_return_R"])
        & np.isfinite(data["gross_return"])
        & np.isfinite(data["cost_fraction"])
    )


def _arbitrated_signals(evaluation: pd.DataFrame, predicted_signals: pd.Series) -> pd.DataFrame:
    from src.meta_model.arbitration import arbitrate_candidates

    eligible = evaluation.loc[predicted_signals & evaluation["competence_status"].eq("factible")]
    selected_indices = []
    for _, group in eligible.groupby(["symbol", "decision_date"], sort=False):
        row = group.iloc[0]
        matrix = group[["fold_id", "expert", "horizon_days", "scenario_id", "competence_status"]].rename(
            columns={"fold_id": "target_fold_id", "competence_status": "status"}
        )
        candidates = group.rename(columns={"playbook_state": "state"}).to_dict("records")
        for candidate in candidates:
            candidate["plan"] = _parse_plan(candidate["plan"])
        decision = arbitrate_candidates(
            matrix,
            fold_id=str(row["fold_id"]),
            scenario_id=int(row["scenario_id"]),
            horizon_days=int(row["horizon_days"]),
            is_ood=bool(row["is_ood"]),
            candidates=candidates,
        )
        if decision["decision"] != "abstain":
            experts = {expert["expert"] for expert in decision["experts"]}
            selected_indices.extend(group.index[group["expert"].isin(experts)])
    return eligible.loc[selected_indices].copy()


def _attach_competence(
    evaluation: pd.DataFrame,
    target_fold_id: str,
    horizon_days: int,
    scenario_root: Path,
    competence_root: Path,
) -> pd.DataFrame:
    window = HORIZON_WINDOWS[horizon_days]
    scenario_path = (
        scenario_root
        / f"fold_{target_fold_id}"
        / f"window_{window}"
        / "market_scenarios_clustered.csv"
    )
    matrix_path = competence_root / f"competence_{target_fold_id}.csv"
    if not scenario_path.is_file():
        raise FileNotFoundError(f"No se encontró el catálogo de escenarios: {scenario_path}")
    if not matrix_path.is_file():
        raise FileNotFoundError(f"No se encontró la matriz de competencia: {matrix_path}")

    scenario_columns = ["date", "symbol", "partition", "primary_scenario", "is_ood"]
    scenario_header = pd.read_csv(scenario_path, nrows=0).columns
    missing = set(scenario_columns).difference(scenario_header)
    if missing:
        raise ValueError(f"El catálogo de escenarios no contiene: {sorted(missing)}")
    scenarios = pd.read_csv(scenario_path, usecols=scenario_columns)
    scenarios["_date_key"] = _utc_dates(scenarios["date"], "scenario date").dt.strftime(
        "%Y-%m-%d"
    )
    if scenarios.duplicated(["symbol", "_date_key"]).any():
        raise ValueError(f"El catálogo tiene claves activo/fecha duplicadas: {scenario_path}")
    scenarios = scenarios.rename(columns={
        "partition": "scenario_partition",
        "primary_scenario": "scenario_id",
    })

    data = evaluation.copy()
    data["_date_key"] = data["decision_date"].dt.strftime("%Y-%m-%d")
    data = data.merge(
        scenarios[
            ["symbol", "_date_key", "scenario_partition", "scenario_id", "is_ood"]
        ],
        on=["symbol", "_date_key"],
        how="left",
        validate="many_to_one",
    )
    expected_partitions = data["partition"].map({
        "validation": "val",
        "reserved_validation": "holdout",
    })
    mismatched = (
        data["scenario_partition"].notna()
        & data["scenario_partition"].ne(expected_partitions)
    )
    if mismatched.any():
        raise ValueError("Las particiones de escenarios no coinciden con las del OOF")

    matrix = pd.read_csv(matrix_path)
    required_matrix = {
        "target_fold_id",
        "expert",
        "horizon_days",
        "scenario_id",
        "status",
    }
    missing_matrix = required_matrix.difference(matrix.columns)
    if missing_matrix:
        raise ValueError(f"La matriz no contiene: {sorted(missing_matrix)}")
    matrix = matrix.loc[
        matrix["target_fold_id"].astype(str).eq(target_fold_id)
        & pd.to_numeric(matrix["horizon_days"], errors="coerce").eq(horizon_days)
    ][["expert", "horizon_days", "scenario_id", "status"]].copy()
    matrix["horizon_days"] = pd.to_numeric(matrix["horizon_days"], errors="raise").astype(int)
    matrix["scenario_id"] = pd.to_numeric(matrix["scenario_id"], errors="raise").astype(int)
    if matrix.duplicated(["expert", "horizon_days", "scenario_id"]).any():
        raise ValueError(f"La matriz de competencia tiene celdas duplicadas: {matrix_path}")
    data["scenario_id"] = pd.to_numeric(data["scenario_id"], errors="coerce")
    data["is_ood"] = _boolean_series(data["is_ood"], "is_ood")
    data["horizon_days"] = horizon_days
    data = data.merge(
        matrix,
        on=["expert", "horizon_days", "scenario_id"],
        how="left",
        validate="many_to_one",
    )
    data["competence_status"] = data["status"].fillna("desconocido")
    data.loc[data["scenario_id"].isna(), "competence_status"] = "scenario_missing"
    data.loc[
        data["is_ood"] | data["scenario_id"].lt(0),
        "competence_status",
    ] = "scenario_ood"
    data = data.drop(columns=["status"])
    return data.drop(columns=["_date_key"])


def _non_overlapping_prior_signals(data: pd.DataFrame) -> pd.DataFrame:
    selected = data.loc[
        _prediction_signals(data) & _valid_outcomes(data)
    ].sort_values(
        ["expert", "symbol", "decision_date", "episode_id"],
        kind="mergesort",
    )
    kept = []
    for _, group in selected.groupby(["expert", "symbol"], sort=False):
        active_until = None
        for index, row in group.iterrows():
            if active_until is None or row["decision_date"] >= active_until:
                kept.append(index)
                active_until = row["episode_end_date"]
    return selected.loc[kept].copy()


def _select_prior_expert(
    oof: pd.DataFrame,
    target_fold_id: str,
    horizon_days: int,
) -> Tuple[Optional[str], Dict[str, object]]:
    fold_order = {
        fold.fold_id: index for index, fold in enumerate(DEFAULT_WALK_FORWARD_FOLDS)
    }
    target_order = fold_order[target_fold_id]
    prior = oof.loc[
        oof["fold_id"].map(fold_order).lt(target_order)
        & oof["partition"].eq("validation")
        & oof["horizon_days"].eq(horizon_days)
    ]
    prior = _non_overlapping_prior_signals(prior)
    if prior.empty:
        return None, {"prior_expert": None, "prior_n": 0, "prior_mean_R": None}

    scores = []
    for expert, group in prior.groupby("expert", sort=True):
        block_count = (
            (group["decision_date"] - group["decision_date"].min()).dt.days
            .floordiv(BLOCK_DAYS)
            .nunique()
        )
        if len(group) < 30 or block_count < 6:
            continue
        scores.append({
            "expert": str(expert),
            "n": int(len(group)),
            "mean_R": float(group["episode_return_R"].mean()),
            "blocks": int(block_count),
        })
    if not scores:
        return None, {"prior_expert": None, "prior_n": 0, "prior_mean_R": None}
    winner = sorted(scores, key=lambda row: (-row["mean_R"], row["expert"]))[0]
    return winner["expert"], {
        "prior_expert": winner["expert"],
        "prior_n": winner["n"],
        "prior_mean_R": winner["mean_R"],
        "prior_blocks": winner["blocks"],
    }


def _random_expert_signals(
    data: pd.DataFrame,
    random_state: int,
    actionable: Optional[pd.Series] = None,
) -> pd.DataFrame:
    signal_mask = actionable if actionable is not None else _actionable_rows(data)
    candidates = data.loc[signal_mask].copy()
    if candidates.empty:
        return candidates
    chosen = []
    for (symbol, decision_date), group in candidates.groupby(
        ["symbol", "decision_date"], sort=True
    ):
        experts = sorted(group["expert"].astype(str).unique())
        key = (
            f"{random_state}|{symbol}|{decision_date.date()}|"
            f"{int(group['horizon_days'].iloc[0])}"
        )
        index = int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % len(experts)
        chosen.append(group.loc[group["expert"].astype(str).eq(experts[index])].iloc[0])
    return pd.DataFrame(chosen).reset_index(drop=True)


def _load_price_bars(
    symbol: str,
    price_data_dir: Path,
    cache: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    if symbol in cache:
        return cache[symbol]
    path = price_data_dir / f"{symbol}_features.csv"
    if not path.is_file():
        raise FileNotFoundError(f"No se encontraron barras para {symbol}: {path}")
    columns = [
        "date",
        "open",
        "close",
        "is_imputed_gap",
        "dist_to_sma_20",
        "dist_to_sma_50",
    ]
    header = pd.read_csv(path, nrows=0).columns
    missing = set(columns).difference(header)
    if missing:
        raise ValueError(f"El archivo de precios de {symbol} no contiene: {sorted(missing)}")
    bars = pd.read_csv(path, usecols=columns)
    bars["date"] = _utc_dates(bars["date"], "price date")
    bars = bars.sort_values("date", kind="mergesort").reset_index(drop=True)
    if bars["date"].duplicated().any():
        raise ValueError(f"Hay fechas de precio duplicadas para {symbol}")
    bars["is_imputed_gap"] = _boolean_series(bars["is_imputed_gap"], "is_imputed_gap")
    for column in ("open", "close", "dist_to_sma_20", "dist_to_sma_50"):
        bars[column] = pd.to_numeric(bars[column], errors="coerce")
    cache[symbol] = bars
    return bars


def _market_baseline_events(
    evaluation: pd.DataFrame,
    *,
    horizon_days: int,
    fold_end: pd.Timestamp,
    price_data_dir: Path,
    price_cache: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cost_counts = evaluation.groupby(["symbol", "decision_date"])["cost_fraction"].nunique(
        dropna=True
    )
    if cost_counts.gt(1).any():
        raise ValueError("Los costos difieren entre expertos para una misma oportunidad")
    opportunities = evaluation[
        ["symbol", "decision_date", "cost_fraction", "scenario_id", "is_ood"]
    ].drop_duplicates(["symbol", "decision_date"])
    price_context = {}
    for symbol in opportunities["symbol"].astype(str).unique():
        bars = _load_price_bars(symbol, price_data_dir, price_cache)
        price_context[symbol] = (
            bars,
            {date: index for index, date in enumerate(bars["date"])},
            bars["open"].to_numpy(dtype=float),
            bars["close"].to_numpy(dtype=float),
            bars["is_imputed_gap"].to_numpy(dtype=bool),
            bars["dist_to_sma_20"].to_numpy(dtype=float),
            bars["dist_to_sma_50"].to_numpy(dtype=float),
        )

    buy_hold = []
    sma_cross = []
    for row in opportunities.itertuples(index=False):
        symbol = str(row.symbol)
        (
            bars,
            date_locations,
            open_prices,
            close_prices,
            imputed,
            dist20_values,
            dist50_values,
        ) = price_context[symbol]
        decision = pd.Timestamp(row.decision_date)
        decision_index = date_locations.get(decision)
        if decision_index is None:
            continue
        entry_index = decision_index + 1
        exit_index = decision_index + horizon_days
        if exit_index >= len(bars):
            continue
        entry_date = bars.loc[entry_index, "date"]
        exit_date = bars.loc[exit_index, "date"]
        if entry_date != decision + pd.Timedelta(days=1):
            continue
        if exit_date != decision + pd.Timedelta(days=horizon_days) or exit_date > fold_end:
            continue
        if imputed[entry_index : exit_index + 1].any():
            continue
        entry = open_prices[entry_index]
        exit_price = close_prices[exit_index]
        cost = float(row.cost_fraction)
        if not np.isfinite(entry) or not np.isfinite(exit_price) or entry <= 0 or exit_price <= 0:
            continue
        gross = trade_return(entry, exit_price, "largo")
        event = {
            "symbol": str(row.symbol),
            "decision_date": decision,
            "episode_end_date": exit_date,
            "gross_return_fraction": gross,
            "cost_fraction": cost,
            "net_return_fraction": gross - cost,
            "episode_return_R": np.nan,
            "MAE_R": np.nan,
            "scenario_id": row.scenario_id,
            "is_ood": bool(row.is_ood),
        }
        buy_hold.append(event)

        close = close_prices[decision_index]
        dist20 = dist20_values[decision_index]
        dist50 = dist50_values[decision_index]
        if (
            np.isfinite(close)
            and close > 0
            and np.isfinite(dist20)
            and np.isfinite(dist50)
            and dist20 > -1.0
            and dist50 > -1.0
        ):
            sma20 = close / (1.0 + dist20)
            sma50 = close / (1.0 + dist50)
            if sma20 > sma50:
                sma_cross.append(event.copy())
    return pd.DataFrame(buy_hold), pd.DataFrame(sma_cross)


def _fixed_horizon_same_direction(
    closed_trades: pd.DataFrame,
    *,
    horizon_days: int,
    fold_end: pd.Timestamp,
    price_data_dir: Path,
    price_cache: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Return a per-trade counterfactual, holding each executed signal to horizon."""
    result = closed_trades.copy()
    extra_columns = (
        "fixed_horizon_exit_date",
        "fixed_horizon_gross_return_fraction",
        "fixed_horizon_net_return_fraction",
        "fixed_horizon_pnl_fraction_of_initial_equity",
        "exit_management_delta_net_return_fraction",
        "exit_management_delta_pnl_fraction_of_initial_equity",
        "fixed_horizon_status",
    )
    if result.empty:
        for column in extra_columns:
            result[column] = pd.Series(dtype="object")
        return result

    price_context = {}
    fixed_rows = []
    for row in result.itertuples(index=False):
        symbol = str(row.symbol)
        bars = _load_price_bars(symbol, price_data_dir, price_cache)
        if symbol not in price_context:
            price_context[symbol] = (
                {date: index for index, date in enumerate(bars["date"])},
                bars["open"].to_numpy(dtype=float),
                bars["close"].to_numpy(dtype=float),
                bars["is_imputed_gap"].to_numpy(dtype=bool),
                bars["date"].tolist(),
            )
        date_locations, open_prices, close_prices, imputed, dates = price_context[symbol]
        decision = pd.Timestamp(row.decision_date)
        decision_index = date_locations.get(decision)
        fixed = {
            "fixed_horizon_exit_date": pd.NaT,
            "fixed_horizon_gross_return_fraction": np.nan,
            "fixed_horizon_net_return_fraction": np.nan,
            "fixed_horizon_pnl_fraction_of_initial_equity": np.nan,
            "exit_management_delta_net_return_fraction": np.nan,
            "exit_management_delta_pnl_fraction_of_initial_equity": np.nan,
            "fixed_horizon_status": "missing_price_window",
        }
        if decision_index is None:
            fixed_rows.append(fixed)
            continue

        entry_index = decision_index + 1
        exit_index = decision_index + horizon_days
        if exit_index >= len(dates):
            fixed_rows.append(fixed)
            continue
        entry_date = pd.Timestamp(dates[entry_index])
        exit_date = pd.Timestamp(dates[exit_index])
        if (
            entry_date != decision + pd.Timedelta(days=1)
            or exit_date != decision + pd.Timedelta(days=horizon_days)
            or exit_date > fold_end
        ):
            fixed["fixed_horizon_status"] = "outside_evaluation_window"
            fixed_rows.append(fixed)
            continue
        if imputed[entry_index : exit_index + 1].any():
            fixed["fixed_horizon_status"] = "imputed_price_window"
            fixed_rows.append(fixed)
            continue

        entry = open_prices[entry_index]
        exit_price = close_prices[exit_index]
        if (
            not np.isfinite(entry)
            or not np.isfinite(exit_price)
            or entry <= 0
            or exit_price <= 0
        ):
            fixed["fixed_horizon_status"] = "invalid_price"
            fixed_rows.append(fixed)
            continue
        long_count = int(row.long_signal_count)
        short_count = int(row.short_signal_count)
        direction_count = long_count + short_count
        if direction_count <= 0:
            fixed["fixed_horizon_status"] = "missing_direction"
            fixed_rows.append(fixed)
            continue

        long_return = trade_return(entry, exit_price, "largo")
        short_return = trade_return(entry, exit_price, "corto")
        gross_return = (
            long_count * long_return + short_count * short_return
        ) / direction_count
        cost_fraction = float(row.cost_fraction)
        net_return = gross_return - cost_fraction
        notional = float(row.notional)
        delta_net = net_return - float(row.net_return_fraction)
        fixed.update({
            "fixed_horizon_exit_date": exit_date,
            "fixed_horizon_gross_return_fraction": gross_return,
            "fixed_horizon_net_return_fraction": net_return,
            "fixed_horizon_pnl_fraction_of_initial_equity": notional * net_return,
            "exit_management_delta_net_return_fraction": delta_net,
            "exit_management_delta_pnl_fraction_of_initial_equity": (
                notional * delta_net
            ),
            "fixed_horizon_status": "available",
        })
        fixed_rows.append(fixed)
    return pd.concat(
        [result.reset_index(drop=True), pd.DataFrame.from_records(fixed_rows)],
        axis=1,
    )


def _portfolio_exit_ablation_groups(
    event_groups: Sequence[Mapping[str, object]],
    *,
    horizon_days: int,
    fold_end: pd.Timestamp,
    price_data_dir: Path,
    price_cache: Dict[str, pd.DataFrame],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, int]]:
    """Build a common-window current/fixed pair from the same executable signals."""
    actual_groups = []
    fixed_groups = []
    unavailable: Dict[str, int] = {}
    price_context = {}
    for event in event_groups:
        legs = list(event["legs"])
        if len(legs) != 1:
            raise ValueError("El replay del ensemble requiere una pierna agregada por señal")
        leg = legs[0]
        decision = pd.Timestamp(event["decision_date"])
        if decision.tzinfo is None:
            decision = decision.tz_localize("UTC")
        entry_date = decision + pd.Timedelta(days=1)
        actual_exit = pd.Timestamp(leg["exit_date"])
        if actual_exit.tzinfo is None:
            actual_exit = actual_exit.tz_localize("UTC")
        if actual_exit < entry_date or actual_exit > fold_end:
            unavailable["actual_exit_outside_evaluation"] = (
                unavailable.get("actual_exit_outside_evaluation", 0) + 1
            )
            continue

        symbol = str(event["symbol"])
        bars = _load_price_bars(symbol, price_data_dir, price_cache)
        if symbol not in price_context:
            price_context[symbol] = (
                {date: index for index, date in enumerate(bars["date"])},
                bars["open"].to_numpy(dtype=float),
                bars["close"].to_numpy(dtype=float),
                bars["is_imputed_gap"].to_numpy(dtype=bool),
                bars["date"].tolist(),
            )
        date_locations, open_prices, close_prices, imputed, dates = price_context[symbol]
        decision_index = date_locations.get(decision)
        status = "available"
        if decision_index is None:
            status = "missing_price_window"
        else:
            entry_index = decision_index + 1
            exit_index = decision_index + horizon_days
            if exit_index >= len(dates):
                status = "missing_price_window"
            elif (
                pd.Timestamp(dates[entry_index]) != entry_date
                or pd.Timestamp(dates[exit_index])
                != decision + pd.Timedelta(days=horizon_days)
                or pd.Timestamp(dates[exit_index]) > fold_end
            ):
                status = "outside_evaluation_window"
            elif imputed[entry_index : exit_index + 1].any():
                status = "imputed_price_window"
            else:
                entry_price = open_prices[entry_index]
                exit_price = close_prices[exit_index]
                if (
                    not np.isfinite(entry_price)
                    or not np.isfinite(exit_price)
                    or entry_price <= 0
                    or exit_price <= 0
                ):
                    status = "invalid_price"

        if status != "available":
            unavailable[status] = unavailable.get(status, 0) + 1
            continue

        long_count = int(leg["long_signal_count"])
        short_count = int(leg["short_signal_count"])
        direction_count = long_count + short_count
        if direction_count <= 0:
            unavailable["missing_direction"] = (
                unavailable.get("missing_direction", 0) + 1
            )
            continue
        entry_price = open_prices[entry_index]
        exit_price = close_prices[exit_index]
        gross_return = (
            long_count * trade_return(entry_price, exit_price, "largo")
            + short_count * trade_return(entry_price, exit_price, "corto")
        ) / direction_count
        cost_fraction = float(leg["cost_fraction"])
        fixed_leg = {
            **leg,
            "exit_date": pd.Timestamp(dates[exit_index]),
            "gross_return_fraction": gross_return,
            "net_return_fraction": gross_return - cost_fraction,
            "episode_return_R": np.nan,
            "MAE_R": np.nan,
        }
        actual_groups.append({**event, "legs": [leg]})
        fixed_groups.append({**event, "legs": [fixed_leg]})

    return actual_groups, fixed_groups, unavailable


def _event_groups(
    selected: pd.DataFrame,
    *,
    fold_end: pd.Timestamp,
) -> Tuple[List[Dict[str, object]], int, int]:
    if selected.empty:
        return [], 0, 0
    opportunity_count = int(
        selected[["symbol", "decision_date"]].drop_duplicates().shape[0]
    )
    valid = selected.loc[_valid_outcomes(selected)].copy()
    valid = valid.loc[valid["episode_end_date"].le(fold_end)]
    if valid.empty:
        return [], opportunity_count, int(len(selected))
    if "scenario_id" not in valid:
        valid["scenario_id"] = np.nan
    if "is_ood" not in valid:
        valid["is_ood"] = False

    valid["net_return_fraction"] = valid["gross_return"] - valid["cost_fraction"]
    if not np.isfinite(valid["net_return_fraction"]).all():
        raise ValueError("Las operaciones deben tener retornos netos finitos")
    grouped = valid.groupby(["symbol", "decision_date"], sort=True).agg(
        exit_date=("episode_end_date", "max"),
        gross_return_fraction=("gross_return", "mean"),
        cost_fraction=("cost_fraction", "mean"),
        net_return_fraction=("net_return_fraction", "mean"),
        episode_return_R=("episode_return_R", "mean"),
        MAE_R=("MAE_R", "min"),
        source_leg_count=("episode_id", "count"),
        scenario_id=("scenario_id", "first"),
        is_ood=("is_ood", "first"),
        direction_mix=(
            "direction",
            lambda values: "|".join(sorted(set(values.dropna().astype(str)))),
        ),
        long_signal_count=("direction", lambda values: values.eq("largo").sum()),
        short_signal_count=("direction", lambda values: values.eq("corto").sum()),
    ).reset_index()
    groups = [
        {
            "symbol": str(row.symbol),
            "decision_date": row.decision_date,
            "source_leg_count": int(row.source_leg_count),
            "legs": [{
                "expert": "equal_weight_group",
                "exit_date": row.exit_date,
                "gross_return_fraction": float(row.gross_return_fraction),
                "cost_fraction": float(row.cost_fraction),
                "net_return_fraction": float(row.net_return_fraction),
                "episode_return_R": float(row.episode_return_R),
                "MAE_R": float(row.MAE_R) if pd.notna(row.MAE_R) else np.nan,
                "scenario_id": row.scenario_id,
                "is_ood": bool(row.is_ood),
                "direction_mix": row.direction_mix,
                "long_signal_count": int(row.long_signal_count),
                "short_signal_count": int(row.short_signal_count),
            }],
        }
        for row in grouped.itertuples(index=False)
    ]
    return groups, opportunity_count, int(len(selected) - len(valid))


def _market_event_groups(events: pd.DataFrame) -> Tuple[List[Dict[str, object]], int]:
    if events.empty:
        return [], 0
    groups = []
    for row in events.itertuples(index=False):
        groups.append({
            "symbol": str(row.symbol),
            "decision_date": row.decision_date,
            "legs": [{
                "expert": "market_baseline",
                "exit_date": row.episode_end_date,
                "gross_return_fraction": float(row.gross_return_fraction),
                "cost_fraction": float(row.cost_fraction),
                "net_return_fraction": float(row.net_return_fraction),
                "episode_return_R": np.nan,
                "MAE_R": np.nan,
                "scenario_id": row.scenario_id,
                "is_ood": bool(row.is_ood),
                "direction_mix": "largo",
                "long_signal_count": 1,
                "short_signal_count": 0,
            }],
        })
    return groups, int(len(groups))


def _attach_matched_long_returns(
    policy_groups: Mapping[str, List[Dict[str, object]]],
    long_groups: Sequence[Mapping[str, object]],
) -> None:
    long_by_opportunity = {
        (str(group["symbol"]), pd.Timestamp(group["decision_date"])): group["legs"][0]
        for group in long_groups
        if group["legs"]
    }
    for groups in policy_groups.values():
        for group in groups:
            baseline = long_by_opportunity.get(
                (str(group["symbol"]), pd.Timestamp(group["decision_date"]))
            )
            matched_return = (
                baseline["net_return_fraction"] if baseline is not None else None
            )
            for leg in group["legs"]:
                leg["matched_long_net_return_fraction"] = matched_return


def _block_bootstrap_mean_interval(
    data: pd.DataFrame,
    *,
    value_col: str,
    date_col: str,
    n_bootstrap: int,
    random_state: int,
) -> Dict[str, float]:
    values = pd.to_numeric(data[value_col], errors="coerce")
    dates = _utc_dates(data[date_col], date_col)
    valid = values.notna() & np.isfinite(values)
    if not valid.any():
        raise ValueError(f"No hay valores válidos en {value_col}")
    origin = dates.loc[valid].min().normalize()
    block_ids = ((dates.loc[valid] - origin).dt.days // BLOCK_DAYS).to_numpy()
    grouped = pd.DataFrame({
        "block": block_ids,
        "value": values.loc[valid].to_numpy(dtype=float),
    }).groupby("block")["value"].agg(["sum", "count"])
    sums = grouped["sum"].to_numpy(dtype=float)
    counts = grouped["count"].to_numpy(dtype=float)
    rng = np.random.default_rng(random_state)
    selections = rng.integers(0, len(grouped), size=(n_bootstrap, len(grouped)))
    sampled_sums = sums[selections].sum(axis=1)
    sampled_counts = counts[selections].sum(axis=1)
    means = sampled_sums / sampled_counts
    return {
        "mean": float(values.loc[valid].mean()),
        "lower": float(np.quantile(means, 0.025)),
        "upper": float(np.quantile(means, 0.975)),
        "block_days": BLOCK_DAYS,
        "n_blocks": int(len(grouped)),
        "n_observations": int(valid.sum()),
    }


def _simulate_portfolio(
    event_groups: Sequence[Mapping[str, object]],
    *,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    position_fraction: float = POSITION_FRACTION,
    max_gross_exposure: float = MAX_GROSS_EXPOSURE,
    n_bootstrap: int = 1000,
) -> Dict[str, object]:
    if not 0 < position_fraction <= 1 or not 0 < max_gross_exposure <= 1:
        raise ValueError("El tamaño de posición y la exposición máxima deben estar en (0, 1]")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap debe ser positivo")
    dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
    if not len(dates):
        raise ValueError("El periodo de evaluación está vacío")
    by_decision: Dict[pd.Timestamp, List[Mapping[str, object]]] = {}
    for event in event_groups:
        decision = pd.Timestamp(event["decision_date"])
        if decision.tzinfo is None:
            decision = decision.tz_localize("UTC")
        by_decision.setdefault(decision, []).append(event)

    active: List[Dict[str, object]] = []
    closed_trades = []
    skipped_events = []
    equity = 1.0
    daily_equity = []
    daily_exposure = []
    opened_groups = 0
    opened_legs = 0
    skipped_overlap = 0
    skipped_capacity = 0

    def skipped_event(
        event: Mapping[str, object],
        *,
        decision_date: pd.Timestamp,
        status: str,
    ) -> Dict[str, object]:
        legs = list(event["legs"])
        leg = legs[0] if legs else {}
        return {
            "symbol": str(event["symbol"]),
            "decision_date": decision_date,
            "exit_date": leg.get("exit_date"),
            "event_status": status,
            "gross_return_fraction": leg.get("gross_return_fraction"),
            "cost_fraction": leg.get("cost_fraction"),
            "net_return_fraction": leg.get("net_return_fraction"),
            "scenario_id": leg.get("scenario_id"),
            "is_ood": leg.get("is_ood"),
            "direction_mix": leg.get("direction_mix"),
            "long_signal_count": leg.get("long_signal_count"),
            "short_signal_count": leg.get("short_signal_count"),
            "matched_long_net_return_fraction": leg.get(
                "matched_long_net_return_fraction"
            ),
            "notional": 0.0,
            "gross_pnl_fraction_of_initial_equity": 0.0,
            "cost_drag_fraction_of_initial_equity": 0.0,
            "pnl_fraction_of_initial_equity": 0.0,
            "matched_long_pnl_fraction_of_initial_equity": 0.0,
            "excess_vs_matched_long_pnl_fraction_of_initial_equity": 0.0,
        }

    for current_date in dates:
        exposed_amount = sum(
            float(position["notional"])
            for position in active
            if position["entry_date"] <= current_date <= position["exit_date"]
        )
        daily_exposure.append(exposed_amount / equity if equity > 0 else np.nan)

        exiting = [position for position in active if position["exit_date"] == current_date]
        if exiting:
            pnl = sum(
                float(position["notional"])
                * float(position["net_return_fraction"])
                for position in exiting
            )
            equity += pnl
            if equity <= 0:
                raise ValueError("El capital del portafolio llegó a cero o menos")
            for position in exiting:
                closed_trades.append({
                    "symbol": position["symbol"],
                    "decision_date": position["decision_date"],
                    "entry_date": position["entry_date"],
                    "exit_date": position["exit_date"],
                    "net_return_fraction": position["net_return_fraction"],
                    "gross_return_fraction": position.get("gross_return_fraction"),
                    "cost_fraction": position.get("cost_fraction"),
                    "notional": position["notional"],
                    "gross_pnl_fraction_of_initial_equity": (
                        float(position["notional"])
                        * float(position["gross_return_fraction"])
                        if position.get("gross_return_fraction") is not None else np.nan
                    ),
                    "cost_drag_fraction_of_initial_equity": (
                        float(position["notional"])
                        * float(position["cost_fraction"])
                        if position.get("cost_fraction") is not None else np.nan
                    ),
                    "pnl_fraction_of_initial_equity": (
                        float(position["notional"])
                        * float(position["net_return_fraction"])
                    ),
                    "matched_long_net_return_fraction": position.get(
                        "matched_long_net_return_fraction"
                    ),
                    "matched_long_pnl_fraction_of_initial_equity": (
                        float(position["notional"])
                        * float(position["matched_long_net_return_fraction"])
                        if position.get("matched_long_net_return_fraction") is not None
                        else np.nan
                    ),
                    "excess_vs_matched_long_pnl_fraction_of_initial_equity": (
                        float(position["notional"])
                        * (
                            float(position["net_return_fraction"])
                            - float(position["matched_long_net_return_fraction"])
                        )
                        if position.get("matched_long_net_return_fraction") is not None
                        else np.nan
                    ),
                    "scenario_id": position.get("scenario_id"),
                    "is_ood": position.get("is_ood"),
                    "direction_mix": position.get("direction_mix"),
                    "long_signal_count": position.get("long_signal_count"),
                    "short_signal_count": position.get("short_signal_count"),
                    "episode_return_R": position["episode_return_R"],
                    "MAE_R": position["MAE_R"],
                    "event_status": "closed",
                })
            active = [position for position in active if position["exit_date"] != current_date]
        daily_equity.append(equity)

        todays_events = sorted(
            by_decision.get(current_date, []),
            key=lambda event: str(event["symbol"]),
        )
        if not todays_events or current_date >= end_date:
            continue
        active_symbols = {str(position["symbol"]) for position in active}
        candidates = [
            event for event in todays_events
            if str(event["symbol"]) not in active_symbols
        ]
        skipped_overlap += len(todays_events) - len(candidates)
        skipped_events.extend(
            skipped_event(event, decision_date=current_date, status="skipped_overlap")
            for event in todays_events
            if str(event["symbol"]) in active_symbols
        )
        current_notional = sum(float(position["notional"]) for position in active)
        available = max(0.0, max_gross_exposure * equity - current_notional)
        if not candidates or available <= 0:
            skipped_capacity += len(candidates)
            if available <= 0:
                skipped_events.extend(
                    skipped_event(
                        event,
                        decision_date=current_date,
                        status="skipped_capacity",
                    )
                    for event in candidates
                )
            continue
        per_group = min(position_fraction * equity, available / len(candidates))
        if per_group <= 0:
            skipped_capacity += len(candidates)
            skipped_events.extend(
                skipped_event(
                    event,
                    decision_date=current_date,
                    status="skipped_capacity",
                )
                for event in candidates
            )
            continue

        for event in candidates:
            legs = list(event["legs"])
            if not legs:
                skipped_events.append(
                    skipped_event(
                        event,
                        decision_date=current_date,
                        status="no_valid_legs",
                    )
                )
                continue
            entry_date = current_date + pd.Timedelta(days=1)
            valid_legs = [
                leg for leg in legs
                if entry_date <= pd.Timestamp(leg["exit_date"]) <= end_date
            ]
            if len(valid_legs) != len(legs):
                skipped_events.append(
                    skipped_event(
                        event,
                        decision_date=current_date,
                        status="exit_outside_evaluation",
                    )
                )
                continue
            leg_notional = per_group / len(valid_legs)
            for leg in valid_legs:
                exit_date = pd.Timestamp(leg["exit_date"])
                if exit_date.tzinfo is None:
                    exit_date = exit_date.tz_localize("UTC")
                active.append({
                    "symbol": str(event["symbol"]),
                    "decision_date": current_date,
                    "entry_date": entry_date,
                    "exit_date": exit_date,
                    "notional": leg_notional,
                    **leg,
                })
                opened_legs += 1
            opened_legs += int(event.get("source_leg_count", 0)) - len(valid_legs)
            opened_groups += 1

    equity_series = pd.Series(daily_equity, index=dates, dtype=float)
    daily_returns = equity_series.pct_change().fillna(0.0)
    peak = equity_series.cummax()
    drawdown = equity_series / peak - 1.0
    closed = pd.DataFrame.from_records(closed_trades)
    total_return = float(equity_series.iloc[-1] - 1.0)
    calendar_years = max(1.0 / 365.0, (len(dates) - 1) / 365.0)
    cagr = (
        float(equity_series.iloc[-1] ** (1.0 / calendar_years) - 1.0)
        if equity_series.iloc[-1] > 0 else -1.0
    )
    if closed.empty:
        mean_R = None
        mean_R_interval = None
        mean_trade_return = None
        return_interval = None
        profit_factor = None
        max_mae = None
    else:
        mean_R = (
            float(pd.to_numeric(closed["episode_return_R"], errors="coerce").mean())
            if pd.to_numeric(closed["episode_return_R"], errors="coerce").notna().any()
            else None
        )
        r_rows = closed.loc[pd.to_numeric(closed["episode_return_R"], errors="coerce").notna()].copy()
        mean_R_interval = (
            _block_bootstrap_mean_interval(
                r_rows,
                value_col="episode_return_R",
                date_col="decision_date",
                n_bootstrap=n_bootstrap,
                random_state=42,
            ) if len(r_rows) >= 2 else None
        )
        mean_trade_return = float(closed["net_return_fraction"].mean())
        return_interval = (
            _block_bootstrap_mean_interval(
                closed,
                value_col="net_return_fraction",
                date_col="decision_date",
                n_bootstrap=n_bootstrap,
                random_state=42,
            ) if len(closed) >= 2 else None
        )
        gains = float(closed.loc[closed["net_return_fraction"] > 0, "net_return_fraction"].sum())
        losses = float(abs(closed.loc[closed["net_return_fraction"] < 0, "net_return_fraction"].sum()))
        profit_factor = gains / losses if losses > 0 else None
        mae_values = pd.to_numeric(closed["MAE_R"], errors="coerce").dropna()
        max_mae = float(mae_values.min()) if not mae_values.empty else None

    if closed.empty:
        trade_blocks = 0
    else:
        closed_dates = pd.to_datetime(closed["decision_date"], utc=True)
        trade_blocks = int(
            ((closed_dates - start_date).dt.days // BLOCK_DAYS).nunique()
        )
    calendar_blocks = int(((dates - dates[0]).days // BLOCK_DAYS).nunique())
    return {
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown_closed_equity": float(drawdown.min()),
        "mean_gross_exposure": float(np.nanmean(daily_exposure)) if daily_exposure else 0.0,
        "max_gross_exposure": float(np.nanmax(daily_exposure)) if daily_exposure else 0.0,
        "trades_opened": int(opened_groups),
        "legs_opened": int(opened_legs),
        "closed_trades": closed,
        "skipped_events": pd.DataFrame.from_records(skipped_events),
        "mean_R": mean_R,
        "mean_R_interval": mean_R_interval,
        "mean_trade_return": mean_trade_return,
        "return_interval": return_interval,
        "profit_factor_net": profit_factor,
        "worst_trade_MAE_R": max_mae,
        "trade_date_blocks": trade_blocks,
        "calendar_blocks": calendar_blocks,
        "skipped_overlap": int(skipped_overlap),
        "skipped_capacity": int(skipped_capacity),
        "daily_returns": daily_returns,
        "daily_equity": equity_series,
    }


def _paired_block_bootstrap_delta(
    policy_returns: pd.Series,
    baseline_returns: pd.Series,
    *,
    n_bootstrap: int,
    random_state: int,
) -> Dict[str, Optional[float]]:
    if not policy_returns.index.equals(baseline_returns.index):
        raise ValueError("Las curvas comparadas deben compartir el mismo calendario")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap debe ser positivo")
    dates = policy_returns.index
    blocks = ((dates - dates[0]).days // BLOCK_DAYS).to_numpy()
    block_ids = np.unique(blocks)
    policy_values = policy_returns.to_numpy(dtype=float)
    baseline_values = baseline_returns.to_numpy(dtype=float)
    point_delta = float(
        np.prod(1.0 + policy_values)
        - np.prod(1.0 + baseline_values)
    )
    daily_excess = policy_values - baseline_values
    annualized_daily_excess = float(daily_excess.mean() * 365.0)
    if len(block_ids) < 2:
        return {
            "delta_total_return": point_delta,
            "annualized_mean_daily_excess": annualized_daily_excess,
            "lower": None,
            "upper": None,
            "blocks": int(len(block_ids)),
        }
    rng = np.random.default_rng(random_state)
    deltas = np.empty(n_bootstrap, dtype=float)
    indices_by_block = [np.flatnonzero(blocks == block_id) for block_id in block_ids]
    for index in range(n_bootstrap):
        selected = rng.integers(0, len(block_ids), size=len(block_ids))
        sampled_indices = np.concatenate([indices_by_block[item] for item in selected])
        deltas[index] = daily_excess[sampled_indices].mean() * 365.0
    return {
        "delta_total_return": point_delta,
        "annualized_mean_daily_excess": annualized_daily_excess,
        "lower": float(np.quantile(deltas, 0.025)),
        "upper": float(np.quantile(deltas, 0.975)),
        "blocks": int(len(block_ids)),
    }


def _row_for_result(
    *,
    fold_id: str,
    partition: str,
    horizon_days: int,
    policy: str,
    simulation: Mapping[str, object],
    opportunity_count: int,
    metadata: Mapping[str, object],
    delta_buy_hold: Optional[Mapping[str, object]] = None,
    delta_playbook: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    mean_R_ci = simulation["mean_R_interval"]
    trade_return_ci = simulation["return_interval"]

    def interval_value(interval: Optional[Mapping[str, object]], key: str) -> object:
        if interval is None:
            return None
        return interval.get(key)

    return {
        "fold_id": fold_id,
        "partition": partition,
        "horizon_days": int(horizon_days),
        "policy": policy,
        "prior_expert": metadata.get("prior_expert"),
        "prior_n": metadata.get("prior_n"),
        "prior_mean_R": metadata.get("prior_mean_R"),
        "signal_opportunities": int(opportunity_count),
        "trades_opened": int(simulation["trades_opened"]),
        "legs_opened": int(simulation["legs_opened"]),
        "coverage_pct": (
            float(simulation["trades_opened"] / opportunity_count * 100.0)
            if opportunity_count else 0.0
        ),
        "skipped_overlap": int(simulation["skipped_overlap"]),
        "skipped_capacity": int(simulation["skipped_capacity"]),
        "mean_R": simulation["mean_R"],
        "mean_R_ci_lower": interval_value(mean_R_ci, "lower"),
        "mean_R_ci_upper": interval_value(mean_R_ci, "upper"),
        "mean_trade_return_pct": (
            float(simulation["mean_trade_return"] * 100.0)
            if simulation["mean_trade_return"] is not None else None
        ),
        "mean_trade_return_ci_lower_pct": (
            float(interval_value(trade_return_ci, "lower") * 100.0)
            if interval_value(trade_return_ci, "lower") is not None else None
        ),
        "mean_trade_return_ci_upper_pct": (
            float(interval_value(trade_return_ci, "upper") * 100.0)
            if interval_value(trade_return_ci, "upper") is not None else None
        ),
        "profit_factor_net": simulation["profit_factor_net"],
        "total_return_pct": float(simulation["total_return"] * 100.0),
        "cagr_pct": float(simulation["cagr"] * 100.0),
        "max_drawdown_closed_equity_pct": float(
            simulation["max_drawdown_closed_equity"] * 100.0
        ),
        "mean_gross_exposure_pct": float(simulation["mean_gross_exposure"] * 100.0),
        "max_gross_exposure_pct": float(simulation["max_gross_exposure"] * 100.0),
        "worst_trade_MAE_R": simulation["worst_trade_MAE_R"],
        "date_blocks_30d": int(simulation["trade_date_blocks"]),
        "delta_vs_buy_hold_pct": (
            float(delta_buy_hold["delta_total_return"] * 100.0) if delta_buy_hold else None
        ),
        "delta_vs_buy_hold_mean_daily_ann_pct": (
            float(delta_buy_hold["annualized_mean_daily_excess"] * 100.0)
            if delta_buy_hold else None
        ),
        "delta_vs_buy_hold_mean_daily_ann_ci_lower_pct": (
            float(delta_buy_hold["lower"] * 100.0)
            if delta_buy_hold and delta_buy_hold["lower"] is not None else None
        ),
        "delta_vs_buy_hold_mean_daily_ann_ci_upper_pct": (
            float(delta_buy_hold["upper"] * 100.0)
            if delta_buy_hold and delta_buy_hold["upper"] is not None else None
        ),
        "delta_vs_playbook_rules_pct": (
            float(delta_playbook["delta_total_return"] * 100.0)
            if delta_playbook else None
        ),
        "delta_vs_playbook_rules_mean_daily_ann_pct": (
            float(delta_playbook["annualized_mean_daily_excess"] * 100.0)
            if delta_playbook else None
        ),
        "delta_vs_playbook_rules_mean_daily_ann_ci_lower_pct": (
            float(delta_playbook["lower"] * 100.0)
            if delta_playbook and delta_playbook["lower"] is not None else None
        ),
        "delta_vs_playbook_rules_mean_daily_ann_ci_upper_pct": (
            float(delta_playbook["upper"] * 100.0)
            if delta_playbook and delta_playbook["upper"] is not None else None
        ),
        "sample_status": (
            "adequate"
            if int(simulation["trades_opened"]) >= 30
            and int(simulation["trade_date_blocks"]) >= 6
            else "insufficient"
        ),
        "scope": "OOF validation/reserved_validation through 2024; final test excluded",
    }


def run_v2_policy_evaluation(
    *,
    oof_path: Path,
    scenario_root: Path,
    competence_root: Path,
    price_data_dir: Path,
    folds: Sequence[str] = EVALUATION_FOLDS,
    horizons: Sequence[int] = EVALUATION_HORIZONS,
    position_fraction: float = POSITION_FRACTION,
    max_gross_exposure: float = MAX_GROSS_EXPOSURE,
    n_bootstrap: int = 1000,
    random_state: int = 42,
    attribution_output_path: Optional[Path] = None,
    overwrite_attribution: bool = False,
    portfolio_exit_ablation_output_path: Optional[Path] = None,
    overwrite_portfolio_exit_ablation: bool = False,
) -> pd.DataFrame:
    """Evaluate predeclared policies on F3/F4 OOF and held-out assets."""
    if not folds or set(folds) - set(EVALUATION_FOLDS):
        raise ValueError(f"Solo se admiten folds de evaluación {EVALUATION_FOLDS}")
    if not horizons or set(horizons) - set(EVALUATION_HORIZONS):
        raise ValueError(f"Solo se admiten los horizontes prioritarios {EVALUATION_HORIZONS}")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap debe ser positivo")
    if (
        portfolio_exit_ablation_output_path is not None
        and Path(portfolio_exit_ablation_output_path).exists()
        and not overwrite_portfolio_exit_ablation
    ):
        raise FileExistsError(
            "La ablación de cartera ya existe; use --overwrite tras verificar: "
            f"{portfolio_exit_ablation_output_path}"
        )
    load_started = time.perf_counter()
    oof = _read_oof(Path(oof_path))
    print(f"OOF leído: {time.perf_counter() - load_started:.1f}s", flush=True)
    price_cache: Dict[str, pd.DataFrame] = {}
    result_rows = []
    attribution_rows = []
    portfolio_exit_ablation_rows = []
    for fold_id in folds:
        fold = next(fold for fold in DEFAULT_WALK_FORWARD_FOLDS if fold.fold_id == fold_id)
        fold_end = pd.Timestamp(fold.validation_end, tz="UTC")
        fold_start = pd.Timestamp(fold.validation_start, tz="UTC")
        fold_oof = oof.loc[oof["fold_id"].eq(fold_id)]
        if fold_oof.empty:
            raise ValueError(f"No hay predicciones OOF para {fold_id}")
        for horizon_days in horizons:
            prior_started = time.perf_counter()
            prior_expert, prior_metadata = _select_prior_expert(
                oof, fold_id, horizon_days
            )
            print(
                f"Selección previa {fold_id}/{horizon_days}d: "
                f"{time.perf_counter() - prior_started:.1f}s",
                flush=True,
            )
            for partition in ("validation", "reserved_validation"):
                cell_started = time.perf_counter()
                print(f"Evaluando {fold_id}/{partition}/{horizon_days}d...", flush=True)
                evaluation = fold_oof.loc[
                    fold_oof["partition"].eq(partition)
                    & fold_oof["horizon_days"].eq(horizon_days)
                ].copy()
                if evaluation.empty:
                    raise ValueError(
                        f"No hay OOF para {fold_id}/{partition}/{horizon_days}d"
                    )
                evaluation = _attach_competence(
                    evaluation,
                    fold_id,
                    horizon_days,
                    Path(scenario_root),
                    Path(competence_root),
                )
                print(f"  Escenarios: {time.perf_counter() - cell_started:.1f}s", flush=True)
                signal_started = time.perf_counter()
                candidate_signals = _actionable_rows(evaluation)
                predicted_signals = _prediction_signals(
                    evaluation,
                    actionable=candidate_signals,
                )

                selected_rows = {
                    "abstain": evaluation.iloc[0:0].copy(),
                    "ac_matrix": _arbitrated_signals(evaluation, predicted_signals),
                    "ml_equal_weight": evaluation.loc[predicted_signals].copy(),
                    "best_prior_expert": evaluation.loc[
                        predicted_signals & evaluation["expert"].eq(prior_expert)
                    ].copy() if prior_expert else evaluation.iloc[0:0].copy(),
                    "playbook_rules": evaluation.loc[candidate_signals].copy(),
                    "random_playbook_expert": _random_expert_signals(
                        evaluation,
                        random_state,
                        actionable=candidate_signals,
                    ),
                }
                print(
                    f"  Señales: {time.perf_counter() - signal_started:.1f}s",
                    flush=True,
                )
                market_started = time.perf_counter()
                market_buy_hold, market_sma = _market_baseline_events(
                    evaluation,
                    horizon_days=horizon_days,
                    fold_end=fold_end,
                    price_data_dir=Path(price_data_dir),
                    price_cache=price_cache,
                )
                print(
                    f"  Baselines de mercado: {time.perf_counter() - market_started:.1f}s",
                    flush=True,
                )

                grouping_started = time.perf_counter()
                policy_groups: Dict[str, List[Dict[str, object]]] = {}
                opportunities: Dict[str, int] = {}
                unresolved: Dict[str, int] = {}
                for policy, rows in selected_rows.items():
                    groups, count, unresolved_count = _event_groups(
                        rows,
                        fold_end=fold_end,
                    )
                    policy_groups[policy] = groups
                    opportunities[policy] = count
                    unresolved[policy] = unresolved_count
                policy_groups["buy_and_hold"], opportunities["buy_and_hold"] = (
                    _market_event_groups(market_buy_hold)
                )
                policy_groups["sma20_above_sma50"], opportunities["sma20_above_sma50"] = (
                    _market_event_groups(market_sma)
                )
                _attach_matched_long_returns(
                    policy_groups,
                    policy_groups["buy_and_hold"],
                )
                unresolved["buy_and_hold"] = 0
                unresolved["sma20_above_sma50"] = 0
                print(
                    f"  Episodios: {time.perf_counter() - grouping_started:.1f}s",
                    flush=True,
                )

                backtest_started = time.perf_counter()
                simulations = {
                    policy: _simulate_portfolio(
                        policy_groups[policy],
                        start_date=fold_start,
                        end_date=fold_end,
                        position_fraction=position_fraction,
                        max_gross_exposure=max_gross_exposure,
                        n_bootstrap=n_bootstrap,
                    )
                    for policy in _POLICIES
                }
                if portfolio_exit_ablation_output_path is not None:
                    common_actual_groups, fixed_groups, unavailable = (
                        _portfolio_exit_ablation_groups(
                            policy_groups["ml_equal_weight"],
                            horizon_days=horizon_days,
                            fold_end=fold_end,
                            price_data_dir=Path(price_data_dir),
                            price_cache=price_cache,
                        )
                    )
                    current_common = _simulate_portfolio(
                        common_actual_groups,
                        start_date=fold_start,
                        end_date=fold_end,
                        position_fraction=position_fraction,
                        max_gross_exposure=max_gross_exposure,
                        n_bootstrap=n_bootstrap,
                    )
                    fixed_horizon = _simulate_portfolio(
                        fixed_groups,
                        start_date=fold_start,
                        end_date=fold_end,
                        position_fraction=position_fraction,
                        max_gross_exposure=max_gross_exposure,
                        n_bootstrap=n_bootstrap,
                    )
                    delta = _paired_block_bootstrap_delta(
                        fixed_horizon["daily_returns"],
                        current_common["daily_returns"],
                        n_bootstrap=n_bootstrap,
                        random_state=random_state + 2,
                    )
                    portfolio_exit_ablation_rows.append({
                        "fold_id": fold_id,
                        "partition": partition,
                        "horizon_days": int(horizon_days),
                        "position_fraction": float(position_fraction),
                        "max_gross_exposure": float(max_gross_exposure),
                        "eligible_signal_groups": int(
                            len(policy_groups["ml_equal_weight"])
                        ),
                        "common_window_signal_groups": len(common_actual_groups),
                        "common_universe_excluded_count": int(sum(unavailable.values())),
                        **{
                            f"common_universe_excluded_{status}": count
                            for status, count in sorted(unavailable.items())
                        },
                        "current_trades_opened": current_common["trades_opened"],
                        "fixed_horizon_trades_opened": fixed_horizon["trades_opened"],
                        "current_skipped_overlap": current_common["skipped_overlap"],
                        "fixed_horizon_skipped_overlap": fixed_horizon["skipped_overlap"],
                        "current_skipped_capacity": current_common["skipped_capacity"],
                        "fixed_horizon_skipped_capacity": fixed_horizon["skipped_capacity"],
                        "current_total_return_pct": current_common["total_return"] * 100.0,
                        "fixed_horizon_total_return_pct": (
                            fixed_horizon["total_return"] * 100.0
                        ),
                        "fixed_minus_current_total_return_pct": (
                            delta["delta_total_return"] * 100.0
                        ),
                        "current_cagr_pct": current_common["cagr"] * 100.0,
                        "fixed_horizon_cagr_pct": fixed_horizon["cagr"] * 100.0,
                        "current_max_drawdown_closed_equity_pct": (
                            current_common["max_drawdown_closed_equity"] * 100.0
                        ),
                        "fixed_horizon_max_drawdown_closed_equity_pct": (
                            fixed_horizon["max_drawdown_closed_equity"] * 100.0
                        ),
                        "current_mean_gross_exposure_pct": (
                            current_common["mean_gross_exposure"] * 100.0
                        ),
                        "fixed_horizon_mean_gross_exposure_pct": (
                            fixed_horizon["mean_gross_exposure"] * 100.0
                        ),
                        "current_max_gross_exposure_pct": (
                            current_common["max_gross_exposure"] * 100.0
                        ),
                        "fixed_horizon_max_gross_exposure_pct": (
                            fixed_horizon["max_gross_exposure"] * 100.0
                        ),
                        "fixed_minus_current_mean_daily_excess_ann_pct": (
                            delta["annualized_mean_daily_excess"] * 100.0
                        ),
                        "fixed_minus_current_mean_daily_excess_ci_lower_pct": (
                            delta["lower"] * 100.0
                            if delta["lower"] is not None else np.nan
                        ),
                        "fixed_minus_current_mean_daily_excess_ci_upper_pct": (
                            delta["upper"] * 100.0
                            if delta["upper"] is not None else np.nan
                        ),
                        "paired_bootstrap_blocks_30d": delta["blocks"],
                    })
                for policy in ("ml_equal_weight", "playbook_rules"):
                    simulations[policy]["closed_trades"] = _fixed_horizon_same_direction(
                        simulations[policy]["closed_trades"],
                        horizon_days=horizon_days,
                        fold_end=fold_end,
                        price_data_dir=Path(price_data_dir),
                        price_cache=price_cache,
                    )
                for policy, simulation in simulations.items():
                    for records in (
                        simulation["closed_trades"],
                        simulation["skipped_events"],
                    ):
                        for record in records.to_dict(orient="records"):
                            attribution_rows.append({
                                "fold_id": fold_id,
                                "partition": partition,
                                "horizon_days": int(horizon_days),
                                "policy": policy,
                                **record,
                            })
                print(
                    f"  Backtests/bootstrap: {time.perf_counter() - backtest_started:.1f}s",
                    flush=True,
                )
                baseline_buy_hold = simulations["buy_and_hold"]["daily_returns"]
                baseline_playbook = simulations["playbook_rules"]["daily_returns"]
                for policy in _POLICIES:
                    delta_buy_hold = None
                    delta_playbook = None
                    if policy not in {"buy_and_hold", "abstain"}:
                        delta_buy_hold = _paired_block_bootstrap_delta(
                            simulations[policy]["daily_returns"],
                            baseline_buy_hold,
                            n_bootstrap=n_bootstrap,
                            random_state=random_state,
                        )
                    if policy != "playbook_rules":
                        delta_playbook = _paired_block_bootstrap_delta(
                            simulations[policy]["daily_returns"],
                            baseline_playbook,
                            n_bootstrap=n_bootstrap,
                            random_state=random_state + 1,
                        )
                    metadata = prior_metadata if policy == "best_prior_expert" else {}
                    row = _row_for_result(
                        fold_id=fold_id,
                        partition=partition,
                        horizon_days=horizon_days,
                        policy=policy,
                        simulation=simulations[policy],
                        opportunity_count=opportunities[policy],
                        metadata=metadata,
                        delta_buy_hold=delta_buy_hold,
                        delta_playbook=delta_playbook,
                    )
                    row["unresolved_signals_excluded"] = unresolved[policy]
                    result_rows.append(row)

    report = pd.DataFrame.from_records(result_rows)
    report["progression_assessment"] = "reference"
    primary = report.loc[report["policy"].eq("ml_equal_weight")].copy()
    for horizon_days, group in primary.groupby("horizon_days"):
        required_cells = len(folds) * 2
        candidate = (
            len(group) == required_cells
            and group["sample_status"].eq("adequate").all()
            and group["delta_vs_buy_hold_mean_daily_ann_ci_lower_pct"].gt(0).all()
            and group["delta_vs_playbook_rules_mean_daily_ann_ci_lower_pct"].gt(0).all()
        )
        assessment = (
            "eligible_for_confirmatory_review"
            if candidate else "not_confirmed"
        )
        mask = report["policy"].eq("ml_equal_weight") & report["horizon_days"].eq(
            horizon_days
        )
        report.loc[mask, "progression_assessment"] = assessment
    if attribution_output_path is not None:
        save_v2_policy_attribution(
            pd.DataFrame.from_records(attribution_rows),
            attribution_output_path,
            overwrite=overwrite_attribution,
        )
    if portfolio_exit_ablation_output_path is not None:
        portfolio_exit_summary = pd.DataFrame.from_records(
            portfolio_exit_ablation_rows
        ).sort_values(
            ["fold_id", "partition", "horizon_days"],
            kind="mergesort",
        )
        output_path = Path(portfolio_exit_ablation_output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        portfolio_exit_summary.to_csv(output_path, index=False)
    return report


def save_v2_policy_evaluation(
    report: pd.DataFrame,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"El informe ya existe; use --overwrite tras verificar: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(path, index=False)


def save_v2_policy_attribution(
    attribution: pd.DataFrame,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"El detalle de atribución ya existe; use --overwrite tras verificar: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    attribution.to_csv(path, index=False)
