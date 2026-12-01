"""Exploratory paired ablation of current replay exits versus fixed-horizon exits."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import pandas as pd


_CELL_COLUMNS = ["fold_id", "partition", "horizon_days", "policy"]
_DIMENSIONS = {
    "overall": None,
    "direction": "direction_mix",
    "asset": "symbol",
    "regime": "regime",
}
_BLOCK_DAYS = 30


def _regime_key(scenario_id: object, is_ood: object) -> str:
    if pd.notna(is_ood) and str(is_ood).strip().lower() in {"true", "1"}:
        return "OOD"
    if pd.isna(scenario_id):
        return "unknown"
    value = float(scenario_id)
    if value < 0:
        return "OOD"
    return f"scenario_{int(value)}"


def _block_interval(
    group: pd.DataFrame,
    *,
    origin: pd.Timestamp,
    seed_key: str,
    n_bootstrap: int,
) -> tuple[float, float]:
    days = pd.to_datetime(group["decision_date"], utc=True).dt.normalize()
    values = pd.to_numeric(
        group["exit_management_delta_net_return_fraction"],
        errors="raise",
    ).to_numpy(dtype=float)
    block_ids = ((days - origin).dt.days // _BLOCK_DAYS).to_numpy()
    block_sums = []
    block_counts = []
    for block_id in np.unique(block_ids):
        block_values = values[block_ids == block_id]
        block_sums.append(float(block_values.sum()))
        block_counts.append(int(len(block_values)))
    sums = np.asarray(block_sums, dtype=float)
    counts = np.asarray(block_counts, dtype=float)
    seed = int.from_bytes(
        hashlib.sha256(seed_key.encode("utf-8")).digest()[:8],
        "big",
    )
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(sums), size=(n_bootstrap, len(sums)))
    means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_v2_exit_ablation(
    trade_attribution: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """Summarize same-entry, same-direction fixed-horizon counterfactuals."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap debe ser positivo")
    required = {
        *_CELL_COLUMNS,
        "policy",
        "event_status",
        "fixed_horizon_status",
        "decision_date",
        "exit_date",
        "entry_date",
        "symbol",
        "direction_mix",
        "scenario_id",
        "is_ood",
        "net_return_fraction",
        "fixed_horizon_net_return_fraction",
        "notional",
        "pnl_fraction_of_initial_equity",
        "fixed_horizon_pnl_fraction_of_initial_equity",
        "exit_management_delta_net_return_fraction",
        "exit_management_delta_pnl_fraction_of_initial_equity",
        "cost_fraction",
    }
    missing = required.difference(trade_attribution.columns)
    if missing:
        raise ValueError(f"Faltan columnas para la ablación de salida: {sorted(missing)}")
    trades = trade_attribution.loc[
        trade_attribution["policy"].eq("ml_equal_weight")
        & trade_attribution["event_status"].eq("closed")
    ].copy()
    if trades.empty:
        raise ValueError("No hay operaciones del ensemble para la ablación")

    trades["regime"] = [
        _regime_key(scenario_id, is_ood)
        for scenario_id, is_ood in zip(trades["scenario_id"], trades["is_ood"])
    ]
    trades["fixed_horizon_available"] = trades["fixed_horizon_status"].eq("available")
    records = []
    for cell_key, cell in trades.groupby(_CELL_COLUMNS, sort=True, dropna=False):
        origin = pd.to_datetime(cell["decision_date"], utc=True).min().normalize()
        available = cell.loc[cell["fixed_horizon_available"]].copy()
        for dimension, column in _DIMENSIONS.items():
            groups = (
                [("all", cell, available)]
                if column is None
                else [
                    (
                        str(value),
                        all_group,
                        all_group.loc[all_group["fixed_horizon_available"]],
                    )
                    for value, all_group in cell.groupby(column, sort=True, dropna=False)
                ]
            )
            for value, all_group, matched in groups:
                date_blocks = 0
                lower = upper = np.nan
                if not matched.empty:
                    dates = pd.to_datetime(matched["decision_date"], utc=True)
                    block_ids = ((dates - origin).dt.days // _BLOCK_DAYS).unique()
                    date_blocks = int(len(block_ids))
                    if (
                        dimension in {"overall", "direction"}
                        and len(matched) >= 30
                        and date_blocks >= 6
                    ):
                        lower, upper = _block_interval(
                            matched,
                            origin=origin,
                            seed_key="|".join(map(str, (*cell_key, dimension, value))),
                            n_bootstrap=n_bootstrap,
                        )
                actual_returns = pd.to_numeric(
                    matched["net_return_fraction"], errors="coerce"
                )
                fixed_returns = pd.to_numeric(
                    matched["fixed_horizon_net_return_fraction"], errors="coerce"
                )
                deltas = pd.to_numeric(
                    matched["exit_management_delta_net_return_fraction"],
                    errors="coerce",
                )
                actual_hold_days = (
                    pd.to_datetime(matched["exit_date"], utc=True)
                    - pd.to_datetime(matched["entry_date"], utc=True)
                ).dt.days
                records.append({
                    **dict(zip(_CELL_COLUMNS, cell_key)),
                    "dimension": dimension,
                    "dimension_value": value,
                    "actual_trade_count": int(len(all_group)),
                    "counterfactual_available_count": int(len(matched)),
                    "counterfactual_unavailable_count": int(
                        len(all_group) - len(matched)
                    ),
                    "counterfactual_coverage_pct": (
                        float(len(matched) / len(all_group) * 100.0)
                        if len(all_group) else np.nan
                    ),
                    "date_blocks_30d": date_blocks,
                    "actual_mean_net_return_pct": (
                        float(actual_returns.mean() * 100.0)
                        if not actual_returns.empty else np.nan
                    ),
                    "fixed_horizon_mean_net_return_pct": (
                        float(fixed_returns.mean() * 100.0)
                        if not fixed_returns.empty else np.nan
                    ),
                    "fixed_minus_actual_mean_return_pct": (
                        float(deltas.mean() * 100.0)
                        if not deltas.empty else np.nan
                    ),
                    "fixed_minus_actual_mean_return_ci_lower_pct": (
                        float(lower * 100.0) if pd.notna(lower) else np.nan
                    ),
                    "fixed_minus_actual_mean_return_ci_upper_pct": (
                        float(upper * 100.0) if pd.notna(upper) else np.nan
                    ),
                    "fixed_horizon_wins_pct": (
                        float(deltas.gt(0).mean() * 100.0)
                        if not deltas.empty else np.nan
                    ),
                    "actual_pnl_pct_initial_equity": float(
                        pd.to_numeric(
                            matched["pnl_fraction_of_initial_equity"],
                            errors="coerce",
                        ).sum() * 100.0
                    ),
                    "fixed_horizon_pnl_pct_initial_equity": float(
                        pd.to_numeric(
                            matched["fixed_horizon_pnl_fraction_of_initial_equity"],
                            errors="coerce",
                        ).sum() * 100.0
                    ),
                    "fixed_minus_actual_pnl_pct_initial_equity": float(
                        pd.to_numeric(
                            matched[
                                "exit_management_delta_pnl_fraction_of_initial_equity"
                            ],
                            errors="coerce",
                        ).sum() * 100.0
                    ),
                    "actual_mean_holding_days": (
                        float(actual_hold_days.mean())
                        if not actual_hold_days.empty else np.nan
                    ),
                    "fixed_horizon_days": int(cell_key[2]),
                    "mean_cost_bps": (
                        float(pd.to_numeric(matched["cost_fraction"], errors="coerce")
                              .mean() * 10_000)
                        if not matched.empty else np.nan
                    ),
                })
    return pd.DataFrame.from_records(records).sort_values(
        [*_CELL_COLUMNS, "dimension", "dimension_value"],
        kind="mergesort",
    ).reset_index(drop=True)


def _table(data: pd.DataFrame, columns: Mapping[str, str]) -> str:
    if data.empty:
        return "_Sin operaciones emparejadas disponibles._"
    selected = data[list(columns)].rename(columns=columns).copy()
    integer_columns = {
        "Horizonte (d)",
        "Operaciones",
        "Emparejadas",
        "Bloques de 30d",
        "Señales elegibles",
        "Universo común",
        "Excluidas del universo común",
        "Operaciones plan actual",
        "Operaciones horizonte fijo",
        "Solapamiento actual",
        "Solapamiento fijo",
        "Capacidad actual",
        "Capacidad fija",
        "Bloques bootstrap",
    }
    for column in selected.columns:
        if column in integer_columns:
            selected[column] = selected[column].map(
                lambda value: "—" if pd.isna(value) else str(int(value))
            )
        elif pd.api.types.is_numeric_dtype(selected[column]):
            selected[column] = selected[column].map(
                lambda value: "—" if pd.isna(value) else f"{value:.2f}"
            )
        else:
            selected[column] = selected[column].astype(str).str.replace(
                "|", r"\|", regex=False
            )
    header = "| " + " | ".join(selected.columns) + " |"
    separator = "|" + "|".join("---" for _ in selected.columns) + "|"
    body = [
        "| " + " | ".join(map(str, row)) + " |"
        for row in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *body])


def build_v2_exit_ablation_report(
    exit_summary: pd.DataFrame,
    policy_comparison: pd.DataFrame,
    policy_attribution_summary: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
) -> str:
    if exit_summary.empty:
        raise ValueError("No hay datos para generar el informe de ablación de salida")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap debe ser positivo")
    cell_keys = ["fold_id", "partition", "horizon_days"]
    overall = exit_summary.loc[exit_summary["dimension"].eq("overall")].copy()
    comparison = policy_comparison.loc[
        policy_comparison["policy"].eq("ml_equal_weight"),
        [*cell_keys, "total_return_pct", "max_drawdown_closed_equity_pct",
         "trades_opened"],
    ]
    attribution = policy_attribution_summary.loc[
        policy_attribution_summary["dimension"].eq("overall")
        & policy_attribution_summary["policy"].eq("ml_equal_weight"),
        [*cell_keys, "skipped_overlap", "skipped_capacity",
         "cost_drag_pct_initial_equity"],
    ]
    overview = overall.merge(comparison, on=cell_keys, validate="one_to_one").merge(
        attribution, on=cell_keys, validate="one_to_one"
    )
    positive_mean_cells = int(
        overview["fixed_minus_actual_mean_return_pct"].gt(0).sum()
    )
    positive_interval_cells = int(
        overview["fixed_minus_actual_mean_return_ci_lower_pct"].gt(0).sum()
    )
    overall_table = _table(
        overview.sort_values(["horizon_days", "fold_id", "partition"]),
        {
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "actual_trade_count": "Operaciones",
            "counterfactual_available_count": "Emparejadas",
            "counterfactual_coverage_pct": "Cobertura (%)",
            "actual_mean_net_return_pct": "Retorno medio plan actual (%)",
            "fixed_horizon_mean_net_return_pct": "Retorno medio horizonte fijo (%)",
            "fixed_minus_actual_mean_return_pct": "Fijo - actual (%)",
            "fixed_minus_actual_mean_return_ci_lower_pct": "IC 95% inferior",
            "fixed_minus_actual_mean_return_ci_upper_pct": "IC 95% superior",
            "fixed_horizon_wins_pct": "Casos donde fijo supera plan (%)",
            "fixed_minus_actual_pnl_pct_initial_equity": "Delta P&L (% equity inicial)",
            "max_drawdown_closed_equity_pct": "Drawdown realizado actual (%)",
            "cost_drag_pct_initial_equity": "Arrastre costos actual (%)",
            "skipped_overlap": "Omitidas por solapamiento",
            "skipped_capacity": "Omitidas por capacidad",
        },
    )
    directions = exit_summary.loc[exit_summary["dimension"].eq("direction")].copy()
    direction_table = _table(
        directions.sort_values(["horizon_days", "fold_id", "partition", "dimension_value"]),
        {
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "dimension_value": "Dirección",
            "actual_trade_count": "Operaciones",
            "counterfactual_available_count": "Emparejadas",
            "fixed_minus_actual_mean_return_pct": "Fijo - actual (%)",
            "fixed_minus_actual_mean_return_ci_lower_pct": "IC 95% inferior",
            "fixed_minus_actual_mean_return_ci_upper_pct": "IC 95% superior",
            "fixed_horizon_wins_pct": "Casos donde fijo supera plan (%)",
        },
    )
    descriptive_records = []
    for dimension in ("asset", "regime"):
        subset = exit_summary.loc[exit_summary["dimension"].eq(dimension)]
        for _, group in subset.groupby(cell_keys, sort=True):
            descriptive_records.extend(
                group.nlargest(2, "counterfactual_available_count").to_dict(
                    orient="records"
                )
            )
    descriptive = pd.DataFrame.from_records(descriptive_records)
    descriptive_table = _table(
        descriptive.head(40),
        {
            "dimension": "Desglose",
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "dimension_value": "Activo/escenario",
            "actual_trade_count": "Operaciones",
            "counterfactual_available_count": "Emparejadas",
            "fixed_minus_actual_mean_return_pct": "Fijo - actual (%)",
            "fixed_minus_actual_pnl_pct_initial_equity": "Delta P&L (%)",
        },
    )

    return f"""# Ablación de gestión de salida V2

## Diseño

Se toman las operaciones **realmente abiertas y cerradas** por `ml_equal_weight`.
Para cada una se conserva activo, fecha de entrada, dirección de los expertos y
nocional asignado; el contrafactual cierra en el horizonte fijo (7/14 días), con
el mismo costo y precio diario de cierre. Ambos retornos se miden sobre el
nocional de entrada. Las señales mixtas promedian
los resultados direccionales de sus expertos.

El delta es **horizonte fijo menos plan actual**: positivo favorece mantener hasta
el horizonte; negativo favorece el plan actual en esa operación. El intervalo
95 % de las filas por celda y dirección remuestrea bloques de 30 días de fechas
de decisión, {n_bootstrap} réplicas, solo cuando hay al menos 30 operaciones
emparejadas y 6 bloques temporales. Los cortes por activo/escenario son
descriptivos y no llevan intervalos confirmatorios.

## Resultados por celda

El horizonte fijo tiene un delta medio positivo en {positive_mean_cells} de
{len(overview)} celdas; el intervalo por bloques queda completamente por encima
de cero en {positive_interval_cells}. Estos intervalos son exploratorios y no
modifican el estado `not_confirmed`.

{overall_table}

## Resultados por dirección

{direction_table}

## Contexto por activo y escenario

Se muestran los dos activos y escenarios con más operaciones emparejadas por
celda; el CSV contiene el desglose completo. No se deben seleccionar activos o
escenarios retrospectivamente a partir de estos resultados.

{descriptive_table}

## Límites y decisión

Este es un **contrafactual por operación**, no una segunda curva de cartera: no
recalcula la exposición, el solapamiento ni las entradas que se habrían perdido
al prolongar operaciones. Por ello, el delta de P&L atribuido no es un retorno
compuesto ni una prueba de superioridad de cartera. Los costos son iguales en
ambos lados y se cancelan en el delta; la sensibilidad a costos sigue pendiente.
El drawdown reportado corresponde al plan actual solamente.

La evaluación utiliza F3/F4 y particiones ya consultadas, es exploratoria y no
autoriza cambios de umbral, gating B ni integración operativa. El estado
`not_confirmed` sigue vigente; el test final 2025 no se consultó.
"""


def save_v2_exit_ablation_summary(
    summary: pd.DataFrame,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"La ablación ya existe; use --overwrite tras verificar: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)


def save_v2_exit_ablation_report(
    exit_summary: pd.DataFrame,
    policy_comparison: pd.DataFrame,
    policy_attribution_summary: pd.DataFrame,
    output_path: Path,
    *,
    n_bootstrap: int = 1000,
    overwrite: bool = False,
) -> None:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"El informe de ablación ya existe; use --overwrite tras verificar: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        build_v2_exit_ablation_report(
            exit_summary,
            policy_comparison,
            policy_attribution_summary,
            n_bootstrap=n_bootstrap,
        ),
        encoding="utf-8",
    )


def build_v2_portfolio_exit_ablation_report(
    portfolio_summary: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
) -> str:
    if portfolio_summary.empty:
        raise ValueError("No hay datos para generar la ablación de cartera")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap debe ser positivo")
    required = {
        "fold_id",
        "partition",
        "horizon_days",
        "position_fraction",
        "max_gross_exposure",
        "eligible_signal_groups",
        "common_window_signal_groups",
        "common_universe_excluded_count",
        "current_trades_opened",
        "fixed_horizon_trades_opened",
        "current_skipped_overlap",
        "fixed_horizon_skipped_overlap",
        "current_skipped_capacity",
        "fixed_horizon_skipped_capacity",
        "current_total_return_pct",
        "fixed_horizon_total_return_pct",
        "fixed_minus_current_total_return_pct",
        "current_max_drawdown_closed_equity_pct",
        "fixed_horizon_max_drawdown_closed_equity_pct",
        "current_mean_gross_exposure_pct",
        "fixed_horizon_mean_gross_exposure_pct",
        "current_max_gross_exposure_pct",
        "fixed_horizon_max_gross_exposure_pct",
        "fixed_minus_current_mean_daily_excess_ann_pct",
        "fixed_minus_current_mean_daily_excess_ci_lower_pct",
        "fixed_minus_current_mean_daily_excess_ci_upper_pct",
        "paired_bootstrap_blocks_30d",
    }
    missing = required.difference(portfolio_summary.columns)
    if missing:
        raise ValueError(f"Faltan columnas de ablación de cartera: {sorted(missing)}")
    position_fractions = portfolio_summary["position_fraction"].dropna().unique()
    exposure_caps = portfolio_summary["max_gross_exposure"].dropna().unique()
    if len(position_fractions) != 1 or len(exposure_caps) != 1:
        raise ValueError("La ablación debe usar nocional y límite de exposición uniformes")
    position_fraction = float(position_fractions[0])
    max_gross_exposure = float(exposure_caps[0])
    fixed_wins = int(portfolio_summary["fixed_minus_current_total_return_pct"].gt(0).sum())
    positive_intervals = int(
        portfolio_summary[
            "fixed_minus_current_mean_daily_excess_ci_lower_pct"
        ].gt(0).sum()
    )
    table = _table(
        portfolio_summary.sort_values(
            ["horizon_days", "fold_id", "partition"],
            kind="mergesort",
        ),
        {
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "eligible_signal_groups": "Señales elegibles",
            "common_window_signal_groups": "Universo común",
            "common_universe_excluded_count": "Excluidas del universo común",
            "current_trades_opened": "Operaciones plan actual",
            "fixed_horizon_trades_opened": "Operaciones horizonte fijo",
            "current_skipped_overlap": "Solapamiento actual",
            "fixed_horizon_skipped_overlap": "Solapamiento fijo",
            "current_skipped_capacity": "Capacidad actual",
            "fixed_horizon_skipped_capacity": "Capacidad fija",
            "current_total_return_pct": "Retorno plan actual (%)",
            "fixed_horizon_total_return_pct": "Retorno horizonte fijo (%)",
            "fixed_minus_current_total_return_pct": "Delta retorno total (pp)",
            "current_cagr_pct": "CAGR plan actual (%)",
            "fixed_horizon_cagr_pct": "CAGR horizonte fijo (%)",
            "fixed_minus_current_mean_daily_excess_ann_pct": "Exceso diario anualizado (%)",
            "fixed_minus_current_mean_daily_excess_ci_lower_pct": "IC 95% inferior",
            "fixed_minus_current_mean_daily_excess_ci_upper_pct": "IC 95% superior",
            "current_max_drawdown_closed_equity_pct": "Drawdown actual (%)",
            "fixed_horizon_max_drawdown_closed_equity_pct": "Drawdown fijo (%)",
            "current_mean_gross_exposure_pct": "Exposición media actual (%)",
            "fixed_horizon_mean_gross_exposure_pct": "Exposición media fija (%)",
            "current_max_gross_exposure_pct": "Exposición máxima actual (%)",
            "fixed_horizon_max_gross_exposure_pct": "Exposición máxima fija (%)",
            "paired_bootstrap_blocks_30d": "Bloques bootstrap",
        },
    )
    return f"""# Ablación de gestión de salida V2 a nivel de cartera

## Diseño

Se comparan dos replays del ensemble con las mismas señales accionables y
direcciones: el plan de salida original y mantener cada posición hasta el
horizonte fijo. Ambos se restringen al mismo universo de señales con resultado
original resuelto, salida compatible con la entrada/fold y ventana de precios
completa y válida. Conservan dirección y costos registrados; cada variante
vuelve a simular entradas, cierres, tamaño nocional ({position_fraction:.1%}
del equity), límite de exposición
({max_gross_exposure:.1%}), solapamiento y capacidad; la asignación se
recalcula con el equity propio de cada variante.

El delta de retorno total es horizonte fijo menos plan actual y es un resultado
observado, no tiene intervalo. El intervalo informado corresponde al exceso
diario medio anualizado bootstrap pareado por bloques de 30 días ({n_bootstrap}
réplicas). Ambos usan calendario común. Retorno y drawdown provienen de equity
realizada al cierre de operaciones; no es una medición mark-to-market
intratrade.

## Resultados

El horizonte fijo tiene mayor retorno total en {fixed_wins} de
{len(portfolio_summary)} celdas; el límite inferior del intervalo pareado del
exceso diario queda por encima de cero en {positive_intervals}. Son resultados
exploratorios sobre folds y particiones ya consultados.

{table}

## Límites y decisión

El universo común excluye señales sin salida original resuelta, con una salida
incompatible con la entrada/fold o sin ventana fija completa, sin gaps imputados
y con precios válidos. La tabla informa cuántas señales quedaron fuera. Dentro
del universo común, las variantes pueden abrir distinta cantidad de operaciones
porque una posición más larga cambia solapamiento y capacidad; esa es parte del
efecto evaluado. El P&L no realizado no se marca diariamente, y una caída del
equity realizado puede elevar la exposición de posiciones abiertas por encima
del límite de entrada.

F3/F4 y `validation`/`reserved_validation` ya fueron consultados. Esto no es
evidencia confirmatoria, no habilita gating B ni integración operativa. El test
final 2025 no se consultó.
"""


def save_v2_portfolio_exit_ablation_report(
    portfolio_summary: pd.DataFrame,
    output_path: Path,
    *,
    n_bootstrap: int = 1000,
    overwrite: bool = False,
) -> None:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"El informe de cartera ya existe; use --overwrite tras verificar: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        build_v2_portfolio_exit_ablation_report(
            portfolio_summary,
            n_bootstrap=n_bootstrap,
        ),
        encoding="utf-8",
    )
