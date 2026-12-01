"""Exploratory asset, regime, cost, and matched-market attribution."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


_CELL_COLUMNS = ["fold_id", "partition", "horizon_days", "policy"]
_REQUIRED_COLUMNS = {
    *_CELL_COLUMNS,
    "symbol",
    "event_status",
    "decision_date",
    "scenario_id",
    "is_ood",
    "direction_mix",
    "cost_fraction",
    "gross_return_fraction",
    "net_return_fraction",
    "gross_pnl_fraction_of_initial_equity",
    "cost_drag_fraction_of_initial_equity",
    "pnl_fraction_of_initial_equity",
    "matched_long_net_return_fraction",
    "matched_long_pnl_fraction_of_initial_equity",
    "excess_vs_matched_long_pnl_fraction_of_initial_equity",
}


def _regime_key(scenario_id: object, is_ood: object) -> str:
    if pd.notna(is_ood) and str(is_ood).strip().lower() in {"true", "1"}:
        return "OOD"
    if pd.isna(scenario_id):
        return "unknown"
    value = float(scenario_id)
    if value < 0:
        return "OOD"
    return f"scenario_{int(value)}"


def summarize_v2_policy_attribution(attribution: pd.DataFrame) -> pd.DataFrame:
    """Aggregate simulated event attribution without treating it as confirmation."""
    missing = _REQUIRED_COLUMNS.difference(attribution.columns)
    if missing:
        raise ValueError(f"Faltan columnas de atribución: {sorted(missing)}")
    if attribution.empty:
        return pd.DataFrame(columns=[
            *_CELL_COLUMNS,
            "dimension",
            "dimension_value",
            "event_count",
            "closed_trades",
            "skipped_overlap",
            "skipped_capacity",
            "gross_pnl_pct_initial_equity",
            "cost_drag_pct_initial_equity",
            "net_pnl_pct_initial_equity",
            "matched_long_pnl_pct_initial_equity",
            "excess_vs_matched_long_pct_initial_equity",
            "mean_net_trade_return_pct",
            "median_net_trade_return_pct",
            "mean_cost_bps",
            "matched_trade_coverage_pct",
            "positive_pnl_share_pct",
        ])

    data = attribution.copy()
    data["cost_bps"] = pd.to_numeric(data["cost_fraction"], errors="coerce") * 10_000
    data["cost_bps"] = data["cost_bps"].round(2).map(
        lambda value: f"{value:.2f}" if pd.notna(value) else "unknown"
    )
    data["regime"] = [
        _regime_key(scenario_id, is_ood)
        for scenario_id, is_ood in zip(data["scenario_id"], data["is_ood"])
    ]
    data["_closed"] = data["event_status"].eq("closed")
    for column in (
        "gross_pnl_fraction_of_initial_equity",
        "cost_drag_fraction_of_initial_equity",
        "pnl_fraction_of_initial_equity",
        "matched_long_pnl_fraction_of_initial_equity",
        "excess_vs_matched_long_pnl_fraction_of_initial_equity",
    ):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    positive_totals = (
        data.loc[data["_closed"]]
        .assign(
            _positive_pnl=lambda frame: frame[
                "pnl_fraction_of_initial_equity"
            ].clip(lower=0)
        )
        .groupby(_CELL_COLUMNS, dropna=False)["_positive_pnl"]
        .sum()
    )
    records = []
    dimensions: Iterable[tuple[str, str]] = (
        ("overall", "_overall"),
        ("asset", "symbol"),
        ("direction", "direction_mix"),
        ("regime", "regime"),
        ("cost_bps", "cost_bps"),
    )
    for dimension, column in dimensions:
        groups = (
            [(key, group) for key, group in data.groupby(_CELL_COLUMNS, dropna=False)]
            if column == "_overall"
            else [
                (key, group)
                for key, group in data.groupby(
                    [*_CELL_COLUMNS, column], dropna=False, sort=True
                )
            ]
        )
        for key, group in groups:
            cell_key = key if isinstance(key, tuple) else (key,)
            if column == "_overall":
                cell_values = dict(zip(_CELL_COLUMNS, cell_key))
                dimension_value = "all"
            else:
                cell_values = dict(zip(_CELL_COLUMNS, cell_key[:-1]))
                dimension_value = str(cell_key[-1])
            closed = group.loc[group["_closed"]]
            closed_returns = pd.to_numeric(
                closed["net_return_fraction"], errors="coerce"
            ).dropna()
            positive_pnl = float(
                pd.to_numeric(
                    closed["pnl_fraction_of_initial_equity"], errors="coerce"
                ).clip(lower=0).sum()
            )
            total_positive = float(positive_totals.get(
                tuple(cell_values[column] for column in _CELL_COLUMNS), 0.0
            ))
            matched_count = int(
                pd.to_numeric(
                    closed["matched_long_net_return_fraction"], errors="coerce"
                ).notna().sum()
            )
            records.append({
                **cell_values,
                "dimension": dimension,
                "dimension_value": dimension_value,
                "event_count": int(len(group)),
                "closed_trades": int(len(closed)),
                "skipped_overlap": int(group["event_status"].eq("skipped_overlap").sum()),
                "skipped_capacity": int(group["event_status"].eq("skipped_capacity").sum()),
                "gross_pnl_pct_initial_equity": float(
                    pd.to_numeric(
                        closed["gross_pnl_fraction_of_initial_equity"],
                        errors="coerce",
                    ).sum() * 100.0
                ),
                "cost_drag_pct_initial_equity": float(
                    pd.to_numeric(
                        closed["cost_drag_fraction_of_initial_equity"],
                        errors="coerce",
                    ).sum() * 100.0
                ),
                "net_pnl_pct_initial_equity": float(
                    pd.to_numeric(
                        closed["pnl_fraction_of_initial_equity"],
                        errors="coerce",
                    ).sum() * 100.0
                ),
                "matched_long_pnl_pct_initial_equity": float(
                    pd.to_numeric(
                        closed["matched_long_pnl_fraction_of_initial_equity"],
                        errors="coerce",
                    ).sum() * 100.0
                ),
                "excess_vs_matched_long_pct_initial_equity": float(
                    pd.to_numeric(
                        closed[
                            "excess_vs_matched_long_pnl_fraction_of_initial_equity"
                        ],
                        errors="coerce",
                    ).sum() * 100.0
                ),
                "mean_net_trade_return_pct": (
                    float(closed_returns.mean() * 100.0)
                    if not closed_returns.empty else np.nan
                ),
                "median_net_trade_return_pct": (
                    float(closed_returns.median() * 100.0)
                    if not closed_returns.empty else np.nan
                ),
                "mean_cost_bps": (
                    float(pd.to_numeric(closed["cost_fraction"], errors="coerce").mean()
                          * 10_000)
                    if not closed.empty else np.nan
                ),
                "matched_trade_coverage_pct": (
                    float(matched_count / len(closed) * 100.0)
                    if len(closed) else np.nan
                ),
                "positive_pnl_share_pct": (
                    float(positive_pnl / total_positive * 100.0)
                    if total_positive > 0 else np.nan
                ),
            })

    return pd.DataFrame.from_records(records).sort_values(
        [*_CELL_COLUMNS, "dimension", "dimension_value"],
        kind="mergesort",
    ).reset_index(drop=True)


def _markdown_table(data: pd.DataFrame, columns: Mapping[str, str]) -> str:
    if data.empty:
        return "_Sin operaciones cerradas para mostrar._"
    selected = data[list(columns)].rename(columns=columns).copy()
    count_columns = {
        "Horizonte (d)",
        "Operaciones cerradas",
        "Omitidas por solapamiento",
        "Omitidas por capacidad",
        "Operaciones",
    }
    for column in selected.columns:
        if column in count_columns:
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
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def build_v2_policy_attribution_report(summary: pd.DataFrame) -> str:
    """Render a concise, descriptive report from the saved attribution summary."""
    if summary.empty:
        raise ValueError("No hay filas para generar el informe de atribución")
    overall = summary.loc[summary["dimension"].eq("overall")].copy()
    strategies = overall.loc[
        overall["policy"].isin(
            ("ml_equal_weight", "playbook_rules", "buy_and_hold")
        )
    ].sort_values(["horizon_days", "fold_id", "partition", "policy"])
    ml_overall = overall.loc[overall["policy"].eq("ml_equal_weight")]
    matched_is_negative_everywhere = (
        len(ml_overall) == 8
        and ml_overall["excess_vs_matched_long_pct_initial_equity"].lt(0).all()
    )
    matched_finding = (
        "En las ocho celdas del ensemble, el P&L atribuido a las operaciones "
        "cerradas quedó por debajo del largo emparejado."
        if matched_is_negative_everywhere
        else "El exceso frente al largo emparejado varía entre las celdas; consúltese la tabla."
    )
    cost_levels = sorted(
        pd.to_numeric(overall["mean_cost_bps"], errors="coerce")
        .dropna()
        .round(2)
        .unique()
    )
    if len(cost_levels) == 1:
        cost_context = (
            f"El costo observado es uniforme: {cost_levels[0]:.2f} bps por operación; "
            "estos datos no permiten medir sensibilidad a distintos costos."
        )
    elif cost_levels:
        cost_context = (
            "Los costos varían entre operaciones; el desglose no sustituye una prueba "
            "de sensibilidad de costos."
        )
    else:
        cost_context = "No hay costos válidos para inferir sensibilidad."
    comparison = _markdown_table(
        strategies,
        {
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "policy": "Política",
            "closed_trades": "Operaciones cerradas",
            "skipped_overlap": "Omitidas por solapamiento",
            "skipped_capacity": "Omitidas por capacidad",
            "gross_pnl_pct_initial_equity": "P&L bruto atribuido (% equity inicial)",
            "cost_drag_pct_initial_equity": "Arrastre de costos (% equity inicial)",
            "net_pnl_pct_initial_equity": "P&L neto atribuido (% equity inicial)",
            "excess_vs_matched_long_pct_initial_equity": "Exceso vs largo emparejado (% equity inicial)",
            "matched_trade_coverage_pct": "Cobertura del emparejamiento (%)",
        },
    )

    assets = summary.loc[
        summary["dimension"].eq("asset")
        & summary["policy"].eq("ml_equal_weight")
    ]
    top_assets = []
    for key, group in assets.groupby(_CELL_COLUMNS, sort=True):
        eligible = group.loc[group["closed_trades"].gt(0)].sort_values(
            ["positive_pnl_share_pct", "dimension_value"],
            ascending=[False, True],
            na_position="last",
        )
        if eligible.empty:
            continue
        top = eligible.iloc[0]
        top_five_share = eligible.head(5)["positive_pnl_share_pct"].sum(min_count=1)
        top_assets.append({
            "fold_id": key[0],
            "partition": key[1],
            "horizon_days": key[2],
            "symbol": top["dimension_value"],
            "positive_pnl_share_pct": top["positive_pnl_share_pct"],
            "top_5_positive_pnl_share_pct": top_five_share,
            "net_pnl_pct_initial_equity": top["net_pnl_pct_initial_equity"],
        })
    asset_table = _markdown_table(
        pd.DataFrame.from_records(top_assets),
        {
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "symbol": "Activo con mayor aporte positivo",
            "positive_pnl_share_pct": "Cuota del P&L positivo (%)",
            "top_5_positive_pnl_share_pct": "Cuota top 5 activos (%)",
            "net_pnl_pct_initial_equity": "P&L neto atribuido del activo (%)",
        },
    )

    regimes = summary.loc[
        summary["dimension"].eq("regime")
        & summary["policy"].eq("ml_equal_weight")
    ]
    regime_records = []
    for key, group in regimes.groupby(_CELL_COLUMNS, sort=True):
        eligible = group.loc[group["closed_trades"].gt(0)].sort_values(
            ["closed_trades", "dimension_value"],
            ascending=[False, True],
        )
        if eligible.empty:
            continue
        top = eligible.iloc[0]
        regime_records.append({
            "fold_id": key[0],
            "partition": key[1],
            "horizon_days": key[2],
            "regime": top["dimension_value"],
            "closed_trades": top["closed_trades"],
            "net_pnl_pct_initial_equity": top["net_pnl_pct_initial_equity"],
            "matched_excess_pct_initial_equity": (
                top["excess_vs_matched_long_pct_initial_equity"]
            ),
        })
    regime_table = _markdown_table(
        pd.DataFrame.from_records(regime_records),
        {
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "regime": "Régimen con más operaciones",
            "closed_trades": "Operaciones",
            "net_pnl_pct_initial_equity": "P&L neto atribuido (%)",
            "matched_excess_pct_initial_equity": "Exceso vs largo emparejado (%)",
        },
    )
    directions = summary.loc[
        summary["dimension"].eq("direction")
        & summary["policy"].eq("ml_equal_weight")
    ].sort_values([*_CELL_COLUMNS, "dimension_value"])
    direction_table = _markdown_table(
        directions,
        {
            "fold_id": "Fold",
            "partition": "Partición",
            "horizon_days": "Horizonte (d)",
            "dimension_value": "Dirección de señales",
            "closed_trades": "Operaciones",
            "net_pnl_pct_initial_equity": "P&L neto atribuido (%)",
            "excess_vs_matched_long_pct_initial_equity": "Exceso vs largo emparejado (%)",
        },
    )

    return f"""# Diagnóstico de atribución V2

## Alcance e interpretación

Este diagnóstico descompone las operaciones simuladas por activo, escenario,
costos y motivo de omisión. Para cada operación cerrada compara además el retorno
neto de la política con un largo rolling en el **mismo activo, fecha de decisión,
horizonte y nocional realmente asignado**. Es una comparación descriptiva
emparejada a nivel de operación; no sustituye el bootstrap pareado por calendario
del informe principal ni constituye evidencia confirmatoria. En señales cortas,
el largo emparejado es una contrafactual direccional (mantener largo en la misma
entrada), no un baseline simétrico de estrategia corta.

Los aportes de P&L son aditivos como fracción del equity inicial y no equivalen al
retorno compuesto de la cartera. Solo se incluyen candidatos resueltos que
entraron y cerraron dentro del periodo evaluado; las omisiones por solapamiento o
capacidad se cuentan, pero no se les atribuye P&L. Las operaciones no resueltas
siguen excluidas y se reportan en el comparador principal. El test final 2025 no
se consultó.

## Política, costos y capacidad

{comparison}

## Concentración por activo

El principal activo y la cuota de los cinco activos con mayor P&L positivo por
celda permiten identificar concentración; una cuota alta no valida una política.
En `reserved_validation`, la cuota top 5 alcanza 100 % porque el universo reservado
contiene alrededor de cinco activos; no debe interpretarse por sí sola como una
concentración anómala.

{asset_table}

## Desglose por escenario

Se muestra el escenario con más operaciones cerradas en cada celda. El CSV
contiene el desglose de todos los escenarios y agrupa las observaciones OOD.

{regime_table}

## Aporte por dirección

Cuando un ensemble incluyó expertos con direcciones distintas en una misma
oportunidad, `direction_mix` las conserva como una etiqueta mixta. Esto ayuda a
distinguir selección de dirección de gestión/salida; no se usa para seleccionar
una nueva política.

{direction_table}

## Decisión

El desglose es exploratorio porque usa los mismos folds y activos reservados que
la evaluación anterior. No se optimizaron umbrales, no se seleccionaron
subgrupos como política y no se cambió ningún modelo. Cualquier hipótesis
derivada debe fijarse antes de probarse en una partición realmente no consultada.
{matched_finding} La tabla de dirección permite distinguir exposición direccional
de gestión de salida, pero no identifica causalidad ni tiene intervalos de
confianza por subgrupo. {cost_context} El estado `not_confirmed` y los criterios
previos de promoción permanecen vigentes.
"""


def save_v2_policy_attribution_summary(
    summary: pd.DataFrame,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"El resumen de atribución ya existe; use --overwrite tras verificar: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)


def save_v2_policy_attribution_report(
    summary: pd.DataFrame,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"El informe de atribución ya existe; use --overwrite tras verificar: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_v2_policy_attribution_report(summary), encoding="utf-8")
