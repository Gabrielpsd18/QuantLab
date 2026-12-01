"""Minimal Streamlit dashboard for the V2 policy evaluation report."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from apps import v2_stage6_panel


POLICY_LABELS = {
    "abstain": "Abstención",
    "ac_matrix": "Matriz A/C",
    "ml_equal_weight": "Expertos calibrados (peso igual)",
    "best_prior_expert": "Mejor experto previo",
    "playbook_rules": "Reglas disparadas",
    "random_playbook_expert": "Experto aleatorio",
    "buy_and_hold": "Long fijo por horizonte",
    "sma20_above_sma50": "SMA 20 > SMA 50",
}


def main() -> None:
    st.set_page_config(page_title="QuantLab V2 · Evaluación", layout="wide")
    st.title("QuantLab V2")
    page = st.sidebar.radio("Vista", ("Etapa 6 · Orquestador", "Evaluación de políticas"), key="v2_page")
    run, progress = v2_stage6_panel.select_run(PROJECT_ROOT)
    if page == "Etapa 6 · Orquestador":
        v2_stage6_panel.overview(run, progress)
        return
    if progress and progress["stages"].get("evaluation") != "complete":
        st.info("La evaluación aparecerá cuando termine la regeneración de esta ejecución.")
        return
    if not progress:
        st.warning("Evaluación histórica. Sus resultados se generaron antes de las correcciones.")
    report_dir = run / "reports" / "evaluation"
    report_path = report_dir / "v2_policy_comparison.csv"
    attribution_summary_path = report_dir / "v2_policy_attribution_summary.csv"
    exit_ablation_path = report_dir / "v2_exit_management_ablation.csv"
    portfolio_exit_ablation_path = report_dir / "v2_portfolio_exit_ablation.csv"
    st.header("Evaluación de políticas")
    st.caption(
        "Walk-forward F3/F4 · horizontes 7/14d · OOF y activos reservados · "
        "el test final 2025 permanece excluido."
    )
    st.info(
        "Tamaño nocional objetivo: 10% del equity por posición; exposición bruta de entrada: 100%. "
        "Tras pérdidas, posiciones abiertas pueden exceder el límite; el drawdown es realizado, "
        "no mark-to-market intratrade."
    )
    st.caption(
        "Los deltas frente a baselines muestran el retorno total observado; sus intervalos "
        "son del exceso diario medio anualizado por bloques de calendario."
    )

    if not report_path.is_file():
        st.warning("No se encontró la evaluación de esta ejecución.")
        return

    data = pd.read_csv(report_path)
    fold_options = sorted(data["fold_id"].dropna().unique())
    partition_options = sorted(data["partition"].dropna().unique())
    horizon_options = sorted(data["horizon_days"].dropna().astype(int).unique())
    policy_options = sorted(data["policy"].dropna().unique())
    filters = st.columns(4)
    selected_folds = filters[0].multiselect("Fold", fold_options, default=fold_options)
    selected_partitions = filters[1].multiselect(
        "Partición", partition_options, default=partition_options
    )
    selected_horizons = filters[2].multiselect(
        "Horizonte", horizon_options, default=horizon_options
    )
    selected_policies = filters[3].multiselect(
        "Política", policy_options, default=policy_options
    )
    shown = data.loc[
        data["fold_id"].isin(selected_folds)
        & data["partition"].isin(selected_partitions)
        & data["horizon_days"].astype(int).isin(selected_horizons)
        & data["policy"].isin(selected_policies)
    ].copy()
    shown["policy_label"] = shown["policy"].map(POLICY_LABELS).fillna(shown["policy"])

    primary = shown.loc[shown["policy"].eq("ml_equal_weight")]
    assessment = (
        primary["progression_assessment"].iloc[0]
        if not primary.empty else "Filtra para ver la política principal"
    )
    metric_cols = st.columns(4)
    metric_cols[0].metric("Estado para revisión confirmatoria", assessment)
    metric_cols[1].metric("Evaluaciones mostradas", len(shown))
    metric_cols[2].metric(
        "Máximo drawdown realizado",
        f"{shown['max_drawdown_closed_equity_pct'].min():.2f}%"
        if not shown.empty else "—",
    )
    metric_cols[3].metric(
        "Máxima exposición observada",
        f"{shown['max_gross_exposure_pct'].max():.1f}%"
        if not shown.empty else "—",
    )

    if not shown.empty:
        chart = px.bar(
            shown,
            x="policy_label",
            y="total_return_pct",
            color="partition",
            facet_col="horizon_days",
            facet_row="fold_id",
            barmode="group",
            title="Retorno total realizado por fold y partición",
            labels={
                "policy_label": "Política",
                "total_return_pct": "Retorno total (%)",
                "partition": "Partición",
                "horizon_days": "Horizonte",
                "fold_id": "Fold",
            },
        )
        st.plotly_chart(chart, width="stretch")
        st.dataframe(
            shown.drop(columns=["policy_label"]).sort_values(
                ["horizon_days", "fold_id", "partition", "policy"]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No hay filas para los filtros seleccionados.")

    with st.expander("Cómo leer esta evaluación"):
        st.markdown(
            """
            - **Reglas disparadas:** baseline sin filtro probabilístico; opera planes ejecutables.
            - **Mejor experto previo:** escoge por horizonte usando exclusivamente folds
              `validation` anteriores, con mínimo de 30 operaciones y 6 bloques temporales.
            - **Matriz A/C:** solo permite señales calibradas en celdas `factible`; si no
              existe evidencia, se abstiene.
            - **Long fijo por horizonte** y **SMA 20 > SMA 50:** baselines largos, entrada
              en apertura siguiente y salida al cierre del horizonte, con los costos
              registrados. El primero es un baseline rolling, no buy & hold clásico.
            - Una posición por activo/horizonte; el tamaño nocional y la exposición máxima
              son iguales entre políticas. Los resultados incluyen operaciones cerradas;
              no se estima la trayectoria mark-to-market intratrade.
            - La política de expertos con peso igual solo pasa a revisión confirmatoria si
              en F3/F4, activos vistos/reservados, tiene muestra suficiente y el límite
              inferior del exceso diario medio anualizado bootstrap supera ambos baselines.
              Esto no es aprobación para operar ni consume el test final.
            """
        )

    st.header("Atribución exploratoria")
    st.caption(
        "Desglose descriptivo por activo, escenario y costo; no es una prueba "
        "confirmatoria y usa folds ya consultados."
    )
    if not attribution_summary_path.is_file():
        st.info(
            "La atribución aún no se ha generado. Usa el botón de evaluación o "
            "ejecuta `python scripts\\evaluate_v2_policies.py`."
        )
        return

    attribution = pd.read_csv(attribution_summary_path)
    overall = attribution.loc[attribution["dimension"].eq("overall")]
    policies = [
        policy for policy in
        ("ml_equal_weight", "playbook_rules", "buy_and_hold")
        if policy in set(overall["policy"])
    ]
    if overall.empty or not policies:
        st.info("El archivo de atribución no contiene operaciones resumibles.")
        return

    attribution_filters = st.columns(4)
    attribution_fold = attribution_filters[0].selectbox(
        "Fold para atribución",
        sorted(overall["fold_id"].dropna().unique()),
        key="attribution_fold",
    )
    attribution_partition = attribution_filters[1].selectbox(
        "Partición para atribución",
        sorted(overall["partition"].dropna().unique()),
        key="attribution_partition",
    )
    attribution_horizon = attribution_filters[2].selectbox(
        "Horizonte para atribución",
        sorted(overall["horizon_days"].dropna().astype(int).unique()),
        key="attribution_horizon",
    )
    attribution_policy = attribution_filters[3].selectbox(
        "Política para atribución",
        policies,
        format_func=lambda value: POLICY_LABELS.get(value, value),
        key="attribution_policy",
    )
    cell = attribution.loc[
        attribution["fold_id"].eq(attribution_fold)
        & attribution["partition"].eq(attribution_partition)
        & attribution["horizon_days"].astype(int).eq(attribution_horizon)
        & attribution["policy"].eq(attribution_policy)
    ]
    cell_overall = cell.loc[cell["dimension"].eq("overall")]
    if cell_overall.empty:
        st.info("No hay atribución para la combinación seleccionada.")
        return
    totals = cell_overall.iloc[0]
    attribution_metrics = st.columns(5)
    attribution_metrics[0].metric("Operaciones cerradas", int(totals["closed_trades"]))
    attribution_metrics[1].metric(
        "Omitidas por solapamiento", int(totals["skipped_overlap"])
    )
    attribution_metrics[2].metric(
        "Omitidas por capacidad", int(totals["skipped_capacity"])
    )
    attribution_metrics[3].metric(
        "Arrastre de costos",
        f"{totals['cost_drag_pct_initial_equity']:.3f}% equity inicial",
    )
    attribution_metrics[4].metric(
        "Exceso vs largo emparejado",
        f"{totals['excess_vs_matched_long_pct_initial_equity']:.2f}% equity inicial",
    )

    asset_tab, regime_tab, direction_tab, cost_tab, exit_tab = st.tabs(
        ["Activos", "Escenarios", "Dirección", "Costos y capacidad", "Ablación de salida"]
    )
    asset_rows = cell.loc[cell["dimension"].eq("asset")].sort_values(
        "net_pnl_pct_initial_equity"
    )
    with asset_tab:
        if not asset_rows.empty:
            asset_chart_data = asset_rows.tail(10)
            asset_chart = px.bar(
                asset_chart_data,
                x="net_pnl_pct_initial_equity",
                y="dimension_value",
                orientation="h",
                color="positive_pnl_share_pct",
                title="Aporte neto por activo (equity inicial)",
                labels={
                    "net_pnl_pct_initial_equity": "P&L atribuido (%)",
                    "dimension_value": "Activo",
                    "positive_pnl_share_pct": "Cuota del P&L positivo (%)",
                },
            )
            st.plotly_chart(asset_chart, width="stretch")
            st.dataframe(asset_rows.sort_values(
                "net_pnl_pct_initial_equity", ascending=False
            ), width="stretch", hide_index=True)
        else:
            st.info("No hay operaciones cerradas por activo.")

    regime_rows = cell.loc[cell["dimension"].eq("regime")].sort_values(
        "net_pnl_pct_initial_equity"
    )
    with regime_tab:
        if not regime_rows.empty:
            st.dataframe(regime_rows, width="stretch", hide_index=True)
        else:
            st.info("No hay operaciones cerradas por escenario.")

    direction_rows = cell.loc[cell["dimension"].eq("direction")]
    with direction_tab:
        if not direction_rows.empty:
            st.dataframe(direction_rows, width="stretch", hide_index=True)
        else:
            st.info("No hay desglose direccional para esta combinación.")

    cost_rows = cell.loc[cell["dimension"].eq("cost_bps")]
    with cost_tab:
        st.dataframe(
            cost_rows if not cost_rows.empty else cell_overall,
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Las omisiones se cuentan por causa; P&L por operación usa notional "
            "asignado y no equivale al retorno compuesto."
        )

    with exit_tab:
        if not exit_ablation_path.is_file():
            st.info(
                "La ablación aún no se ha generado. Usa el botón de evaluación o "
                "ejecuta `python scripts\\evaluate_v2_policies.py`."
            )
        elif attribution_policy != "ml_equal_weight":
            st.info("La ablación actual se calcula para el ensemble de expertos calibrados.")
        else:
            exit_data = pd.read_csv(exit_ablation_path)
            exit_cell = exit_data.loc[
                exit_data["fold_id"].eq(attribution_fold)
                & exit_data["partition"].eq(attribution_partition)
                & exit_data["horizon_days"].astype(int).eq(attribution_horizon)
                & exit_data["dimension"].eq("overall")
            ]
            if exit_cell.empty:
                st.info("No hay operaciones emparejadas para esta combinación.")
            else:
                exit_row = exit_cell.iloc[0]
                ci_lower = exit_row["fixed_minus_actual_mean_return_ci_lower_pct"]
                ci_upper = exit_row["fixed_minus_actual_mean_return_ci_upper_pct"]
                ci_text = (
                    f"[{ci_lower:.2f}, {ci_upper:.2f}] pp"
                    if pd.notna(ci_lower) and pd.notna(ci_upper)
                    else "no calculable (mínimo 30 operaciones y 6 bloques)"
                )
                exit_metrics = st.columns(4)
                exit_metrics[0].metric(
                    "Retorno medio · plan actual",
                    f"{exit_row['actual_mean_net_return_pct']:.2f}%",
                )
                exit_metrics[1].metric(
                    "Retorno medio · horizonte fijo",
                    f"{exit_row['fixed_horizon_mean_net_return_pct']:.2f}%",
                )
                exit_metrics[2].metric(
                    "Fijo - actual",
                    f"{exit_row['fixed_minus_actual_mean_return_pct']:.2f} pp",
                    help=(
                        "Intervalo bootstrap por bloques de 30 días: "
                        f"{ci_text}"
                    ),
                )
                exit_metrics[3].metric(
                    "Cobertura",
                    f"{exit_row['counterfactual_coverage_pct']:.1f}%",
                )
                st.caption(
                    "Contrafactual por operación a las mismas entradas y notional; "
                    "no recalcula el solapamiento ni la curva de cartera. Es exploratorio."
                )
                exit_rows = exit_data.loc[
                    exit_data["fold_id"].eq(attribution_fold)
                    & exit_data["partition"].eq(attribution_partition)
                    & exit_data["horizon_days"].astype(int).eq(attribution_horizon)
                    & exit_data["dimension"].isin(("direction", "asset", "regime"))
                ]
                exit_dimension = st.selectbox(
                    "Desglose de ablación",
                    ["direction", "regime", "asset"],
                    format_func={
                        "direction": "Dirección",
                        "regime": "Escenario",
                        "asset": "Activo",
                    }.get,
                    key="exit_ablation_dimension",
                )
                shown_exit = exit_rows.loc[exit_rows["dimension"].eq(exit_dimension)]
                st.dataframe(shown_exit, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Ablación de salida a nivel de cartera")
        if not portfolio_exit_ablation_path.is_file():
            st.info(
                "La comparación de cartera aún no se ha generado. Usa el botón de "
                "evaluación para regenerar ambos replays."
            )
        else:
            portfolio_exit = pd.read_csv(portfolio_exit_ablation_path)
            portfolio_cell = portfolio_exit.loc[
                portfolio_exit["fold_id"].eq(attribution_fold)
                & portfolio_exit["partition"].eq(attribution_partition)
                & portfolio_exit["horizon_days"].astype(int).eq(attribution_horizon)
            ]
            if portfolio_cell.empty:
                st.info("No hay comparación de cartera para esta combinación.")
            else:
                portfolio_row = portfolio_cell.iloc[0]
                portfolio_metrics = st.columns(4)
                portfolio_metrics[0].metric(
                    "Retorno total · plan actual",
                    f"{portfolio_row['current_total_return_pct']:.2f}%",
                )
                portfolio_metrics[1].metric(
                    "Retorno total · horizonte fijo",
                    f"{portfolio_row['fixed_horizon_total_return_pct']:.2f}%",
                )
                portfolio_metrics[2].metric(
                    "Diferencia total · fijo - actual",
                    f"{portfolio_row['fixed_minus_current_total_return_pct']:.2f} pp",
                )
                ci_lower = portfolio_row[
                    "fixed_minus_current_mean_daily_excess_ci_lower_pct"
                ]
                ci_upper = portfolio_row[
                    "fixed_minus_current_mean_daily_excess_ci_upper_pct"
                ]
                interval_text = (
                    f"[{ci_lower:.2f}, {ci_upper:.2f}]%"
                    if pd.notna(ci_lower) and pd.notna(ci_upper)
                    else "no disponible"
                )
                portfolio_metrics[3].metric(
                    "Exceso diario anualizado",
                    f"{portfolio_row['fixed_minus_current_mean_daily_excess_ann_pct']:.2f}%",
                    help=f"IC bootstrap pareado por bloques de 30 días: {interval_text}",
                )
                comparison_rows = [
                    (
                        "Señales en universo común",
                        "common_window_signal_groups",
                        "common_window_signal_groups",
                    ),
                    (
                        "Señales excluidas del universo común",
                        "common_universe_excluded_count",
                        "common_universe_excluded_count",
                    ),
                    (
                        "Operaciones abiertas",
                        "current_trades_opened",
                        "fixed_horizon_trades_opened",
                    ),
                    (
                        "Omitidas por solapamiento",
                        "current_skipped_overlap",
                        "fixed_horizon_skipped_overlap",
                    ),
                    (
                        "Omitidas por capacidad",
                        "current_skipped_capacity",
                        "fixed_horizon_skipped_capacity",
                    ),
                    (
                        "Drawdown realizado (%)",
                        "current_max_drawdown_closed_equity_pct",
                        "fixed_horizon_max_drawdown_closed_equity_pct",
                    ),
                    (
                        "Exposición máxima (%)",
                        "current_max_gross_exposure_pct",
                        "fixed_horizon_max_gross_exposure_pct",
                    ),
                ]
                portfolio_table = [
                    {
                        "Métrica": metric[0],
                        "Plan actual": portfolio_row[metric[1]],
                        "Horizonte fijo": portfolio_row[metric[2]],
                    }
                    for metric in comparison_rows
                ]
                st.dataframe(
                    pd.DataFrame(portfolio_table),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "Ambas variantes usan el mismo universo de señales con salida original "
                    "resuelta y ventana completa de precios. Se recalculan solapamiento, "
                    "capacidad y equity por variante; el drawdown sigue siendo realizado, "
                    "no mark-to-market. Resultado exploratorio."
                )


if __name__ == "__main__":
    main()
