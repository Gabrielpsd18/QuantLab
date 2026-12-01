"""Asset analysis and historical return dashboard."""

from pathlib import Path
import pickle

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from apps.quantlab_pages import EXPERT_NAMES, _chart, _palette, _period_label
from apps.technique_guide import PLAYBOOKS, TECHNIQUES, playbook_label, registered_techniques
from src.evaluation.market_explorer import (
    available_folds, match_predictions, rank_predictions, read_assignments,
    read_predictions, scenario_path, summarize_returns,
)
from src.feature_engine.labels import HORIZON_WINDOWS


TERMS = {7: "7 días · corto", 14: "14 días", 30: "30 días", 90: "90 días · largo"}
STATES = {"disparado": "Señal activa", "setup": "En espera", "inactivo": "Sin señal"}
NO_SCENARIO = "Fuera de los escenarios conocidos"
MIN_OPERATIONS = 30


def _source(project: Path, run: Path, progress: dict | None) -> Path:
    if progress and all(progress["stages"].get(key) == "complete" for key in ("specialists", "scenarios")):
        st.caption("Resultados de la ejecución corregida seleccionada.")
        return run
    st.caption("Resultados históricos de referencia (2021–2024), anteriores a las correcciones del simulador." + (
        " Se muestran mientras termina el recálculo seleccionado." if progress else ""
    ))
    return project


@st.cache_data(show_spinner="Cargando predicciones guardadas…", max_entries=3)
def _predictions(path: Path, revision: int) -> pd.DataFrame:
    return read_predictions(path)


@st.cache_data(show_spinner=False, max_entries=12)
def _assignments(path: Path, fold: str, revision: int) -> pd.DataFrame:
    return read_assignments(path, fold)


def _data(root: Path, fold: str, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenarios = scenario_path(root, fold, horizon)
    oof = root / "data" / "episodes" / "v2_specialist_oof.csv"
    assignments = _assignments(scenarios, fold, scenarios.stat().st_mtime_ns)
    return assignments, match_predictions(_predictions(oof, oof.stat().st_mtime_ns), assignments, fold, horizon)


@st.cache_data(show_spinner=False, max_entries=24)
def _features(path: Path, revision: int) -> pd.DataFrame:
    columns = {"date", "close"}
    for technique in registered_techniques():
        columns.update(technique["outputs"])
    columns.add("dist_to_sma_20")
    return pd.read_csv(path, usecols=lambda name: name in columns, parse_dates=["date"]).sort_values("date")


@st.cache_resource(show_spinner=False, max_entries=20)
def _local_model(path: Path, revision: int):
    # Only checkpoints produced by the selected local rebuild reach this loader.
    with path.open("rb") as stream:
        return pickle.load(stream)


def _predict_local(run: Path, fold: str, horizon: int, features: Path, as_of: pd.Timestamp, costs: dict) -> pd.DataFrame:
    if not features.is_file():
        return pd.DataFrame()
    rows = pd.read_csv(features, usecols=lambda key: not key.startswith("fwd_"), parse_dates=["date"])
    at_date = rows.loc[rows["date"].eq(as_of)]
    if at_date.empty or bool(at_date.iloc[0].get("is_imputed_gap", False)):
        return pd.DataFrame()
    row = at_date.iloc[0].to_dict()
    output = []
    for expert in EXPERT_NAMES:
        path = run / "experiments" / "specialists" / fold / f"{expert}_{horizon}d.pkl"
        if not path.is_file():
            continue
        model = _local_model(path, path.stat().st_mtime_ns)
        if not all(pd.notna(row.get(key)) for key in model.get_confirmation_feature_names()):
            continue
        plan = model.evaluate_playbook(row)
        risk = abs(plan["invalidacion"])
        row["cost_in_r"] = 2 * sum(costs.values()) / (10_000 * risk) if risk else None
        pred = model.predict_instance(row)
        output.append({
            "expert": expert, "technique": expert.removesuffix("Expert").lower(),
            "playbook_state": pred["estado"], "direction": pred["direccion"],
            "p_exito": pred["p_exito"] if pred["p_exito_calibrado"] else None,
            "p_equilibrio": pred["p_equilibrio"], "date": as_of,
        })
    return pd.DataFrame(output)


def _indicator_plot(features: Path, technique: dict, start: pd.Timestamp, end: pd.Timestamp) -> None:
    if not features.is_file():
        st.info("Faltan los indicadores de esta moneda.")
        return
    frame = _features(features, features.stat().st_mtime_ns)
    frame = frame.loc[frame["date"].le(end)].tail(120)
    if frame.empty:
        return
    indicators = [
        key for key in technique["outputs"] if key in frame and frame[key].notna().any()
    ][:3]
    if technique["id"] == "moving_averages" and "dist_to_sma_20" in frame:
        frame = frame.assign(**{"Media de 20 días": frame["close"] / (1 + frame["dist_to_sma_20"])})
        indicators = ["Media de 20 días"] if frame["Media de 20 días"].notna().any() else []
    if not indicators:
        st.info("Esta técnica no tiene una serie disponible para el tramo elegido.")
        return
    colors = _palette()
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.08)
    figure.add_trace(go.Scatter(x=frame["date"], y=frame["close"], name="Cierre", line=dict(color=colors[3])), row=1, col=1)
    for i, key in enumerate(indicators):
        figure.add_trace(go.Scatter(
            x=frame["date"], y=frame[key].astype(float), name=key.replace("_", " "),
            line=dict(color=colors[i]), connectgaps=False,
        ), row=2, col=1)
    figure.add_vrect(x0=max(start, frame["date"].min()), x1=end + pd.Timedelta(hours=12),
                     fillcolor=colors[0], opacity=0.14, line_width=0)
    figure.update_yaxes(title_text="Precio", row=1, col=1)
    figure.update_yaxes(title_text="Indicador", row=2, col=1)
    figure.update_layout(legend=dict(orientation="h", y=-0.22))
    _chart(figure, 365, "Precio e indicador con el tramo del escenario resaltado")
    st.caption("El sombreado marca el tramo más reciente con el mismo escenario. La serie termina en la fecha analizada.")


def _scenario_start(history: pd.DataFrame) -> pd.Timestamp:
    dates = history["date"]
    segment_changed = (
        history["scenario_name"].ne(history["scenario_name"].shift())
        | history["primary_scenario"].ne(history["primary_scenario"].shift())
        | dates.diff().ne(pd.Timedelta(days=1))
    )
    return dates.loc[segment_changed].iloc[-1]


def _return_rows(rows: pd.DataFrame, *, by_scenario: bool = False) -> pd.DataFrame:
    summary = summarize_returns(rows, by_scenario=by_scenario)
    return summary.assign(
        specialist=summary["expert"].map(EXPERT_NAMES).fillna(summary["expert"]),
        strategy=summary["technique"].map(playbook_label),
    )


def _details(expert: str, features: Path, start: pd.Timestamp, end: pd.Timestamp, key: str) -> None:
    group = expert.removesuffix("Expert").lower()
    strategy, default = PLAYBOOKS[group]
    options = [item for item in registered_techniques() if item["expert"] == group]
    if not options:
        return
    selected = st.selectbox("Indicador en el gráfico", options,
                            index=next((i for i, t in enumerate(options) if t["id"] == default), 0),
                            format_func=lambda t: TECHNIQUES[t["id"]][0], key=f"indicator_{key}")
    st.write(f"**Estrategia evaluada:** {strategy}")
    st.write(TECHNIQUES[selected["id"]][1])
    _indicator_plot(features, selected, start, end)
    st.caption("El retorno se registra para la estrategia completa. Cada indicador puede verse por separado en el gráfico.")


def analyze_asset(project: Path, run: Path, progress: dict | None, symbol: str) -> None:
    st.subheader("Último escenario y especialistas")
    horizon = st.segmented_control(
        "Horizonte de predicción", list(TERMS), default=7, format_func=TERMS.get, key="analysis_horizon",
    ) or 7
    root = _source(project, run, progress)
    folds = available_folds(root, horizon)
    oof = root / "data" / "episodes" / "v2_specialist_oof.csv"
    if not folds or not oof.is_file():
        st.info("Todavía faltan las asignaciones de escenarios o las predicciones de esta ejecución.")
        return
    history = pd.DataFrame()
    for fold in reversed(folds):
        path = scenario_path(root, fold, horizon)
        assignments = _assignments(path, fold, path.stat().st_mtime_ns)
        history = assignments.loc[assignments["symbol"].eq(symbol)]
        if not history.empty:
            break
    if history.empty:
        st.info("Esta moneda no tiene escenarios evaluados en el periodo disponible.")
        return
    matched = match_predictions(_predictions(oof, oof.stat().st_mtime_ns), assignments, fold, horizon)
    latest = history.iloc[-1]
    as_of = latest["date"]
    start = _scenario_start(history)
    st.markdown(f"**{latest['scenario_name']}**")
    st.caption(f"Último escenario evaluado para este horizonte · {as_of:%d/%m/%Y} · Periodo {_period_label(fold)}")
    context = matched.loc[
        matched["primary_scenario"].eq(latest["primary_scenario"])
        & matched["scenario_name"].eq(latest["scenario_name"])
        & matched["episode_end_date"].lt(as_of)
    ]
    results = _return_rows(context)
    supported = results.loc[results["operations"].ge(MIN_OPERATIONS)]
    if latest["scenario_name"] != NO_SCENARIO and not supported.empty:
        best = supported.iloc[0]
        st.write(f"**Mejor resultado medio observado:** {best['specialist']} · {best['strategy']} · {best['mean']:+.2f} R por operación ({best['operations']} casos anteriores).")
    else:
        st.info(f"El escenario requiere al menos {MIN_OPERATIONS} operaciones anteriores de un especialista para mostrar su resultado como referencia.")

    features = project / "data" / "features" / "crypto" / f"{symbol}_features.csv"
    if features.is_file():
        prices = _features(features, features.stat().st_mtime_ns)
        shown = prices.loc[prices["date"].le(as_of)].tail(55)
        if not shown.empty:
            figure = go.Figure(go.Scatter(
                x=shown["date"], y=shown["close"], mode="lines", line=dict(color=_palette()[1]),
                hovertemplate="%{x|%d/%m/%Y}<br>%{y:,.6g} USDT<extra></extra>",
            ))
            figure.add_vrect(x0=max(start, shown["date"].min()), x1=as_of + pd.Timedelta(hours=12),
                             fillcolor=_palette()[0], opacity=0.18, line_width=0)
            figure.update_yaxes(title="USDT")
            _chart(figure, 202, "Precio con el tramo del último escenario resaltado")
    prediction_date = as_of
    local_ready = bool(progress and progress["stages"].get("specialists") == "complete")
    if local_ready:
        ranked = _predict_local(run, fold, horizon, features, as_of, progress["costs_bps_per_side"])
        st.caption("Predicciones calculadas con los modelos locales usando los precios de la fecha del escenario.")
    else:
        ranked = matched.loc[matched["symbol"].eq(symbol) & matched["date"].eq(as_of)]
    if not ranked.empty:
        ranked = rank_predictions(ranked)
    if (ranked.empty or not ranked["rank_probability"].notna().any()) and latest["scenario_name"] != NO_SCENARIO:
        earlier = matched
        local_oof = run / "data" / "episodes" / "v2_specialist_oof.csv"
        if local_ready and root != run and local_oof.is_file():
            earlier = match_predictions(
                _predictions(local_oof, local_oof.stat().st_mtime_ns), assignments, fold, horizon,
            )
        prior = rank_predictions(earlier.loc[
            earlier["symbol"].eq(symbol) & earlier["primary_scenario"].eq(latest["primary_scenario"])
            & earlier["scenario_name"].eq(latest["scenario_name"]) & earlier["date"].lt(as_of)
        ])
        recent = prior.loc[prior["rank_probability"].notna(), "date"].max()
        if pd.notna(recent):
            prediction_date = recent
            ranked = prior.loc[prior["date"].eq(recent)]
            st.info(f"El {as_of:%d/%m/%Y} no hubo señales activas con probabilidad calibrada. La lista muestra las últimas de este mismo escenario, del {recent:%d/%m/%Y}.")
    if not local_ready and prediction_date == as_of:
        st.caption("Predicciones guardadas para la fecha del escenario.")
    detail_start = _scenario_start(history.loc[history["date"].le(prediction_date)])
    if not ranked.empty:
        by_expert = ranked.drop_duplicates("expert").set_index("expert")
        order = list(by_expert.index) + [expert for expert in EXPERT_NAMES if expert not in by_expert.index]
    else:
        by_expert = pd.DataFrame()
        order = list(EXPERT_NAMES)
    st.caption("Orden por probabilidad calibrada de éxito entre señales activas. El éxito se refiere al resultado del plan del especialista.")
    for expert in order:
        row = by_expert.loc[expert] if expert in by_expert.index else None
        detail = STATES.get(row["playbook_state"], "Sin predicción") if row is not None else "Sin predicción"
        if row is not None and pd.notna(row["rank_probability"]):
            detail = f"{row['rank_probability']:.1%} · {row['direction']}"
        elif row is not None and row["playbook_state"] == "disparado":
            detail = "Señal sin probabilidad comparable"
        key = f"{symbol}_{horizon}_{expert}"
        panel = st.expander(f"{EXPERT_NAMES.get(expert, expert)} · {detail}", key=f"expert_{key}", on_change="rerun")
        if panel.open:
            with panel:
                if row is not None and pd.notna(row["p_equilibrio"]):
                    st.caption(f"Probabilidad de equilibrio del plan: {row['p_equilibrio']:.1%}.")
                expert_history = results.loc[results["expert"].eq(expert)]
                if not expert_history.empty:
                    prior = expert_history.iloc[0]
                    st.caption(f"En este escenario, antes de esta fecha: {prior['mean']:+.2f} R de media en {prior['operations']} operaciones.")
                _details(expert, features, detail_start, prediction_date, key)


def returns_dashboard(project: Path, run: Path, progress: dict | None) -> None:
    st.title("Ganancias y pérdidas")
    st.caption("Resultados históricos simulados por especialista, estrategia y escenario.")
    root = _source(project, run, progress)
    left, right = st.columns(2)
    horizon = left.selectbox("Horizonte", list(TERMS), format_func=TERMS.get, key="returns_horizon")
    folds = available_folds(root, horizon)
    if not folds or not (root / "data" / "episodes" / "v2_specialist_oof.csv").is_file():
        st.info("Los resultados aparecerán cuando estén disponibles los escenarios y predicciones.")
        return
    fold = right.selectbox("Periodo evaluado", folds, index=len(folds) - 1, format_func=_period_label)
    _, matched = _data(root, fold, horizon)
    contexts = sorted(matched["scenario_name"].dropna().unique())
    scenario = st.selectbox("Escenario", ["Todos los escenarios", *contexts], key="returns_scenario")
    a, b = st.columns(2)
    symbol = a.selectbox("Moneda", ["Todas", *sorted(matched["symbol"].unique())])
    direction = b.selectbox("Dirección de la operación", ["Ambas", "largo", "corto"], key="returns_direction")
    if scenario != "Todos los escenarios":
        matched = matched.loc[matched["scenario_name"].eq(scenario)]
    if symbol != "Todas":
        matched = matched.loc[matched["symbol"].eq(symbol)]
    if direction != "Ambas":
        matched = matched.loc[matched["direction"].eq(direction)]
    summary = _return_rows(matched)
    if summary.empty:
        st.info("No hubo operaciones cerradas para estos filtros.")
        return
    gain, loss, net = st.columns(3)
    gain.metric("Ganancias", f"{summary['gains'].sum():+.2f} R")
    loss.metric("Pérdidas", f"{summary['losses'].sum():+.2f} R")
    net.metric("Balance", f"{summary['net'].sum():+.2f} R")
    figure = go.Figure()
    palette = _palette()
    for column, label, color in (("gains", "Ganancias", palette[0]), ("losses", "Pérdidas", palette[3])):
        figure.add_bar(
            y=summary["specialist"], x=summary[column], name=label, orientation="h", marker_color=color,
            customdata=summary["strategy"],
            hovertemplate="%{y}<br>%{customdata}<br>%{x:+.2f} R<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(barmode="relative", legend=dict(orientation="h"), xaxis_title="Resultado en R")
    _chart(figure, 285, "Ganancias y pérdidas simuladas por especialista")
    columns = {
        "specialist": "Especialista", "strategy": "Estrategia", "operations": "Operaciones",
        "gains": "Ganancias (R)", "losses": "Pérdidas (R)", "net": "Balance (R)", "mean": "Promedio (R)",
    }
    st.dataframe(summary[list(columns)].rename(columns=columns).round(3), hide_index=True, width="stretch",
                 alt="Retorno de las estrategias en el escenario y periodo seleccionados")
    if scenario == "Todos los escenarios":
        with st.expander("Comparar los escenarios lado a lado"):
            by_scenario = _return_rows(matched, by_scenario=True).rename(columns={"scenario_name": "Escenario", **columns})
            st.dataframe(by_scenario[["Escenario", *columns.values()]].round(3),
                         hide_index=True, width="stretch", alt="Ganancias y pérdidas separadas por escenario y estrategia")
    st.caption("1 R equivale al riesgo previsto para una operación. Los resultados incluyen los costos simulados. La suma de episodios puede incluir posiciones que coincidieron en el tiempo.")
