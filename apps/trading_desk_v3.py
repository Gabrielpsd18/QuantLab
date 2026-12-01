"""Local research terminal. All clocks are UTC and all quotes come from the snapshot."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.experts import EXPERT_CLASSES
from src.evaluation.specialist_bankroll import DEFAULT_RISK_PCT, evaluate_specialist_bankroll
from apps import terminal_visuals as visual

ROOT = Path(__file__).resolve().parents[1]
TF = {
    "tactical":"1h", "swing_short":"4h", "swing_positional":"1d",
    "swing_3d":"3d", "swing_7d":"1w",
}
NAMES = {"TrendExpert":"Tendencia", "ReversalExpert":"Reversión", "BreakoutExpert":"Ruptura",
         "VolatilityExpert":"Volatilidad", "MomentumExpert":"Impulso"}
RULES = {
    "TrendExpert": ("ADX ≥ 22, distancia a SMA50 superior al 1 % y pendiente a favor.",
                    "Retroceso a menos de 3,5 % de SMA20 con MACD a favor.", "1,5 ATR (mín. 3 %)", "2,5 ATR (mín. 6 %)"),
    "ReversalExpert": ("RSI ≤ 33 o ≥ 67, o extremo en Bollinger o distancia a SMA20.",
                       "Regreso desde el extremo con confirmación estocástica.", "1,6 ATR (mín. 4 %)", "Distancia a SMA20 (mín. 4 %)"),
    "BreakoutExpert": ("Vigila compresión y los dos bordes del canal Donchian de 20 velas.",
                       "Precio a menos del 1,2 % del borde y volumen relativo ≥ 1,15.", "1,5 ATR (mín. 3,5 %)", "2,8 ATR (mín. 6 %)"),
    "VolatilityExpert": ("Compresión de Bollinger o expansión de volatilidad relativa.",
                         "Expansión tras compresión; sesgo direccional a más del 2 % de SMA20.", "1,5 ATR (mín. 4 %)", "3 ATR (mín. 8 %)"),
    "MomentumExpert": ("ROC de 10 y 5 velas en la misma dirección, por encima de 3 % y 1 % en magnitud.",
                       "Flujo comprador o vendedor confirmado por taker ratio u OBV.", "1,4 ATR (mín. 3 %)", "2,5 ATR (mín. 6 %)"),
}


def configuration():
    return pd.DataFrame([(NAMES[k], *v) for k,v in RULES.items()], columns=[
        "Especialista","Qué busca","Cuándo se activa","Distancia al stop","Distancia al objetivo"])


def feature_path(tf):
    return ROOT/f"data/features/crypto/features_{tf}.parquet"


def signal_board(symbol, tf, timestamp):
    # At 15m the desk shows the most recent completed tactical decision candle.
    interval = "1h" if tf == "15m" else tf
    cutoff = timestamp + pd.Timedelta(tf) - pd.Timedelta(interval)
    close = timestamp + pd.Timedelta(tf)
    spread_file = ROOT/"data/processed/v3_microstructure/spread_proxy.parquet"
    if spread_file.exists():
        spread = pd.read_parquet(spread_file, columns=["bid_ask_spread_bps"],
                                 filters=[("symbol","=",symbol),("available_at","=",close)])
        if not spread.empty:
            st.caption(f"Spread estimado al cierre · {spread.bid_ask_spread_bps.iloc[0]:.2f} pb "
                       "(proxy de rango de 15 min calibrado con bid/ask)")
    path = feature_path(interval)
    if not path.is_file():
        st.info(f"No hay indicadores cargados para {interval}; se muestra únicamente el gráfico de precios.")
        return
    frame = last_observation(str(path), path.stat().st_mtime_ns, symbol, cutoff)
    if frame.empty:
        st.info("No hay una vela de decisión cerrada para este momento.")
        return
    row = frame.iloc[0]
    st.markdown("#### Mesa de especialistas")
    st.caption(f"Decisión {interval} · {(row.date+pd.Timedelta(interval)):%d/%m %H:%M} UTC")
    rows = []
    for cls in EXPERT_CLASSES:
        expert = cls(version="V1")
        required = set(expert.get_confirmation_feature_names()) | {"atr_relative","dist_to_sma_20","close"}
        if row.reindex(list(required)).isna().any():
            rows.append({"Especialista":NAMES[expert.name],"Estado":"Datos insuficientes"})
            continue
        plan = expert.evaluate_playbook(row)
        side = {"largo":1,"corto":-1}.get(plan["direccion"],0)
        active = side and plan["estado"] != "inactivo"
        rows.append({"Especialista":NAMES[expert.name],"Estado":{"disparado":"Señal activa","setup":"En espera","inactivo":"Inactivo"}[plan["estado"]],
                     "Dirección":plan["direccion"].capitalize(), "Stop (USDT)":float(row.close)*(1-side*abs(plan["invalidacion"])) if active else None,
                     "Objetivo (USDT)":float(row.close)*(1+side*abs(plan["objetivo"])) if active else None,
                     "Lectura de la vela":" · ".join(plan["traza_reglas"])})
    visual.signal_list(rows)
    style = next(s for s, scale in TF.items() if scale == interval)
    assignment = ROOT/f"experiments/v3/representation/scenario_recheck/{style}/scenario_assignments_{style}.parquet"
    observations = pd.read_parquet(assignment,columns=["date","partition","primary_scenario","scenario_models_eligible"],
                                   filters=[("symbol","=",symbol)])
    observations["date"] = pd.to_datetime(observations.date,utc=True)
    training = json.loads((ROOT/"experiments/v3/representation/scenario_recheck/summary.json").read_text(encoding="utf8"))
    cutoff = pd.Timestamp(next(item["train_end"] for item in training["styles"] if item["style"] == style))
    known = observations[(observations.date <= row.date) & (observations.date > cutoff)].sort_values("date")
    regimes = pd.read_parquet(ROOT/"experiments/v3/representation/scenario_recheck/daily_regime.parquet")
    known_regimes = regimes.loc[pd.Timestamp("2023-01-01",tz="UTC"):row.date+pd.Timedelta(interval)]
    if not known_regimes.empty:
        state = int(known_regimes.regime.iloc[-1])
        st.caption(f"Régimen diario de BTC · {['Bajista','Neutro','Alcista'][state]}")
    if not known.empty:
        last = known.iloc[-1]
        label = "Estructura desconocida" if last.primary_scenario < 0 else f"Grupo {last.primary_scenario}"
        eligible = "Estabilidad suficiente" if last.scenario_models_eligible else "Estabilidad insuficiente"
        st.caption(f"Último escenario · {last.date:%d/%m/%Y %H:%M} UTC")
        st.markdown(f"**{label}** · {eligible} en la revisión retrospectiva")
    else:
        st.caption("Este contrato aún no tenía un escenario clasificado en la fecha seleccionada.")
    return pd.DataFrame(rows)


@st.cache_data(max_entries=64)
def last_observation(path, revision, symbol, cutoff):
    # The bounded time range enables Parquet predicate pushdown on large files.
    filters = [("symbol","=",symbol),("date","<=",cutoff),("date",">=",cutoff-pd.Timedelta(days=7))]
    return pd.read_parquet(path, filters=filters).sort_values("date").tail(1)


@st.cache_data(max_entries=12)
def performance_data(style, source, run, revision):
    path = ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet"
    keys = ["symbol","decision_date","direction","expert_name"]
    if source == "Prueba reservada 2025":
        votes = pd.read_parquet(path, columns=keys).drop_duplicates()
        f = pd.read_parquet(Path(run)/"forecasts.parquet",filters=[("style","=",style)])
        f["direction"] = f.sign.map({1:"largo",-1:"corto"})
        result_columns = keys+["entry_date","exit_date","net"]
        if "edge" in f.columns:
            result_columns.append("edge")
        frame = f.rename(columns={"date":"decision_date"}).merge(
            votes,on=keys[:3],validate="one_to_many"
        )[result_columns]
        return frame.dropna(subset=["entry_date","exit_date","net"])
    path = replay_path(style)
    df = pd.read_parquet(path,columns=keys+["entry_date","exit_date","net_return","outcome_status"])
    return df[df.outcome_status.isin(["resolved","liquidated"])].dropna(
        subset=["entry_date","net_return","exit_date"]
    ).rename(columns={"net_return":"net"})


def replay_path(style):
    return ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet"


@st.cache_data(max_entries=8, show_spinner="Recalculando las operaciones con el capital seleccionado...")
def specialist_bankroll_results(style, source, run, revision, symbol, initial_capital, risk_pct, only_positive_edge=False):
    frame = performance_data(style,source,run,revision)
    if only_positive_edge and "edge" in frame.columns:
        frame = frame[frame["edge"] > 0.0]
    if symbol != "Todas":
        frame = frame[frame.symbol==symbol]
    return {
        expert: evaluate_specialist_bankroll(trades, initial_capital, risk_pct=risk_pct)
        for expert,trades in frame.groupby("expert_name",sort=True)
    }


def outcome_proportions(frame):
    return frame.groupby("expert_name").net.agg(
        Ganó=lambda values: float((values > 0).mean()),
        Perdió=lambda values: float((values < 0).mean()),
        Empató=lambda values: float((values == 0).mean()),
    ).reindex(NAMES, fill_value=0.0)


def outcome_figure(proportions):
    figure = go.Figure()
    for column, label, color in [
        ("Ganó","Ganó",visual.TEAL),
        ("Perdió","Perdió",visual.RUST),
        ("Empató","Sin cambio","#87919D"),
    ]:
        figure.add_trace(go.Bar(
            name=label,
            x=proportions[column],
            y=proportions.index,
            orientation="h",
            marker_color=color,
            hovertemplate=f"%{{y}}<br>{label}: %{{x:.1%}}<extra></extra>",
        ))
    figure.update_layout(
        barmode="stack",
        height=360,
        margin=dict(l=12,r=12,t=10,b=10),
        legend=dict(orientation="h",yanchor="bottom",y=1.02,x=0),
        xaxis=dict(title="Proporción de señales",range=[0,1],tickformat=".0%"),
        yaxis_title=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def income_loss_totals(simulations):
    rows = {
        expert: {
            "Ingresos (USDT)": summary["gains"],
            "Pérdidas (USDT)": -summary["losses"],
        }
        for expert, (_, _, summary) in simulations.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index").reindex(
        index=NAMES,
        columns=["Ingresos (USDT)", "Pérdidas (USDT)"],
        fill_value=0.0,
    )


def income_loss_figure(amounts):
    figure = go.Figure()
    for column, label, color in [
        ("Ingresos (USDT)", "Ingresos", visual.TEAL),
        ("Pérdidas (USDT)", "Pérdidas", visual.RUST),
    ]:
        figure.add_trace(go.Bar(
            name=label,
            x=amounts[column],
            y=amounts.index,
            orientation="h",
            marker_color=color,
            hovertemplate=f"%{{y}}<br>{label}: %{{x:,.2f}} USDT<extra></extra>",
        ))
    figure.update_layout(
        barmode="relative",
        height=360,
        margin=dict(l=12,r=12,t=10,b=10),
        legend=dict(orientation="h",yanchor="bottom",y=1.02,x=0),
        xaxis=dict(title="Ingresos / pérdidas (USDT)",tickformat=",.0f",zeroline=True),
        yaxis_title=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def specialists_by_balance(simulations):
    return sorted(
        (name for name in NAMES if name in simulations),
        key=lambda name: simulations[name][2]["final_balance"],
        reverse=True,
    )


def probability_statistics(predictions):
    hgb = predictions[predictions.model == "HistGradientBoosting"]
    if hgb.empty:
        return None

    probabilities = pd.to_numeric(hgb.probability_win, errors="coerce").to_numpy(dtype=float)
    returns = pd.to_numeric(hgb.episode_return_R_net, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or not np.isfinite(returns).all():
        raise ValueError("Las predicciones OOF contienen probabilidades o resultados no finitos.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Las probabilidades OOF deben estar entre 0 y 1.")

    actual_win = returns > 0
    predicted_win = probabilities >= 0.5
    predicted_wins = int(predicted_win.sum())
    precision = (
        float((predicted_win & actual_win).sum() / predicted_wins) * 100
        if predicted_wins
        else None
    )
    return {
        "Prob. mínima (%)": float(probabilities.min() * 100),
        "Prob. promedio (%)": float(probabilities.mean() * 100),
        "Prob. máxima (%)": float(probabilities.max() * 100),
        "Acierto observado (%)": float(actual_win.mean() * 100),
        "MAE probabilístico (pp)": float(np.abs(probabilities - actual_win).mean() * 100),
        "Precisión ≥50% (%)": precision,
        "Exactitud ≥50% (%)": float((predicted_win == actual_win).mean() * 100),
        "Muestras": int(len(hgb)),
    }


@st.cache_data(max_entries=20)
def specialist_probability_summary(root, style, revision):
    directory = Path(root)/"experiments/v3/specialists/sequence_recheck"
    rows = []
    unavailable = []
    for expert, label in NAMES.items():
        path = directory/f"oof_predictions_{style}_{expert}.parquet"
        if not path.is_file():
            unavailable.append(label)
            continue
        predictions = pd.read_parquet(
            path,
            columns=["model","probability_win","episode_return_R_net"],
        )
        metrics = probability_statistics(predictions)
        if metrics is None:
            unavailable.append(label)
        else:
            rows.append({"Especialista":label,**metrics})
    return pd.DataFrame(rows), unavailable


def returns_panel(style, run):
    source = st.radio("Fuente de resultados",["Prueba reservada 2025","Replay causal · 25 contratos"],horizontal=True)
    path = ROOT/f"data/episodes/causal_v3/v3_episodes_{style}.parquet"
    if source.startswith("Replay"):
        path = replay_path(style)
    frame = performance_data(style,source,str(run),path.stat().st_mtime_ns)
    if frame.empty:
        st.info("No hay episodios con resultado para esta selección.")
        return
    st.caption("Prueba reservada: retorno de una vela tras comisión y deslizamiento, antes de financiación." if source.startswith("Prueba") else
               "Replay causal por eventos; los retornos incluyen comisiones, deslizamiento y financiación.")
    left,right = st.columns(2)
    symbols = sorted(frame.symbol.dropna().unique())
    symbol = left.selectbox("Moneda",["Todas",*symbols])
    if symbol != "Todas" and frame[frame.symbol==symbol].empty:
        st.info("No hay episodios con resultado para esta selección.")
        return
    positive_edge = right.toggle("Filtrar únicamente señales con ventaja estadística positiva (Edge > 0)", value=False)
    initial_capital = st.number_input(
        "Capital inicial asignado al especialista (USDT)",
        min_value=1.0,
        value=2_000.0,
        step=100.0,
    )
    risk_pct_pct = st.slider(
        "Fracción del capital libre por posición (%)",
        min_value=5,
        max_value=100,
        value=round(DEFAULT_RISK_PCT * 100),
        step=5,
        help=(
            "Porcentaje del saldo disponible que se arriesga en cada nueva señal. "
            "Con 33 % y 3 posiciones máximas el sistema puede comprometer hasta el 100 % "
            "del capital libre. Valores más bajos reducen el riesgo por operación."
        ),
    )
    risk_pct = risk_pct_pct / 100.0
    simulations = specialist_bankroll_results(
        style,source,str(run),path.stat().st_mtime_ns,symbol,initial_capital,risk_pct,positive_edge
    )
    outcome_frame = frame
    if positive_edge and "edge" in outcome_frame.columns:
        outcome_frame = outcome_frame[outcome_frame.edge > 0.0]
    if symbol != "Todas":
        outcome_frame = outcome_frame[outcome_frame.symbol == symbol]
    experts = specialists_by_balance(simulations)
    if not experts:
        st.info("No hay operaciones evaluables para esta selección.")
        return
    expert = right.selectbox(
        "Especialista",experts,format_func=NAMES.get
    )
    ledger,curve,summary = simulations[expert]
    visual.stat_strip([
        ("Capital inicial",f"{summary['initial_capital']:,.2f} USDT",""),
        ("Ganancias",f"{summary['gains']:,.2f} USDT","positive"),
        ("Pérdidas",f"{-summary['losses']:,.2f} USDT","negative"),
        ("Balance final",f"{summary['final_balance']:,.2f} USDT",
         "positive" if summary["final_balance"]>=summary["initial_capital"] else "negative"),
    ])
    st.caption(
        f"Cada especialista tiene una cuenta independiente y exposición 1x: en cada señal se asigna "
        f"el {risk_pct_pct} % del saldo disponible (máx. 3 posiciones simultáneas). "
        "No se repite un contrato abierto; para elegir entre más señales que cupos, la prueba reservada "
        "prioriza el edge y el replay usa el orden del contrato. El balance se actualiza al cierre; "
        "mayor capital implica posiciones más grandes y más retorno absoluto proporcional al capital."
    )
    if summary["stopped_out"]:
        st.warning("Evaluación detenida: el balance llegó a cero y no se abrieron más operaciones.")
    if summary["skipped_signals"]:
        st.caption(
            f"Se omitieron {summary['skipped_signals']:,} señales por el límite de posiciones "
            "simultáneas o por una posición abierta del mismo contrato."
        )

    st.subheader("Evolución del balance total")
    st.caption(f"{NAMES[expert]} · {summary['closed_trades']:,} operaciones cerradas")
    if not curve.empty:
        series = (curve.assign(day=curve.date.dt.floor("D"))
                  .groupby("day").balance.last()
                  .rename("Balance de la cuenta (USDT)"))
        st.line_chart(
            series,
            color=visual.TEAL if summary["final_balance"]>=summary["initial_capital"] else visual.RUST,
            height=240,
            y_label="USDT",
        )
    else:
        st.info("No hay operaciones cerradas para graficar.")

    edge_note = (
        " Edge > 0 está aplicado."
        if positive_edge and "edge" in frame.columns
        else " Edge > 0 no está disponible en Replay causal."
        if positive_edge
        else ""
    )
    st.subheader("Proporción de operaciones ganadoras y perdedoras")
    st.caption(
        "Porcentaje de señales de cada especialista cuyo retorno neto fue positivo o negativo; "
        "se basa en la fuente, moneda y filtros seleccionados, no en el tamaño del capital asignado."
        + edge_note
    )
    if outcome_frame.empty:
        st.info("No hay señales para calcular estas proporciones.")
    else:
        proportions = outcome_proportions(outcome_frame).rename(index=NAMES)
        st.plotly_chart(
            outcome_figure(proportions),
            width="stretch",
            config={"displaylogo":False},
        )

    st.subheader("Ingresos y pérdidas por especialista (USDT)")
    st.caption(
        f"Totales de la simulación actual con {initial_capital:,.2f} USDT de capital inicial "
        f"y {risk_pct_pct} % por posición; {edge_note.strip() or 'sin filtro Edge > 0'} "
        "Se incluyen las operaciones ejecutadas por cada cuenta independiente. "
        "Ingresos a la derecha y pérdidas a la izquierda; especialistas sin operaciones figuran en cero."
    )
    st.plotly_chart(
        income_loss_figure(income_loss_totals(simulations).rename(index=NAMES)),
        width="stretch",
        config={"displaylogo":False},
    )

    st.subheader("Probabilidad y precisión por especialista")
    st.caption(
        "Diagnóstico OOF del HistGradientBoosting por estilo (muestra no reservada anterior a 2025), "
        "independiente de la fuente y moneda seleccionadas arriba. MAE mide la diferencia absoluta "
        "entre la probabilidad estimada y el resultado real (positivo/negativo), en puntos porcentuales. "
        "Precisión y exactitud clasifican como acierto las probabilidades ≥50 %; la precisión queda "
        "sin dato si no hay pronósticos por encima de ese umbral."
    )
    probability_paths = [
        ROOT/"experiments/v3/specialists/sequence_recheck"/f"oof_predictions_{style}_{expert}.parquet"
        for expert in NAMES
    ]
    probability_revision = tuple(
        (str(file),file.stat().st_mtime_ns if file.is_file() else None)
        for file in probability_paths
    )
    probability_table, unavailable = specialist_probability_summary(
        str(ROOT),style,probability_revision
    )
    if probability_table.empty:
        st.info("No hay probabilidades OOF disponibles para este estilo.")
    else:
        st.dataframe(
            probability_table,
            hide_index=True,
            column_config={
                column:st.column_config.NumberColumn(format="%.1f%%")
                for column in [
                    "Prob. mínima (%)","Prob. promedio (%)","Prob. máxima (%)",
                    "Acierto observado (%)","Precisión ≥50% (%)","Exactitud ≥50% (%)",
                ]
            } | {
                "MAE probabilístico (pp)":st.column_config.NumberColumn(format="%.2f"),
                "Muestras":st.column_config.NumberColumn(format="%d"),
            },
        )
    if unavailable:
        st.info("Sin predicciones OOF para: " + ", ".join(unavailable))

    st.subheader("Últimas operaciones")
    if ledger.empty:
        st.info("No se cerraron operaciones durante la evaluación.")
    else:
        latest = ledger.tail(15).iloc[::-1].rename(columns={
            "symbol":"Contrato",
            "entry_date":"Entrada UTC",
            "exit_date":"Salida UTC",
            "direction":"Dirección",
            "capital_allocated":"Capital asignado (USDT)",
            "net":"Rendimiento neto (%)",
            "pnl":"Pérdida o ganancia (USDT)",
            "available_after":"Disponible tras cierre (USDT)",
        })
        columns = [
            "Contrato","Entrada UTC","Salida UTC","Dirección",
            "Capital asignado (USDT)","Rendimiento neto (%)",
            "Pérdida o ganancia (USDT)","Disponible tras cierre (USDT)",
        ]
        latest = latest[[column for column in columns if column in latest.columns]]
        latest["Rendimiento neto (%)"] *= 100
        st.dataframe(
            latest,
            hide_index=True,
            column_config={
                "Capital asignado (USDT)":st.column_config.NumberColumn(format="%.2f"),
                "Rendimiento neto (%)":st.column_config.NumberColumn(format="%.2f%%"),
                "Pérdida o ganancia (USDT)":st.column_config.NumberColumn(format="%.2f"),
                "Disponible tras cierre (USDT)":st.column_config.NumberColumn(format="%.2f"),
            },
        )


@st.cache_data(max_entries=6)
def scenario_profiles(style, assignment_file, feature_file, revisions):
    cols = ["date","symbol","primary_scenario"]
    groups = pd.read_parquet(assignment_file,columns=cols)
    groups["date"] = pd.to_datetime(groups.date,utc=True)
    indicators = pd.read_parquet(feature_file,columns=["date","symbol","dist_to_sma_50","atr_relative","rsi_14"],
                                 filters=[("date",">=",groups.date.min()),("date","<=",groups.date.max())])
    joined = groups.merge(indicators,on=["date","symbol"],how="left",validate="many_to_one")
    table = joined.groupby("primary_scenario").agg(Ventanas=("symbol","size"),Activos=("symbol","nunique"),
          RSI=("rsi_14","median"),ATR=("atr_relative","median"),Media=("dist_to_sma_50","median"))
    descriptions = []
    for idx,r in table.iterrows():
        if idx == -1:
            descriptions.append("Estructura desconocida. La ventana cae fuera de los grupos reconocidos.")
        elif pd.isna(r.Media):
            descriptions.append("Sin indicadores coincidentes para describir el grupo.")
        else:
            position = "encima" if r.Media >= 0 else "debajo"
            descriptions.append(f"Precio {abs(r.Media):.1%} por {position} de la SMA50; RSI {r.RSI:.0f} y rango ATR del {r.ATR:.1%} en la ventana mediana.")
    table["Perfil observado"] = descriptions
    table.index = ["Fuera de distribución" if x==-1 else f"Grupo {x}" for x in table.index]
    return table


def catalog(style):
    folder = ROOT/f"experiments/v3/representation/scenario_recheck/{style}"
    a = folder/f"scenario_assignments_{style}.parquet"
    f = feature_path(TF[style])
    table = scenario_profiles(style,a,f,(a.stat().st_mtime_ns,f.stat().st_mtime_ns))
    st.subheader("Catálogo de escenarios del autoencoder")
    st.caption("Cada perfil resume las velas asignadas a ese grupo en este estilo. Los números de grupo son propios de cada modelo.")
    st.table(table[["Perfil observado","Ventanas","Activos"]].rename_axis("Escenario"))
    st.bar_chart(table.Ventanas,height=190,color=visual.TEAL,y_label="Ventanas asignadas")

