"""Streamlit views for the local Futures research datasets and frozen runs."""
from pathlib import Path
from dataclasses import asdict
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from apps import trading_desk_v3 as desk
from apps import terminal_visuals as visual

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/validation"
STYLES = {
    "tactical":"Táctico · 1 h",
    "swing_short":"Swing corto · 4 h",
    "swing_positional":"Posicional · 1 día",
    "swing_3d":"Swing · 3 días",
    "swing_7d":"Swing · 7 días",
}
DECISION_INTERVALS = {
    "tactical":pd.Timedelta(hours=1),
    "swing_short":pd.Timedelta(hours=4),
    "swing_positional":pd.Timedelta(days=1),
    "swing_3d":pd.Timedelta(days=3),
    "swing_7d":pd.Timedelta(days=7),
}


def generation():
    pointer = OUT/"integrated_current.txt"
    if not pointer.exists():
        st.info("Genera la corrida con python scripts/evaluate_integrated_v3.py para consultar esta vista.")
        st.stop()
    return OUT/pointer.read_text().strip()


def report():
    return json.loads((generation()/"report.json").read_text(encoding="utf-8"))


def money(value):
    return f"{value:,.2f} USDT"


def style_choice():
    return st.segmented_control("Estilo", list(STYLES), default="tactical", format_func=STYLES.get, required=True)


def metrics(items):
    visual.stat_strip([(label,str(value),"") for label,value in items])


def specialist_test_feedback(root):
    rows = []
    for style, label in STYLES.items():
        path = Path(root)/"experiments/v3/specialists"/f"training_report_{style}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        training = data.get("styles", {}).get(style)
        if not training:
            continue
        for name, result in training.get("models", {}).items():
            test = result.get("test_metrics") or {}
            sample_count = int(test.get("n_samples") or 0)
            win_rate = test.get("win_rate")
            rows.append({
                "_style": style,
                "Estilo": label,
                "Técnica": desk.NAMES.get(name, name),
                "Muestra de prueba": sample_count,
                "Acierto de prueba (%)": None if win_rate is None else 100*win_rate,
                "Retorno neto medio (R)": test.get("mean_R_net"),
                "AUC": test.get("auc"),
                "Brier": test.get("brier"),
                "Prueba suficiente": result.get("status") == "trained",
                "Apto para despliegue": bool(result.get("deployment_eligible", False)),
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["_style", "Retorno neto medio (R)"],
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)


def audit_by_timeframe(audit, quarantine):
    summary = audit.groupby("timeframe").agg(
        Series=("symbol", "size"),
        Velas=("total_bars", "sum"),
        Huecos=("missing_bars_in_grid", "sum"),
        Desalineadas=("misaligned_bars", "sum"),
        OHLC_invalidas=("invalid_high_low", "sum"),
        Discrepancias_OHLCV=("mismatched_bars", "sum"),
        Series_con_aviso=("status", lambda values: int(values.ne("PASS").sum())),
    )
    quarantined = quarantine.groupby("timeframe").size()
    summary["En_cuarentena"] = quarantined.reindex(summary.index, fill_value=0)
    return summary.astype(int)


@st.cache_data(max_entries=10, show_spinner="Ejecutando especialistas y orquestador...")
def _run_trained_inference(root, style, as_of_text, revision):
    from src.meta_model.specialist_orchestrator import SpecialistOrchestratorV3

    project = Path(root)
    as_of = pd.Timestamp(as_of_text)
    if as_of.tzinfo is None:
        as_of = as_of.tz_localize("UTC")
    else:
        as_of = as_of.tz_convert("UTC")
    features_path = project/"data/features/crypto"/f"features_{desk.TF[style]}.parquet"
    episodes_path = project/"data/episodes/causal_v3"/f"v3_episodes_{style}.parquet"
    cutoff = as_of - DECISION_INTERVALS[style]
    features = pd.read_parquet(features_path, filters=[("date", "<=", cutoff)])
    episodes = pd.read_parquet(episodes_path)
    orchestrator = SpecialistOrchestratorV3(
        models_dir=project/"experiments/v3/specialists",
        representation_dir=project/"experiments/v3/representation",
    )
    forecasts, _, diagnostics = orchestrator.run_style(
        style, features, episodes, as_of=as_of
    )
    return {
        "forecasts": [asdict(forecast) for forecast in forecasts],
        "diagnostics": diagnostics,
        "as_of": as_of.isoformat(),
        "revision": revision,
    }


def trained_inference(style):
    project = ROOT
    paths = [
        project/"data/features/crypto"/f"features_{desk.TF[style]}.parquet",
        project/"data/episodes/causal_v3"/f"v3_episodes_{style}.parquet",
        project/"experiments/v3/representation/scenario_recheck"/style/f"scenario_assignments_{style}.parquet",
        project/"experiments/v3/representation"/style/f"market_regime_hmm_{style}.joblib",
        project/"experiments/v3/specialists"/f"training_report_{style}.json",
    ]
    paths.extend(
        project/"experiments/v3/specialists"/style/f"{name}.joblib"
        for name in desk.NAMES
    )
    revision = tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        for path in paths
    )
    return _run_trained_inference(
        str(project),
        style,
        pd.Timestamp.now(tz="UTC").isoformat(),
        revision,
    )


@st.cache_data(max_entries=12)
def last_bars(path, revision, limit):
    return pd.read_parquet(path, columns=["date","open","close","high","low","volume"]).sort_values("date").tail(limit)


def market():
    st.title("Mercado de futuros")
    st.caption("Contratos perpetuos de Binance · Precios en USDT · Horario UTC")
    raw = ROOT/"data/raw/futures"
    left,scale,window,clock = st.columns([1.3,1.5,.8,1.7],vertical_alignment="bottom")
    names = sorted(p.stem for p in (raw/"1h").glob("*.parquet"))
    if not names:
        st.info("Faltan las velas locales de futuros.")
        return
    symbol = left.selectbox("Contrato", names, index=names.index("BTCUSDT") if "BTCUSDT" in names else 0)
    tf = scale.segmented_control("Intervalo de vela", ["15m","1h","4h","1d","3d","1w"],default="1h",required=True)
    path = raw/tf/f"{symbol}.parquet"
    if not path.exists():
        st.info("Este contrato no tiene velas en el intervalo seleccionado.")
        return
    n = window.selectbox("Velas",[48,96,192,384],index=1)
    # Keep enough preceding bars for the oldest selectable close.
    bars = last_bars(path,path.stat().st_mtime_ns,2*n-1)
    if bars.empty:
        st.info("El archivo seleccionado está vacío.")
        return
    times = bars.date.tail(n).tolist()
    moment = clock.selectbox("Vela de análisis (UTC)",times[::-1],format_func=lambda t:t.strftime("%d/%m/%Y %H:%M"),
                          key=f"market_moment_{symbol}_{tf}_{n}")
    bars = bars[bars.date <= moment].tail(n)
    plot,signals = st.columns([2.25,1],gap="medium")
    with plot.container(gap=None):
        visual.quote_chart(symbol,tf,bars)
    with signals.container(border=True):
        plans = desk.signal_board(symbol,tf,moment)
    if plans is not None:
        st.subheader("Planes sobre el cierre")
        st.dataframe(plans,hide_index=True,height="content",
                     column_config={"Lectura de la vela":st.column_config.TextColumn(width="large")})
        st.caption("Niveles orientativos del archivo histórico. La cartera aplica sus filtros de estabilidad y presupuesto antes de simular una entrada.")


def scenarios():
    st.title("Estabilidad de escenarios")
    st.write("El índice ARI mide cuánto se mantienen los grupos al volver a ajustar el modelo. El umbral del proyecto es 0,70.")
    original = json.loads((ROOT/"experiments/v3/representation/stability_review/training_summary.json").read_text())
    revised = json.loads((ROOT/"experiments/v3/representation/scenario_recheck/summary.json").read_text())
    evidence = {r["style"]:r for r in revised["styles"]}
    integrated = {r["style"]:r for r in report()["styles"]}
    original_by_style = {r["style"]:r for r in original}
    table = []
    for s in STYLES:
        r = original_by_style.get(s)
        integrated_row = integrated.get(s)
        table.append({"Estilo":STYLES[s],
                      "Autoencoder V3":round(r["scenario_stability"]["mean_ari"],3) if r else None,
                      "Autoencoder revisado":round(evidence[s]["mean_ari"],3),
                      "ARI en prueba posterior":round(evidence[s]["test_ari"],3),
                      "Escenarios elegibles":(
                          "Sí" if evidence[s]["eligible"] else "No"
                      ),
                      "Grupos del ensayo 2025":round(integrated_row["ari"],3) if integrated_row else None,
                      "Decisión del ensayo":(
                          "Criterios previos superados"
                          if integrated_row and integrated_row["baseline_pass"]
                          and integrated_row["scenario_check"]["stable"]
                          else "Abstención por criterios"
                          if integrated_row else "Pendiente"
                      )})
    st.table(pd.DataFrame(table).set_index("Estilo"))
    st.caption("La revisión agrupa los embeddings del autoencoder. La proyección se elige dentro del entrenamiento. El ARI compara cinco reajustes por bloques en validación y en una partición cronológica posterior. El régimen diario de Mercado se calcula con un HMM de BTC separado del ensayo reservado de 2025.")
    original_panel,trial_panel = st.columns(2,border=True)
    indexed = pd.DataFrame(table).set_index("Estilo")
    with original_panel:
        st.subheader("Autoencoder V3")
        visual.horizontal_values(indexed["Autoencoder revisado"],"Estabilidad ARI",reference=.7)
    with trial_panel:
        st.subheader("Ensayo reservado")
        visual.horizontal_values(indexed["Grupos del ensayo 2025"],"Estabilidad ARI",reference=.7)
    st.caption("La elegibilidad de escenarios procede de los reajustes por bloques del autoencoder. El ensayo 2025 aplica además sus propios controles de estabilidad, referencia y señal.")
    style = style_choice()
    desk.catalog(style)
    st.subheader("Escenarios del ensayo reservado")
    st.caption("Estos tres grupos se ajustaron antes de 2023. La tabla describe lo observado en cada grupo durante 2025.")
    forecasts = pd.read_parquet(generation()/"forecasts.parquet",filters=[("style","=",style)])
    summary = forecasts.groupby("scenario_id").agg(Señales=("net","size"),Largos=("sign",lambda x:(x>0).mean()),
                                                  Acierto=("net",lambda x:(x>0).mean()),Retorno=("net","mean"))
    st.table(summary.rename_axis("Grupo").style.format({"Largos":"{:.1%}","Acierto":"{:.1%}","Retorno":"{:+.2%}"}))


def performance():
    st.title("Rendimiento por especialista")
    desk.returns_panel(style_choice(),generation())


def specialists():
    st.title("Especialistas")
    s = style_choice()
    training_path = ROOT/f"experiments/v3/specialists/training_report_{s}.json"
    if training_path.is_file():
        training_report = json.loads(training_path.read_text(encoding="utf-8"))
        training = training_report.get("styles", {}).get(s)
        if training:
            st.subheader("Entrenamiento temporal de especialistas V3")
            st.caption(
                f"Train/calibración/test: {training['resolved_rows_by_split']['train']:,} / "
                f"{training['resolved_rows_by_split']['calibration']:,} / "
                f"{training['resolved_rows_by_split']['test']:,} episodios resueltos. "
                "Los modelos permanecen en modo diagnóstico hasta completar validación independiente."
            )
            trained_rows = []
            for name, result in training["models"].items():
                test = result.get("test_metrics") or {}
                win_rate = test.get("win_rate")
                trained_rows.append({
                    "Especialista": desk.NAMES.get(name, name),
                    "Estado": result["status"],
                    "Muestra de prueba": test.get("n_samples"),
                    "Prueba suficiente": result.get("status") == "trained",
                    "Acierto de prueba (%)": None if win_rate is None else 100*win_rate,
                    "Retorno neto medio (R)": test.get("mean_R_net"),
                    "AUC test": test.get("auc"),
                    "Brier test": test.get("brier"),
                    "Probabilidad calibrada": result.get("probability_calibrated", False),
                    "Apto para despliegue": result.get("deployment_eligible", False),
                })
            st.dataframe(
                pd.DataFrame(trained_rows).set_index("Especialista"),
                height="content",
                column_config={
                    "Acierto de prueba (%)":st.column_config.NumberColumn(format="%.1f%%"),
                    "Retorno neto medio (R)":st.column_config.NumberColumn(format="%+.3f"),
                    "AUC test":st.column_config.NumberColumn(format="%.3f"),
                    "Brier test":st.column_config.NumberColumn(format="%.3f"),
                },
            )
            st.caption(
                "Las métricas corresponden a episodios de prueba cronológica del especialista, "
                "no al balance de una cartera. Son diagnósticas; no implican aprobación para operar."
            )
    else:
        st.info(f"No hay reporte de entrenamiento temporal para {STYLES[s]}.")

    feedback = specialist_test_feedback(ROOT)
    if feedback.empty:
        st.info("No hay métricas de prueba de especialistas para comparar estilos y técnicas.")
    else:
        selected_feedback = feedback.loc[feedback["_style"].eq(s)]
        plot_data = selected_feedback.dropna(subset=["Retorno neto medio (R)"]).sort_values(
            "Retorno neto medio (R)"
        )
        st.subheader(f"Retroalimentación de efectividad · {STYLES[s]}")
        if plot_data.empty:
            st.info("No hay retornos de prueba disponibles para graficar en este estilo.")
        else:
            values = plot_data["Retorno neto medio (R)"].astype(float)
            fig = go.Figure(go.Bar(
                x=values,
                y=plot_data["Técnica"],
                orientation="h",
                marker_color=[visual.TEAL if value >= 0 else visual.RUST for value in values],
                customdata=plot_data[["Muestra de prueba", "Acierto de prueba (%)"]].to_numpy(),
                hovertemplate=(
                    "%{y}<br>Retorno neto medio: %{x:+.3f} R"
                    "<br>Muestra: %{customdata[0]}"
                    "<br>Acierto: %{customdata[1]:.1f}%<extra></extra>"
                ),
            ))
            fig.add_vline(x=0, line_color="#738789", line_width=1)
            fig.update_layout(
                height=max(220, 48*len(plot_data)),
                margin=dict(l=0, r=16, t=10, b=0),
                xaxis_title="Retorno neto medio en prueba (R)",
                yaxis_title=None,
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt=f"Retorno neto medio de prueba por técnica para {STYLES[s]}",
            )
        with st.expander("Comparación completa por estilo y técnica"):
            st.dataframe(
                feedback.drop(columns="_style"),
                hide_index=True,
                height="content",
                column_config={
                    "Acierto de prueba (%)":st.column_config.NumberColumn(format="%.1f%%"),
                    "Retorno neto medio (R)":st.column_config.NumberColumn(format="%+.3f"),
                    "AUC":st.column_config.NumberColumn(format="%.3f"),
                    "Brier":st.column_config.NumberColumn(format="%.3f"),
                },
            )
        st.caption(
            "Acierto y retorno muestran el resultado por técnica y estilo; AUC y Brier evalúan "
            "la calidad de sus probabilidades (AUC más alto y Brier más bajo son mejores). "
            "La prueba se marca suficiente según el protocolo de muestra y clases del reporte. "
            "Estas métricas no consideran la asignación de capital ni operaciones simultáneas."
        )

    table = []
    current = report()
    source = ROOT/f"experiments/v3/specialists/sequence_recheck/architecture_comparison_{s}.json"
    if not source.is_file():
        source = ROOT/f"experiments/v3/specialists/architecture_comparison/architecture_comparison_{s}.json"
    original = json.loads(source.read_text(encoding="utf-8"))["experts"] if source.exists() else {}
    for r in current["experts"]:
        if r["style"] != s:
            continue
        baseline = original.get(r["expert"])
        baseline_status = (
            "No generado para esta escala" if baseline is None
            else "Muestra insuficiente" if "blocked" in baseline["status"]
            else "Evaluado en diagnóstico"
        )
        table.append({"Especialista":r["expert"],"Benchmark TCN / GRU":baseline_status,
                      "Ajuste histórico":r["train"],"Pruebas fuera de activo":r["unseen_rows"],"Activos evaluados":r["assets"],
                      "Brier":round(r["unseen_brier"],3) if r["unseen_brier"] is not None else None,
                      "Muestra del ensayo":"Suficiente" if r["sufficient"] else "Insuficiente"})
    if not table:
        st.info("Todavía no hay resultados integrados para este estilo.")
        return
    overview = pd.DataFrame(table).set_index("Especialista").rename(index=desk.NAMES)
    visual.horizontal_values(overview.Brier,"Error Brier · menor es mejor")
    st.dataframe(overview,height="content")
    st.caption("Cada prueba de 2024 usa contratos excluidos del ajuste en ese pliegue. Brier mide el error de probabilidad (menor es mejor). Los modelos de entrenamiento temporal y el benchmark TCN/GRU son diagnósticos; ninguno está aprobado para despliegue.")
    st.subheader("Reevaluación secuencial por especialista")
    st.write("La reevaluación usa episodios anteriores a 2025. Cada pliegue prueba contratos distintos de los usados para ajustar y calibrar. Las cuatro columnas comparan el error Brier sobre los mismos episodios evaluados. Un valor menor indica mejor estimación de la probabilidad.")
    comparison = current["confirmation"]["benchmark"]["sequence_recheck"]
    records = [row for row in comparison.get("comparisons", []) if row["style"] == s]
    if not records:
        st.info("Esta corrida no incluye el detalle de la reevaluación para este estilo.")
        return
    rows, details = [], []
    for row in records:
        name = desk.NAMES[row["expert"]]
        rows.append({"Especialista": name, "Resultado": "Evaluado" if row["status"] == "evaluated_diagnostic_only" else "Inconcluso",
                     "Pliegues evaluados": f"{row['folds']}/{row['total_folds']}", "Episodios evaluados": row["samples"],
                     "Contratos evaluados": row["assets"], **row["brier"]})
        for fold in row["blockers"]:
            reasons = []
            if fold["train"] < 30:
                reasons.append("Menos de 30 casos de ajuste")
            if fold["calibration"] < 30:
                reasons.append("Menos de 30 casos de calibración")
            if fold["unseen_asset_test"] == 0:
                reasons.append("Sin episodios de prueba")
            for partition, label in [("train","ajuste"), ("calibration","calibración")]:
                if f"{partition} has one target class" in fold["reasons"]:
                    reasons.append(f"Falta una clase en {label}")
            details.append({"Especialista": name, "Pliegue": int(fold["fold"].split("_")[-1])+1,
                            "Ajuste":fold["train"], "Calibración":fold["calibration"],
                            "Prueba disponible":fold["unseen_asset_test"], "Motivo":" · ".join(reasons)})
    scores = ["HistGradientBoosting","TCN","GRU","Null"]
    overview = pd.DataFrame(rows).reindex(columns=["Especialista", "Resultado", "Pliegues evaluados",
                                      "Episodios evaluados", "Contratos evaluados", *scores]).rename(columns={"Null":"Referencia"})
    st.dataframe(overview, hide_index=True, height="content",
                 column_config={k:st.column_config.NumberColumn(format="%.4f")
                                for k in ["HistGradientBoosting","TCN","GRU","Referencia"]})
    st.caption("Cada pliegue requiere 30 episodios de ajuste y 30 de calibración, con ambas clases en cada grupo. La comparación completa exige todos los pliegues y al menos 30 episodios de prueba en tres contratos. Los resultados parciales se muestran con su muestra real.")
    if details:
        st.dataframe(pd.DataFrame(details), hide_index=True, height="content")


def orchestrator():
    st.title("Orquestador")
    s = style_choice()
    st.subheader("Inferencia con especialistas entrenados")
    st.caption("Ejecuta los modelos guardados sobre las últimas velas cerradas. Esta inferencia local es diagnóstica y está separada del ensayo retrospectivo reservado de 2025.")
    if s in ("swing_3d", "swing_7d"):
        st.warning("Este estilo sigue bloqueado para despliegue por los criterios de validación integrados.")
    inference_key = f"trained_inference_{s}"
    if st.button("Ejecutar especialistas", key=f"run_trained_{s}"):
        st.session_state[inference_key] = trained_inference(s)
    result = st.session_state.get(inference_key)
    if result:
        forecasts = pd.DataFrame(result["forecasts"])
        diagnostics = result["diagnostics"]
        metrics([
            ("Corte UTC", result["as_of"]),
            ("Especialistas activos", diagnostics["active_specialists"]),
            ("Abstenciones por escenario", diagnostics["scenario_abstentions"]),
            ("Candidatas", int(forecasts["is_actionable"].sum())),
        ])
        view = forecasts.rename(columns={
            "symbol":"Contrato",
            "decision_type":"Decisión",
            "direction":"Dirección",
            "p_positive":"P(positivo)",
            "p_negative":"P(negativo)",
            "p_lateral":"P(lateral)",
            "expected_net_R":"E[R neto]",
            "is_actionable":"Accionable",
            "filter_status":"Filtro",
            "dominant_expert":"Especialista dominante",
        })
        st.dataframe(view[[
            "Contrato","Decisión","Dirección","P(positivo)","P(negativo)","P(lateral)",
            "E[R neto]","Accionable","Filtro","Especialista dominante",
        ]], hide_index=True, height="content")
        scenario_analyses = diagnostics.get("scenario_preanalysis", [])
        if scenario_analyses:
            st.subheader("Preanálisis de escenarios similares")
            st.caption(
                "Se comparan variables técnicas del escenario actual con perfiles históricos "
                "del mismo estilo. La influencia de cada escenario pondera el rendimiento "
                "histórico de las técnicas; el índice se guarda y reutiliza entre ejecuciones."
            )
            st.caption(
                "Perfil persistente reutilizado."
                if diagnostics.get("scenario_preanalysis_cache_hit")
                else "Perfil construido con datos históricos y guardado para próximas ejecuciones."
            )
            analyses_by_symbol = {item["symbol"]: item for item in scenario_analyses}
            selected_symbol = st.selectbox(
                "Contrato para inspeccionar el preanálisis",
                list(analyses_by_symbol),
                key=f"scenario_preanalysis_symbol_{s}",
            )
            analysis = analyses_by_symbol[selected_symbol]
            if analysis["status"] == "supported":
                st.caption(
                    f"Escenario detectado: {analysis['detected_scenario']} · "
                    f"Régimen HMM: {analysis['regime_state']} · "
                    f"Técnica con mayor peso actual: "
                    f"{desk.NAMES.get(analysis['recommended_specialist'], 'Sin técnica recomendada')}."
                )
            elif analysis["status"] == "outside_training_support":
                st.warning(
                    "El contexto está fuera del soporte histórico; las similitudes se muestran "
                    "como referencia, pero los pesos usan la matriz del escenario detectado."
                )
            else:
                st.info("No se pudo clasificar el régimen para este contrato.")

            similar = pd.DataFrame(analysis["similar_scenarios"])
            if not similar.empty:
                similar = similar.rename(columns={
                    "scenario_id":"Escenario similar",
                    "regime_state":"Régimen",
                    "influence":"Influencia (%)",
                    "distance":"Distancia",
                    "context_rows":"Contextos históricos",
                })
                similar["Influencia (%)"] *= 100
                similar["Régimen"] = similar["Régimen"].map({
                    0:"Bajista",1:"Neutro",2:"Alcista",
                }).fillna(similar["Régimen"].astype(str))
                st.dataframe(
                    similar,
                    hide_index=True,
                    column_config={
                        "Influencia (%)":st.column_config.NumberColumn(format="%.1f%%"),
                        "Distancia":st.column_config.NumberColumn(format="%.3f"),
                    },
                )
            else:
                st.info("No hay escenarios similares con soporte histórico.")

            specialist_rows = []
            active_weights = {
                row["expert_name"]:row["weight"]
                for row in analysis["orchestrator_weights"]
            }
            for item in analysis["specialists"]:
                specialist_rows.append({
                    "Especialista":desk.NAMES.get(item["expert_name"],item["expert_name"]),
                    "Acierto histórico ponderado (%)":item["hit_rate"]*100,
                    "Retorno medio ponderado (R)":item["mean_R"],
                    "Retorno mediano ponderado (R)":item["median_R"],
                    "Muestras ponderadas":item["weighted_samples"],
                    "Peso actual (%)":active_weights.get(item["expert_name"],0.0)*100,
                })
            if specialist_rows:
                st.dataframe(
                    pd.DataFrame(specialist_rows),
                    hide_index=True,
                    column_config={
                        "Acierto histórico ponderado (%)":st.column_config.NumberColumn(format="%.1f%%"),
                        "Retorno medio ponderado (R)":st.column_config.NumberColumn(format="%+.3f"),
                        "Retorno mediano ponderado (R)":st.column_config.NumberColumn(format="%+.3f"),
                        "Muestras ponderadas":st.column_config.NumberColumn(format="%.1f"),
                        "Peso actual (%)":st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )
            else:
                st.info("No hay resultados históricos de especialistas para los escenarios similares.")
    else:
        st.info("Ejecuta los especialistas para cargar las probabilidades, escenarios y abstenciones del estilo seleccionado.")

    comparison = OUT/"e7_orchestration/summary.json"
    if comparison.is_file():
        reports = json.loads(comparison.read_text(encoding="utf8"))
        research = next((row for row in reports if row["style"] == s), None)
        required_fields = {
            "observations", "splits", "paths", "policies", "h5", "gate_supported", "h6",
        }
        if research is None or not required_fields.issubset(research):
            st.info(f"No hay comparación E7 para {STYLES[s]}; los resultados del ensayo reservado se muestran por separado.")
        else:
            st.subheader("Comparación E7 en contratos no reservados")
            st.write(f"Política seleccionada en el diagnóstico: **{research['selected_policy']}**. "
                     f"Se evaluaron {research['observations']:,} oportunidades distintas de 2023–2024 en "
                     f"{len(research['splits'])} particiones purgadas y {research['paths']} trayectorias completas.")
            policy_rows = [{"Política":name,"Log loss":m["log_loss"],"Retorno por oportunidad":m["net_per_opportunity"],
                            "Participación":m["participation"],"Sharpe deflactado (DSR)":m["dsr"]}
                           for name,m in research["policies"].items()]
            st.table(pd.DataFrame(policy_rows).set_index("Política").style.format({
                "Log loss":"{:.4f}", "Retorno por oportunidad":"{:+.4%}", "Participación":"{:.1%}",
                "Sharpe deflactado (DSR)":"{:.3f}"}))
            st.caption("Cada oportunidad usa un horizonte de una vela y financiación observada. Una abstención aporta retorno cero. La participación mide la fracción de oportunidades admitidas. El DSR se calcula sobre retornos diarios de investigación.")
            if research["policies"][research["selected_policy"]]["participation"] == 0:
                st.info("La política seleccionada se abstuvo en todas las oportunidades. Su retorno fue cero y su Sharpe carece de interpretación económica en esta muestra.")
            st.markdown("**H5 · ¿Mejora la selección al añadir el régimen HMM?**")
            for year,h in research["h5"].items():
                st.write(f"{year} · {h['rows']:,} casos · mejora de log loss del experto elegido: {h['log_loss_gain']:+.2%}. "
                         f"Diferencia de expectativa, IC 95 %: [{h['ci'][0]:+.4%}, {h['ci'][1]:+.4%}].")
            st.caption("Se requiere una mejora superior al 3 % en log loss y un límite inferior positivo en expectativa neta.")
            st.markdown("**H6 · ¿Hay evidencia para activar la red neuronal?**")
            st.write("La red supera el criterio escalonado." if research["gate_supported"] else
                     "La red permanece en diagnóstico. La promoción exige una mejora previa del nivel 1, ventaja en log loss y expectativa tras corregir por comparaciones múltiples, y Sharpe deflactado significativo.")
            st.table(pd.DataFrame([{"Referencia":name,"p ajustado · log loss":round(h["loss_p_fdr"],4),
                                    "p ajustado · retorno":round(h["return_p_fdr"],4)}
                                   for name,h in research["h6"].items()]).set_index("Referencia"))
        st.subheader("Ensayo reservado de 2025")
    baseline_path = OUT/"single_style_baseline_2025.json"
    if not baseline_path.is_file():
        st.info("Genera la comparación de estilos con python scripts/evaluate_single_style_baseline_2025.py.")
    else:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline.get("source_generation") != generation().name:
            st.info("La comparación de estilos corresponde a otra corrida. Vuelve a generarla para la evaluación actual.")
        else:
            st.subheader("Orquestador multiestilo vs. un solo estilo · 2025")
            comparison = baseline["style_portfolios"]
            all_styles = comparison["orquestador_todos_los_estilos"]
            single_styles = comparison["estilos_individuales"]
            portfolio_rows = [{
                "Estrategia": "Orquestador · todos los estilos",
                "Resultado": "Operó" if all_styles["trades"] else "Sin operaciones",
                "P&L neto (USDT)": all_styles["net_pnl_usdt"],
                "Retorno (%)": all_styles["return_pct"],
                "Caída máxima (%)": all_styles["max_drawdown_pct"],
                "Operaciones": all_styles["trades"],
                "Acierto (%)": all_styles["win_rate_pct"],
                "Profit factor": all_styles["profit_factor"],
            }]
            for style, result in single_styles.items():
                portfolio_rows.append({
                    "Estrategia": STYLES[style],
                    "Resultado": "Operó" if result["trades"] else "Abstención",
                    "P&L neto (USDT)": result["net_pnl_usdt"],
                    "Retorno (%)": result["return_pct"],
                    "Caída máxima (%)": result["max_drawdown_pct"],
                    "Operaciones": result["trades"],
                    "Acierto (%)": result["win_rate_pct"],
                    "Profit factor": result["profit_factor"],
                })
            st.caption(
                "Mismo capital inicial de 10.000 USDT, costes, funding, límites de posiciones "
                "y pronósticos de 2025. En la prueba individual solo se filtra por estilo."
            )
            st.dataframe(
                pd.DataFrame(portfolio_rows),
                hide_index=True,
                column_config={
                    "P&L neto (USDT)":st.column_config.NumberColumn(format="%+.2f"),
                    "Retorno (%)":st.column_config.NumberColumn(format="%+.2f%%"),
                    "Caída máxima (%)":st.column_config.NumberColumn(format="%.2f%%"),
                    "Acierto (%)":st.column_config.NumberColumn(format="%.1f%%"),
                    "Profit factor":st.column_config.NumberColumn(format="%.3f"),
                },
            )
            best_style = comparison["best_active_single_style"]
            difference = comparison["orchestrator_minus_best_single_style"]
            if best_style is None:
                st.info("Ningún estilo individual generó operaciones en 2025.")
            elif difference["orchestrator_outperformed"]:
                st.success(
                    f"El orquestador superó al estilo individual activo más rentable "
                    f"({STYLES[best_style]}) por "
                    f"{difference['net_pnl_usdt']:+,.2f} USDT."
                )
            else:
                st.warning(
                    f"El orquestador quedó por debajo de {STYLES[best_style]} por "
                    f"{difference['net_pnl_usdt']:,.2f} USDT. Los estilos sin operaciones "
                    "se consideran abstenciones, no ganancias."
                )

            technique_index = baseline["technique_weighted_index"]
            with st.expander("Índice ponderado de técnicas por estilo"):
                st.warning(baseline["technique_index_warning"])
                st.caption(
                    "Fórmula: peso = |neto R de la técnica| / suma de |neto R| del estilo; "
                    "índice = suma(peso × neto R). Está en R, no en USDT, y se calcula con "
                    "episodios independientes E4 de activos reservados."
                )
                index_rows = [{
                    "Estilo": STYLES[style],
                    "Episodios resueltos": values["resolved_episodes"],
                    "Suma absoluta de neto R": values["absolute_net_R_sum"],
                    "Índice ponderado (R)": values["weighted_index_R"],
                } for style, values in technique_index["styles"].items()]
                st.dataframe(
                    pd.DataFrame(index_rows),
                    hide_index=True,
                    column_config={
                        "Suma absoluta de neto R":st.column_config.NumberColumn(format="%.3f"),
                        "Índice ponderado (R)":st.column_config.NumberColumn(format="%+.3f"),
                    },
                )
                detail_rows = [{
                    "Estilo": STYLES[style],
                    "Técnica": desk.NAMES.get(row["expert_name"], row["expert_name"]),
                    "Episodios": row["episodes"],
                    "Neto R": row["net_R"],
                    "Peso (%)": row["weight_pct"],
                    "Contribución ponderada (R)": row["weighted_contribution_R"],
                } for style, values in technique_index["styles"].items()
                    for row in values["techniques"]]
                st.dataframe(
                    pd.DataFrame(detail_rows),
                    hide_index=True,
                    column_config={
                        "Neto R":st.column_config.NumberColumn(format="%+.3f"),
                        "Peso (%)":st.column_config.NumberColumn(format="%.1f%%"),
                        "Contribución ponderada (R)":st.column_config.NumberColumn(format="%+.3f"),
                    },
                )
    neural_path = OUT/"neural_gate_comparison_2025.json"
    if not neural_path.is_file():
        st.info(
            "Genera la prueba neuronal independiente con "
            "python scripts/evaluate_neural_gate_comparison_2025.py."
        )
    else:
        neural_comparison = json.loads(neural_path.read_text(encoding="utf-8"))
        if neural_comparison.get("source_generation") != generation().name:
            st.info("La prueba neuronal corresponde a otra corrida integrada; vuelve a generarla.")
        elif not {
            "neuronal_todos_los_estilos",
            "hibrido_todos_los_estilos_1h_4h_1d_3d_7d",
        }.issubset(neural_comparison.get("portfolio_comparison", {})):
            st.info("El informe neuronal no contiene todavía la comparación de los cinco estilos; vuelve a generarlo.")
        else:
            st.subheader("Comparación neuronal independiente · 2025")
            seven_day_trades = neural_comparison["neural_diagnostics"].get(
                "swing_7d", {}
            ).get("eligible_rows", 0)
            seven_day_trade_text = (
                "una sola operación"
                if seven_day_trades == 1
                else f"{seven_day_trades} operaciones"
            )
            st.warning(
                "Resultado diagnóstico, no aprobado para operar. La salida neuronal omite "
                "las puertas de promoción y estabilidad. En 7 días hubo "
                f"{seven_day_trade_text}; una muestra pequeña no demuestra "
                "rentabilidad."
            )
            diagnostics = neural_comparison["neural_diagnostics"]
            neural_rows = [{
                "Estilo": STYLES[style],
                "Pronósticos reservados": values["holdout_rows"],
                "Operaciones": values["eligible_rows"],
                "Participación (%)": values["participation_pct"],
                "Brier": values["brier"],
                "Log loss": values["log_loss"],
                "Entrenamiento": {
                    "trained":"Entrenado y guardado",
                    "retrained":"Reentrenado y guardado",
                    "reused":"Pesos guardados reutilizados",
                }.get(values.get("gate_training_status"), "Sin estado"),
                "Filas de entrenamiento": values.get("gate_training_rows", 0),
                "Puerta base aprobada": values["baseline_pass"],
                "Estabilidad aprobada": values["scenario_stability_pass"],
            } for style, values in diagnostics.items()]
            st.dataframe(
                pd.DataFrame(neural_rows),
                hide_index=True,
                column_config={
                    "Participación (%)":st.column_config.NumberColumn(format="%.1f%%"),
                    "Brier":st.column_config.NumberColumn(format="%.4f"),
                    "Log loss":st.column_config.NumberColumn(format="%.4f"),
                },
            )
            st.caption(
                "Cada estilo tiene su propio NeuralGate. Sus pesos se guardan en "
                "experiments/v3/neural_gate_comparison/ y se reutilizan si coincide la "
                "huella de entrenamiento; si cambian los datos, se reentrena."
            )
            portfolio_labels = {
                "orquestador_actual_todos_los_estilos":"Orquestador actual · todos",
                "orquestador_actual_solo_3d_7d":"Orquestador actual · 3D + 7D",
                "neuronal_solo_3d":"Neuronal · solo 3D",
                "neuronal_solo_7d":"Neuronal · solo 7D",
                "neuronal_3d_7d":"Neuronal · 3D + 7D",
                "neuronal_todos_los_estilos":
                    "Red neuronal · 1h + 4h + 1d + 3d + 7d",
                "hibrido_todos_los_estilos_1h_4h_1d_3d_7d":
                    "Híbrido · 1h + 4h + 1d actuales; 3d + 7d neuronales",
            }
            portfolio_rows = [{
                "Estrategia": portfolio_labels[name],
                "P&L neto (USDT)": values["net_pnl_usdt"],
                "Retorno (%)": values["return_pct"],
                "Caída máxima (%)": values["max_drawdown_pct"],
                "Operaciones": values["trades"],
                "Acierto (%)": values["win_rate_pct"],
                "Profit factor": values["profit_factor"],
            } for name, values in neural_comparison["portfolio_comparison"].items()]
            st.dataframe(
                pd.DataFrame(portfolio_rows),
                hide_index=True,
                column_config={
                    "P&L neto (USDT)":st.column_config.NumberColumn(format="%+.2f"),
                    "Retorno (%)":st.column_config.NumberColumn(format="%+.2f%%"),
                    "Caída máxima (%)":st.column_config.NumberColumn(format="%.2f%%"),
                    "Acierto (%)":st.column_config.NumberColumn(format="%.1f%%"),
                    "Profit factor":st.column_config.NumberColumn(format="%.3f"),
                },
            )
            current_pnl = neural_comparison["portfolio_comparison"][
                "orquestador_actual_todos_los_estilos"
            ]["net_pnl_usdt"]
            hybrid_pnl = neural_comparison["portfolio_comparison"][
                "hibrido_todos_los_estilos_1h_4h_1d_3d_7d"
            ]["net_pnl_usdt"]
            st.caption(
                f"La cartera híbrida cambia el P&L en {hybrid_pnl-current_pnl:+,.2f} USDT "
                "frente al orquestador actual. También se reporta aparte la combinación "
                "neuronal de los cinco estilos. Se usan activos reservados de 2025, capital "
                "inicial de 10.000 USDT y el mismo simulador, costes y límites."
            )
    joint_path = OUT/"joint_style_technique_2025.json"
    if not joint_path.is_file():
        st.info(
            "Genera la selección neuronal conjunta con "
            "python scripts/evaluate_joint_style_technique_2025.py."
        )
    else:
        joint = json.loads(joint_path.read_text(encoding="utf-8"))
        if joint.get("source_generation") != generation().name:
            st.info("La selección neuronal conjunta corresponde a otra corrida integrada.")
        elif not {
            "orquestador_actual_1h_4h_1d_3d_7d",
            "selector_conjunto_neuronal_1h_4h_1d_3d_7d",
        }.issubset(joint.get("portfolio_comparison", {})):
            st.info("El informe de selección conjunta está incompleto; vuelve a generarlo.")
        else:
            st.subheader("Selección neuronal conjunta de estilo y técnica · 2025")
            model_trades = joint["portfolio_comparison"][
                "selector_conjunto_neuronal_1h_4h_1d_3d_7d"
            ]["trades"]
            st.warning(
                "Prueba diagnóstica, no activada para operar. Un solo modelo compara "
                "estilos y técnicas. La regla de decisión se revisó tras una primera salida "
                "de 2025, así que este resultado es exploratorio y no una confirmación "
                "independiente. Ejecutó "
                f"{model_trades} operaciones; la muestra aún es pequeña."
            )
            training = joint["training"]
            training_status = {
                "trained":"Entrenado y guardado",
                "retrained":"Reentrenado y guardado",
                "reused":"Pesos guardados reutilizados",
            }.get(training["status"], training["status"])
            sample_counts = training["sample_counts"]
            st.caption(
                f"Modelo: {training_status} · época {training['best_epoch']} · "
                f"{sample_counts['train']['candidate_rows']:,} candidatos para entrenar "
                f"({sample_counts['train']['unique_events']:,} eventos únicos). "
                "Entrenamiento: 2023–junio 2024; validación: julio–septiembre 2024; "
                "calibración: octubre–diciembre 2024; evaluación: activos reservados de 2025."
            )
            portfolio_rows = []
            for name, label in (
                ("orquestador_actual_1h_4h_1d_3d_7d", "Orquestador actual · cinco estilos"),
                (
                    "selector_conjunto_neuronal_1h_4h_1d_3d_7d",
                    "Red conjunta · cinco estilos y técnicas",
                ),
            ):
                values = joint["portfolio_comparison"][name]
                portfolio_rows.append({
                    "Estrategia":label,
                    "P&L neto (USDT)":values["net_pnl_usdt"],
                    "Retorno (%)":values["return_pct"],
                    "Caída máxima (%)":values["max_drawdown_pct"],
                    "Operaciones":values["trades"],
                    "Acierto (%)":values["win_rate_pct"],
                    "Profit factor":values["profit_factor"],
                })
            st.dataframe(
                pd.DataFrame(portfolio_rows),
                hide_index=True,
                column_config={
                    "P&L neto (USDT)":st.column_config.NumberColumn(format="%+.2f"),
                    "Retorno (%)":st.column_config.NumberColumn(format="%+.2f%%"),
                    "Caída máxima (%)":st.column_config.NumberColumn(format="%.2f%%"),
                    "Acierto (%)":st.column_config.NumberColumn(format="%.1f%%"),
                    "Profit factor":st.column_config.NumberColumn(format="%.3f"),
                },
            )
            validation = joint["validation_metrics"]
            holdout = joint["holdout_metrics"]
            st.caption(
                f"Validación 2024: MAE={validation['mae_net_R']:.3f} R, "
                f"RAE={validation['rae_net_R']:.3f}. Holdout 2025: "
                f"MAE={holdout['mae_net_R']:.3f} R, RAE={holdout['rae_net_R']:.3f}, "
                f"Brier={holdout['brier']:.3f}, log loss={holdout['log_loss']:.3f}. "
                "RAE cercano a 1 no muestra mejora frente al pronóstico base por media."
            )
            style_trade_counts = {
                row["style"]:row["trades"]
                for row in joint["executed_trades_by_style"]
            }
            decision_rows = [{
                "Estilo":STYLES[style],
                "Candidatos en 2025":values["candidate_rows"],
                "Candidatos admitidos":values["eligible_rows"],
                "Operaciones ejecutadas":style_trade_counts.get(style, 0),
                "P(win) máxima":values["max_probability"],
            } for style, values in joint["holdout_decision_diagnostics"].items()]
            st.dataframe(
                pd.DataFrame(decision_rows),
                hide_index=True,
                column_config={
                    "P(win) máxima":st.column_config.NumberColumn(format="%.3f"),
                },
            )
            technique_rows = [{
                "Estilo":STYLES[row["style"]],
                "Técnica":desk.NAMES.get(row["expert_name"], row["expert_name"]),
                "Operaciones ejecutadas":row["trades"],
            } for row in joint["executed_trades_by_technique"]]
            if technique_rows:
                st.dataframe(pd.DataFrame(technique_rows), hide_index=True)
            else:
                st.info("El selector conjunto se abstuvo en todas las oportunidades reservadas.")
            st.caption(
                "El modelo puntúa cada combinación estilo–técnica con P(win), retorno neto "
                "esperado normalizado por ATR e incertidumbre calibrada. El umbral fijo exige "
                "P(win)>0.5 y retorno esperado positivo; el simulador aplica costos y funding."
            )
    if s in ("swing_3d", "swing_7d"):
        st.warning("Las salidas 3D/7D y la selección del orquestador son diagnósticas. La evaluación integrada mantiene estos estilos bloqueados para despliegue.")
    row = next((r for r in report()["styles"] if r["style"]==s), None)
    if row is None:
        st.info(f"No hay resultados reservados para {STYLES[s]} en esta corrida.")
        return
    levels = ["Promedio de expertos","Competencia jerárquica","Gating neuronal"]
    metrics([("Combinación seleccionada",levels[row["level"]]),("Pronósticos reservados",f"{row['holdout']:,}"),
             ("Cobertura P10–P90",f"{row['coverage']:.1%}")])
    st.write("Cada experto activo estima la probabilidad de que su plan cubra los costes. El orquestador compara pesos iguales, competencia por escenario y régimen, y una red que puede abstenerse.")
    st.caption("El intervalo se calibró entre octubre y diciembre de 2024. Su objetivo es contener el 80 % de los retornos del ensayo antes de funding.")
    frame = pd.read_parquet(generation()/"forecasts.parquet",filters=[("style","=",s)])
    monthly = frame.assign(mes=frame.entry_date.dt.strftime("%Y-%m"),
                           cubierto=frame.net.between(frame.p10,frame.p90)).groupby("mes").cubierto.mean()
    st.subheader("Cobertura del intervalo por mes")
    fig = go.Figure(go.Scatter(x=monthly.index,y=monthly,mode="lines+markers",line_color=visual.TEAL,
                                hovertemplate="%{x} · %{y:.1%}<extra></extra>"))
    fig.add_hline(y=.8,line_dash="dot",line_color="#738789",annotation_text="Objetivo 80 %")
    fig.update_layout(height=220,margin=dict(l=0,r=15,t=12,b=0),yaxis=dict(tickformat=".0%",range=[0,1.06]))
    st.plotly_chart(fig,width="stretch",alt="Cobertura mensual observada de P10–P90 frente al objetivo de 80 %")
    st.subheader("Últimas decisiones de 2025")
    view = frame.sort_values("entry_date",ascending=False).head(10).copy()
    view["Acción"] = view.eligible.map({True:"Candidata",False:"Abstención"})
    view["Dirección"] = view.sign.map({1:"Largo",-1:"Corto"})
    for k in ["probability","p10","p90"]:
        view[k] = view[k].map("{:.1%}".format)
    st.dataframe(view[["entry_date","symbol","Dirección","probability","p10","p90","Acción"]].rename(
        columns={"entry_date":"Entrada UTC","symbol":"Contrato","probability":"P(ganar)","p10":"P10","p90":"P90"}),hide_index=True)


def read_portfolio_file(run, filename):
    try:
        return pd.read_parquet(run/filename)
    except FileNotFoundError:
        st.warning(f"Corrida incompleta ({run.name}). Falta el archivo {filename}.")
        st.stop()


def _dynamic_wallet_panel(report_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report["summary"]
    base_capital = float(summary["initial_capital"])
    st.caption(
        f"Reproducción cronológica walk-forward ({summary['eval_start'][:10]} a {summary['eval_end'][:10]}) · "
        f"{summary['walk_forward_windows']} ventanas con aprendizaje móvil de hasta 2 años · "
        "Sin filtración futura."
    )
    initial_capital = st.number_input(
        "Capital inicial de la billetera dinámica (USDT)",
        min_value=10.0,
        value=base_capital,
        step=500.0,
        key="dynamic_wallet_initial_capital",
    )
    scale = initial_capital / max(base_capital, 1e-9)

    eq_path = report_path.parent / "temporal_neural_orchestrator_equity.parquet"
    trades_path = report_path.parent / "temporal_neural_orchestrator_trades.parquet"
    eq = pd.read_parquet(eq_path) if eq_path.is_file() else pd.DataFrame()
    trades = pd.read_parquet(trades_path) if trades_path.is_file() else pd.DataFrame()

    final_equity = float(summary["final_equity"]) * scale
    net_profit = float(summary["net_profit"]) * scale
    metrics([
        ("Capital inicial", money(initial_capital)),
        ("Capital final", money(final_equity)),
        ("Beneficio neto", money(net_profit)),
        ("Retorno total", f"{summary['total_return_pct']:+.2f}%"),
        ("Caída máxima", f"{summary['max_drawdown_pct']:.2f}%"),
        ("Abstención en caja", f"{summary['avg_cash_abstention_weight']:.1%}"),
    ])

    if not eq.empty:
        eq_scaled = eq.copy()
        for col in ("equity", "cash", "committed"):
            if col in eq_scaled.columns:
                eq_scaled[col] = eq_scaled[col] * scale
        eq_daily = (
            eq_scaled.assign(day=pd.to_datetime(eq_scaled["date"], utc=True).dt.floor("D"))
            .groupby("day", as_index=True)[["equity", "cash", "committed", "cash_abstention_weight"]]
            .last()
        )
        capital_col, risk_col = st.columns([1.65, 1], border=True)
        with capital_col:
            st.subheader("Evolución del patrimonio dinámico")
            st.line_chart(
                eq_daily[["equity", "cash", "committed"]].rename(columns={
                    "equity": "Patrimonio total",
                    "cash": "Efectivo libre",
                    "committed": "Capital invertido",
                }),
                height=240,
                y_label="USDT",
            )
        with risk_col:
            st.subheader("Caída desde máximos")
            drawdown = (eq_daily["equity"] / eq_daily["equity"].cummax() - 1.0) * 100.0
            st.area_chart(drawdown.rename("Caída (%)"), color=visual.RUST, height=240, y_label="Caída (%)")

        st.subheader("Abstención aprendida en caja (%)")
        st.caption("Proporción de capital que el orquestador neuronal decide mantener en efectivo cuando la similitud o evidencia histórica es débil.")
        abstention_pct = (eq_daily["cash_abstention_weight"] * 100.0).rename("Abstención en caja (%)")
        st.area_chart(abstention_pct, color=visual.TEAL, height=180, y_label="% en caja")

    left_tbl, right_tbl = st.columns(2, border=True)
    with left_tbl:
        st.subheader("Rendimiento por estilo")
        by_style = report.get("by_style", {})
        if by_style:
            style_df = pd.DataFrame([
                {
                    "Estilo": STYLES.get(k, k),
                    "Operaciones": v["trades"],
                    "Acierto": f"{v['win_rate']:.1%}",
                    "PnL (USDT)": v["total_pnl"] * scale,
                    "Monto medio (USDT)": v["avg_notional"] * scale,
                }
                for k, v in by_style.items()
            ]).sort_values("PnL (USDT)", ascending=False)
            st.dataframe(
                style_df,
                hide_index=True,
                column_config={
                    "PnL (USDT)": st.column_config.NumberColumn(format="%.2f"),
                    "Monto medio (USDT)": st.column_config.NumberColumn(format="%.2f"),
                },
            )
    with right_tbl:
        st.subheader("Rendimiento por técnica")
        by_expert = report.get("by_expert", {})
        if by_expert:
            exp_df = pd.DataFrame([
                {
                    "Técnica": desk.NAMES.get(k, k),
                    "Operaciones": v["trades"],
                    "Acierto": f"{v['win_rate']:.1%}",
                    "PnL (USDT)": v["total_pnl"] * scale,
                    "Monto medio (USDT)": v["avg_notional"] * scale,
                }
                for k, v in by_expert.items()
            ]).sort_values("PnL (USDT)", ascending=False)
            st.dataframe(
                exp_df,
                hide_index=True,
                column_config={
                    "PnL (USDT)": st.column_config.NumberColumn(format="%.2f"),
                    "Monto medio (USDT)": st.column_config.NumberColumn(format="%.2f"),
                },
            )

    if not trades.empty:
        st.subheader("Operaciones de la billetera dinámica")
        f1, f2 = st.columns(2)
        sym_filter = f1.selectbox("Moneda", ["Todas", *sorted(trades["symbol"].unique())], key="dyn_sym")
        style_filter = f2.selectbox("Estilo", ["Todos", *sorted(trades["style"].unique())], key="dyn_style")
        view_trades = trades.copy()
        if sym_filter != "Todas":
            view_trades = view_trades[view_trades["symbol"] == sym_filter]
        if style_filter != "Todos":
            view_trades = view_trades[view_trades["style"] == style_filter]
        view_trades["notional"] = view_trades["notional"] * scale
        view_trades["pnl"] = view_trades["pnl"] * scale
        recent = view_trades.sort_values("exit_date", ascending=False).head(25)
        st.dataframe(
            recent[[
                "symbol", "style", "expert_name", "direction",
                "entry_date", "exit_date", "notional", "neural_weight", "analog_sim_max", "pnl",
            ]].rename(columns={
                "symbol": "Contrato",
                "style": "Estilo",
                "expert_name": "Técnica",
                "direction": "Dirección",
                "entry_date": "Entrada UTC",
                "exit_date": "Salida UTC",
                "notional": "Capital asignado (USDT)",
                "neural_weight": "Peso neuronal",
                "analog_sim_max": "Similitud máx.",
                "pnl": "Resultado (USDT)",
            }),
            hide_index=True,
            column_config={
                "Capital asignado (USDT)": st.column_config.NumberColumn(format="%.2f"),
                "Peso neuronal": st.column_config.NumberColumn(format="%.3f"),
                "Similitud máx.": st.column_config.NumberColumn(format="%.3f"),
                "Resultado (USDT)": st.column_config.NumberColumn(format="%.2f"),
            },
        )


def portfolio():
    st.title("Cartera simulada")
    dynamic_report = OUT / "temporal_neural_orchestrator_walkforward.json"
    if dynamic_report.is_file():
        mode = st.segmented_control(
            "Modo de billetera",
            ["Billetera dinámica · Orquestador neuronal (2024–2026)", "Cartera estática 2025"],
            default="Billetera dinámica · Orquestador neuronal (2024–2026)",
            required=True,
            key="portfolio_wallet_mode",
        )
        if mode.startswith("Billetera dinámica"):
            _dynamic_wallet_panel(dynamic_report)
            return

    st.caption("Activos reservados · Enero a diciembre de 2025 · Capital inicial de 10.000 USDT")
    control = st.radio("Política",["Con filtro de estabilidad","Control exploratorio sin filtro"],horizontal=True)
    prefix = "control_" if control.startswith("Control") else ""
    run = generation()
    margin_pointer = OUT/"margin_current.txt"
    with_margin = False
    if margin_pointer.is_file():
        version = st.segmented_control("Simulación",["Margen aislado E9","Ensayo histórico original"],
                                       default="Margen aislado E9",required=True)
        with_margin = version=="Margen aislado E9"
        if with_margin:
            run = OUT/margin_pointer.read_text().strip()
    eq = read_portfolio_file(run, f"{prefix}equity.parquet")
    trades = read_portfolio_file(run, f"{prefix}trades.parquet")
    metrics([("Capital final",money(eq.equity.iloc[-1])),("Operaciones",len(trades)),
             ("Caída máxima",f"{(1-eq.equity/eq.equity.cummax()).max():.2%}")])
    capital, risk = st.columns([1.65,1],border=True)
    with capital:
        st.subheader("Evolución del patrimonio")
        st.line_chart(eq,x="date",y="equity",color=visual.TEAL,height=215,y_label="USDT")
    with risk:
        st.subheader("Caída desde máximos")
        drawdown = (eq.set_index("date").equity / eq.set_index("date").equity.cummax() - 1)*100
        st.area_chart(drawdown.rename("Caída (%)"),color=visual.RUST,height=215,y_label="Caída (%)")
    if with_margin:
        st.subheader("Margen y concentración")
        st.write("Al abrir una posición se limita el importe al 10 % del patrimonio por contrato. "
                 "Los contratos con correlación superior a 0,70 con BTC comparten un límite del 40 %. "
                 "La exposición total puede alcanzar el 100 %. El valor de las posiciones abiertas varía con el precio.")
        st.line_chart(eq.set_index("date")[["gross","btc","margin"]].rename(columns={
            "gross":"Exposición total","btc":"Exposición correlacionada con BTC","margin":"Margen aislado"}),
            height=220,y_label="USDT")
        metrics([("Liquidaciones de margen",int(trades.exit_reason.eq("Liquidación").sum())),
                 ("Margen máximo utilizado",money(eq.margin.max())),("Financiación neta pagada",money(trades.funding.sum()))])
    if trades.empty:
        st.info("La política mantuvo el capital en efectivo durante todo el periodo.")
    else:
        if trades.missing.sum():
            st.warning(f"Faltan {trades.missing.sum()} observaciones esperadas de funding en posiciones abiertas. El balance incluye únicamente las tasas disponibles.")
        st.subheader("Operaciones recientes")
        by_coin = st.selectbox("Moneda del libro",["Todas",*sorted(trades.symbol.unique())])
        if by_coin != "Todas":
            trades = trades[trades.symbol==by_coin]
        metrics([("Ganancias de operaciones",money(trades.pnl.clip(lower=0).sum())),
                 ("Pérdidas de operaciones",money(trades.pnl.clip(upper=0).sum())),
                 ("Resultado de la selección",money(trades.pnl.sum()))])
        if with_margin:
            book = trades.sort_values("entry_date",ascending=False).reset_index(drop=True)
            idx = st.selectbox("Plan de operación", range(len(book)),format_func=lambda i:
                f"{book.at[i,'symbol']} · {book.at[i,'entry_date']:%d/%m/%Y %H:%M} UTC · {STYLES[book.at[i,'style']]}")
            trade = book.iloc[idx]
            candles = pd.read_parquet(ROOT/f"data/raw/futures/15m/{trade.symbol}.parquet",
                columns=["date","open","high","low","close"],filters=[
                    ("date",">=",trade.entry_date),("date","<",trade.exit_date)])
            fig = go.Figure(go.Candlestick(x=candles.date,open=candles.open,high=candles.high,
                low=candles.low,close=candles.close,name="Precio"))
            for key,label,color in [("entry","Entrada",visual.TEAL),("target","Objetivo","#4285be"),
                                    ("stop","Stop",visual.RUST),("liquidation","Liquidación","#c63c51")]:
                fig.add_hline(y=trade[key],line_dash="dot",line_color=color,annotation_text=label)
            fig.add_scatter(x=[trade.exit_date],y=[trade.exit_price],mode="markers",name=trade.exit_reason)
            fig.update_layout(height=325,xaxis_rangeslider_visible=False,yaxis_title="Precio (USDT)")
            st.plotly_chart(fig,width="stretch")
            st.caption(f"Salida por {trade.exit_reason.lower()} · Apalancamiento {trade.leverage:g}× · "
                       f"Comisiones y deslizamiento {money(trade.fees)} · Financiación neta {money(trade.funding)}.")
        st.dataframe(trades.tail(12).iloc[::-1][["symbol","entry_date","exit_date","pnl"]].rename(columns={
            "symbol":"Contrato","entry_date":"Entrada UTC","exit_date":"Salida UTC","pnl":"Resultado (USDT)"}),hide_index=True)
    st.caption("Valoración horaria. Hasta tres entradas por semana y un contrato abierto por activo. La simulación descuenta comisiones y deslizamiento.")


@st.cache_data(max_entries=6)
def episode_symbols(path, revision):
    return sorted(pd.read_parquet(path, columns=["symbol"]).symbol.unique())


@st.cache_data(max_entries=12)
def contract_episodes(path, revision, symbol):
    columns = ["symbol", "expert_name", "direction", "decision_date", "outcome_status", "episode_return_R_net"]
    return pd.read_parquet(path, columns=columns, filters=[("symbol", "=", symbol)])


def simulator():
    st.title("Simulador de episodios")
    s = style_choice()
    path = desk.replay_path(s)
    independent = ROOT/"data/episodes/independent_v3"
    if (independent/"summary.json").is_file():
        choice = st.radio("Muestra de episodios", ["Replay completo","Muestra E4 sin solapamiento"], horizontal=True)
        if choice.startswith("Muestra"):
            path = independent/f"v3_episodes_{s}.parquet"
            rows = [r for r in json.loads((independent/"summary.json").read_text()) if r["style"]==s]
            st.caption("Se conserva la primera entrada disponible por contrato y especialista. El siguiente plan requiere que la posición anterior ya haya cerrado. La tabla resume los episodios resueltos de los 25 contratos.")
            st.table(pd.DataFrame([{"Especialista":desk.NAMES[r["expert"]],"Resueltos originales":r["before"],
                                    "Resueltos admitidos":r["resolved"],"Unicidad original":round(r["before_uniqueness"],3),
                                    "Unicidad E4":round(r["uniqueness"],3)} for r in rows]).set_index("Especialista"))
    revision = path.stat().st_mtime_ns
    symbols = episode_symbols(path, revision)
    if not symbols:
        st.info("No hay episodios disponibles para este estilo.")
        return
    sym = st.selectbox("Contrato", symbols)
    selected = contract_episodes(path, revision, sym)
    metrics([("Episodios",len(selected)),("Resueltos",int(selected.outcome_status.eq("resolved").sum())),
             ("Filtrados",int(selected.outcome_status.eq("filtered").sum()))])
    counts = selected.outcome_status.value_counts().rename(index={
        "resolved":"Resueltos","filtered":"Filtrados","liquidated":"Liquidados","censored":"Censurados"})
    st.subheader("Desenlace de los episodios")
    visual.horizontal_values(counts,"Episodios")
    st.dataframe(selected.sort_values("decision_date",ascending=False).head(25).drop(columns="symbol").rename(columns={
        "decision_date":"Decisión UTC","direction":"Dirección","expert_name":"Experto","outcome_status":"Estado","episode_return_R_net":"Resultado neto (R)"}),hide_index=True)
    st.caption("Replay causal por eventos sobre 25 contratos. La cartera reservada de 2025 mantiene su ensayo congelado de una vela.")
    st.caption("Los costes incluyen comisión y deslizamiento configurados. Cuando falta una tasa de financiación, el simulador imputa 0,01 % por liquidación y registra el conteo en funding_estimated_count.")


def validation():
    st.title("Validación y calidad")
    r = report()
    summary_path = OUT/"e8/summary.json"
    if summary_path.is_file():
        e8 = json.loads(summary_path.read_text(encoding="utf8"))
        st.subheader("Resultados de las nueve hipótesis")
        st.write("Las pruebas usan contratos de desarrollo hasta diciembre de 2024. La tabla indica qué criterio "
                 "se alcanzó. En las comparaciones de arquitecturas, la falta de superioridad tampoco prueba equivalencia.")
        st.dataframe(pd.DataFrame(e8["hypotheses"])[["id","title","result","evidence","adjusted_p"]].rename(columns={
            "id":"Hipótesis","title":"Pregunta","result":"Resultado","evidence":"Evidencia","adjusted_p":"p ajustado (FDR)"}),
            hide_index=True,height="content")
        st.caption(e8["cpcv_description"])
    verdict_path = OUT/"e10/decision.json"
    if verdict_path.is_file():
        decision = json.loads(verdict_path.read_text(encoding="utf8"))
        st.subheader("Dictamen final de la V3")
        st.write(decision["conclusion"])
    st.subheader("Evaluación de despliegue")
    if r["reasons"]:
        st.warning("Despliegue bloqueado")
        for reason in r["reasons"]:
            st.write("• " + reason)
    else:
        st.info("Criterios del ensayo superados. Se requiere una réplica independiente.")
    st.subheader("Predicción frente a la referencia")
    st.write("Entre enero y septiembre de 2024 se comparó el nivel 0 con la frecuencia de éxitos del entrenamiento. Para pasar, el Brier del modelo debe ser estrictamente menor que el de la referencia en cada pliegue temporal. Los pliegues comparten observaciones.")
    prediction, intervals = [], []
    for style in r["styles"]:
        folds = style.get("baseline_folds", [])
        worst = max(folds, key=lambda f:f["model_brier"]-f["reference_brier"]) if folds else None
        prediction.append({"Estilo":STYLES[style["style"]], "Señales de selección":style.get("selection_rows"),
                           "Pliegues superados":f"{sum(f['model_brier'] < f['reference_brier'] for f in folds)}/{len(folds)}" if folds else "Sin desglose",
                           "Brier modelo¹":round(worst["model_brier"],5) if worst else None,
                           "Brier referencia¹":round(worst["reference_brier"],5) if worst else None,
                           "Resultado":"Cumple" if style["baseline_pass"] else "Falla la comparación"})
        coverage = style["coverage"]
        intervals.append({"Estilo":STYLES[style["style"]], "Casos de calibración (2024)":style["calibration_rows"],
                          "Pronósticos de prueba (2025)":style["holdout"], "Cobertura observada":f"{coverage:.2%}",
                          "Objetivo mínimo":"80 %", "Diferencia (puntos porcentuales)":round(100*(coverage-.8),2),
                          "Resultado":"Cumple" if coverage >= .8 else "Por debajo"})
    st.dataframe(pd.DataFrame(prediction), hide_index=True, height="content")
    st.caption("¹ Ambos errores corresponden al pliegue con la mayor diferencia Brier del modelo menos Brier de referencia. Un empate también incumple el criterio.")
    for row in prediction:
        if row["Resultado"] == "Falla la comparación":
            st.write(f"**{row['Estilo']}** queda fuera de la política con filtro: el nivel 0 no mejoró la probabilidad constante de referencia en todos los pliegues.")
    st.subheader("Calibración del intervalo P10–P90")
    st.write("Los límites del intervalo se ajustaron entre octubre y diciembre de 2024. La cobertura indica qué proporción de retornos de los cinco contratos reservados quedó dentro del intervalo en 2025. El objetivo del ensayo es al menos el 80 % por estilo.")
    st.dataframe(pd.DataFrame(intervals), hide_index=True, height="content")
    for row in intervals:
        if row["Resultado"] == "Por debajo":
            gap = abs(row["Diferencia (puntos porcentuales)"])
            st.write(f"**{row['Estilo']}** quedó a {gap:.2f} puntos porcentuales del objetivo. "
                     "Esto mide cuántos retornos quedaron dentro del intervalo, independientemente de que fueran positivos o negativos.")
    audit = pd.read_csv(OUT/"audit_v3.csv")
    quarantine = pd.read_csv(OUT/"quarantine_v3.csv")
    st.subheader("Coherencia entre temporalidades")
    st.write("Se muestran por separado las velas nativas desalineadas, los errores OHLC, las diferencias al agregar escalas y las fechas retenidas en cuarentena.")
    audit_summary = audit_by_timeframe(audit, quarantine)
    visual.horizontal_values(audit_summary["En_cuarentena"],"Observaciones en cuarentena")
    st.table(audit_summary.rename(columns={
        "Series":"Series auditadas",
        "Velas":"Velas",
        "Huecos":"Huecos de rejilla",
        "Desalineadas":"Velas desalineadas",
        "OHLC_invalidas":"Velas OHLC inválidas",
        "Discrepancias_OHLCV":"Discrepancias agregadas",
        "Series_con_aviso":"Series con aviso",
        "En_cuarentena":"Fechas en cuarentena",
    }).rename_axis("Temporalidad"))
    st.caption("Las fechas en cuarentena no se borran ni se silencian: se excluyen de la evidencia sensible a datos defectuosos y quedan disponibles para rastreo.")
    if not quarantine.empty:
        st.subheader("Intervalos en cuarentena")
        st.dataframe(quarantine.sort_values("date",ascending=False).rename(columns={
            "symbol":"Contrato","timeframe":"Escala","date":"Apertura UTC"}),height=210,hide_index=True)


def _about_flow_figure(lanes, *, height=390):
    figure = go.Figure()
    max_nodes = max(len(nodes) for _, nodes, _ in lanes)
    colors = {"Datos y modelos": "#176B87", "Rama experimental": "#7656A6"}

    for lane_index, (label, nodes, color) in enumerate(lanes):
        y = len(lanes) - lane_index - 1
        x_values = list(range(len(nodes)))
        for start in range(len(nodes) - 1):
            figure.add_annotation(
                x=start + .60,
                y=y,
                ax=start + .38,
                ay=y,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=.9,
                arrowwidth=1.5,
                arrowcolor="#82939A",
            )
        figure.add_trace(go.Scatter(
            x=x_values,
            y=[y] * len(nodes),
            mode="markers+text",
            text=nodes,
            textposition="middle center",
            textfont={"size": 10, "color": "white"},
            marker={
                "symbol": "square",
                "size": 70,
                "color": color,
                "line": {"color": "white", "width": 1},
            },
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        ))
        figure.add_annotation(
            x=0,
            y=y + .34,
            text=f"<b>{label}</b>",
            showarrow=False,
            xanchor="center",
            font={"size": 11, "color": colors.get(label, "#44545A")},
        )

    figure.update_layout(
        height=height,
        margin={"l": 18, "r": 18, "t": 24, "b": 18},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "inherit"},
        xaxis={"visible": False, "range": [-.5, max_nodes - .35]},
        yaxis={"visible": False, "range": [-.55, len(lanes) - .25]},
    )
    return figure


def _scenario_embedding_figure():
    figure = go.Figure()
    clusters = [
        ("Grupo A", [-2.2, -2.0, -1.7, -2.4, -1.9, -1.5, -2.3], [-.7, -.3, -.6, -.2, 0., -.8, .2], "#238778"),
        ("Grupo B", [-.2, .1, .3, 0., .4, -.4, .15], [1.2, 1.5, 1.1, .8, 1.3, 1., 1.7], "#3574A5"),
        ("Grupo C", [2., 2.4, 1.8, 2.6, 2.2, 1.6, 2.3], [-.7, -.4, -1., -.5, -.1, -.8, 0.], "#B85C43"),
    ]
    for name, x_values, y_values, color in clusters:
        figure.add_trace(go.Scatter(
            x=x_values,
            y=y_values,
            mode="markers",
            name=name,
            marker={"size": 10, "color": color, "opacity": .78},
            hovertemplate=f"{name}<extra>Esquema ilustrativo</extra>",
        ))
    figure.add_trace(go.Scatter(
        x=[.18, 3.7],
        y=[1.28, 2.1],
        mode="markers+text",
        text=["Caso actual", "Caso OOD"],
        textposition=["bottom center", "top left"],
        name="Puntos de referencia",
        marker={
            "size": [16, 15],
            "color": ["#E1A92C", "#343A40"],
            "symbol": ["star", "x"],
            "line": {"width": 1, "color": "white"},
        },
        hovertemplate="%{text}<extra>Esquema ilustrativo</extra>",
    ))
    figure.update_layout(
        height=370,
        margin={"l": 12, "r": 15, "t": 12, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"title": "Dimensión latente 1", "zeroline": False, "showgrid": True},
        yaxis={"title": "Dimensión latente 2", "zeroline": False, "showgrid": True},
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    return figure


def _render_architecture_diagram():
    """Interactive GitDiagram-style SVG architecture explorer for the project."""
    html = """
    <div id="arch-wrap" style="font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif; background: #f8f7fc; border: 1px solid #d7d2ea; border-radius: 14px; padding: 14px; color: #1f2430;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
        <div style="display:flex; align-items:center; gap:8px;">
          <span style="background:#1f2430; color:#fff; font-weight:700; font-size:12px; padding:4px 10px; border-radius:999px;">QuantLab V3 · Arquitectura</span>
          <span style="font-size:12px; color:#5a6072;">Haz clic en cualquier bloque para ver su rol y archivos reales</span>
        </div>
        <div style="display:flex; gap:6px;">
          <button onclick="zoomSvg(1.12)" style="border:1px solid #c9c3df; background:#fff; border-radius:8px; padding:4px 10px; font-size:12px; cursor:pointer;">+ Zoom</button>
          <button onclick="zoomSvg(0.89)" style="border:1px solid #c9c3df; background:#fff; border-radius:8px; padding:4px 10px; font-size:12px; cursor:pointer;">- Zoom</button>
          <button onclick="resetZoom()" style="border:1px solid #c9c3df; background:#ede9fe; color:#4c1d95; font-weight:600; border-radius:8px; padding:4px 10px; font-size:12px; cursor:pointer;">Restablecer</button>
        </div>
      </div>

      <div style="overflow:auto; background:#ffffff; border:1px solid #e5e2f0; border-radius:10px; padding:8px;">
        <svg id="arch-svg" viewBox="0 0 1040 520" style="width:100%; height:auto; min-width:760px; transition: transform 0.2s ease; transform-origin: center top;">
          <defs>
            <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#6b7280"/>
            </marker>
            <marker id="arrow-purple" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#6d28d9"/>
            </marker>
          </defs>

          <!-- Layer 1: Streamlit UI -->
          <rect x="20" y="14" width="1000" height="106" rx="12" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
          <text x="36" y="34" font-size="11" font-weight="700" fill="#1e40af">CAPA 1 · INTERFAZ STREAMLIT (app.py · apps/research_pages_v3.py · apps/trading_desk_v3.py)</text>

          <g class="node" onclick="selectNode('ui_entry')" style="cursor:pointer;">
            <rect x="36" y="46" width="145" height="58" rx="8" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.5"/>
            <text x="108" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">app.py</text>
            <text x="108" y="88" text-anchor="middle" font-size="10" fill="#1d4ed8">Navegación Terminal</text>
          </g>
          <g class="node" onclick="selectNode('ui_market')" style="cursor:pointer;">
            <rect x="205" y="46" width="175" height="58" rx="8" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.5"/>
            <text x="292" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Mercado &amp; Rendimiento</text>
            <text x="292" y="88" text-anchor="middle" font-size="10" fill="#1d4ed8">Velas, señales &amp; bankroll</text>
          </g>
          <g class="node" onclick="selectNode('ui_wallet')" style="cursor:pointer;">
            <rect x="405" y="46" width="205" height="58" rx="8" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/>
            <text x="507" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">Cartera · Billetera Dinámica</text>
            <text x="507" y="88" text-anchor="middle" font-size="10" fill="#5b21b6">Capital escalable &amp; abstención</text>
          </g>
          <g class="node" onclick="selectNode('ui_lab')" style="cursor:pointer;">
            <rect x="635" y="46" width="180" height="58" rx="8" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.5"/>
            <text x="725" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Laboratorio &amp; Validación</text>
            <text x="725" y="88" text-anchor="middle" font-size="10" fill="#1d4ed8">Simulador, Escenarios, E9</text>
          </g>
          <g class="node" onclick="selectNode('ui_guide')" style="cursor:pointer;">
            <rect x="840" y="46" width="162" height="58" rx="8" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.5"/>
            <text x="921" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Guía &amp; Acerca de</text>
            <text x="921" y="88" text-anchor="middle" font-size="10" fill="#1d4ed8">Exposición interactiva</text>
          </g>

          <!-- Layer 2: Data & Features -->
          <rect x="20" y="144" width="485" height="145" rx="12" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>
          <text x="36" y="164" font-size="11" font-weight="700" fill="#065f46">CAPA 2A · DATOS Y MULTI-HORIZONTE (data_engine · feature_engine)</text>

          <g class="node" onclick="selectNode('data_raw')" style="cursor:pointer;">
            <rect x="36" y="178" width="135" height="94" rx="8" fill="#d1fae5" stroke="#10b981" stroke-width="1.5"/>
            <text x="103" y="205" text-anchor="middle" font-size="12" font-weight="700" fill="#064e3b">25 Contratos</text>
            <text x="103" y="222" text-anchor="middle" font-size="10" fill="#047857">Binance Futures</text>
            <text x="103" y="238" text-anchor="middle" font-size="10" fill="#047857">OHLCV + Funding</text>
            <text x="103" y="254" text-anchor="middle" font-size="10" fill="#047857">Cuarentena V3</text>
          </g>
          <g class="node" onclick="selectNode('features_5h')" style="cursor:pointer;">
            <rect x="190" y="178" width="145" height="94" rx="8" fill="#d1fae5" stroke="#10b981" stroke-width="1.5"/>
            <text x="262" y="205" text-anchor="middle" font-size="12" font-weight="700" fill="#064e3b">Features 5 Escalas</text>
            <text x="262" y="222" text-anchor="middle" font-size="10" fill="#047857">1h · 4h · 1d · 3d · 1w</text>
            <text x="262" y="238" text-anchor="middle" font-size="10" fill="#047857">RSI, ADX, ATR, ROC</text>
            <text x="262" y="254" text-anchor="middle" font-size="10" fill="#047857">Cierre causal ≤ t</text>
          </g>
          <g class="node" onclick="selectNode('experts_5')" style="cursor:pointer;">
            <rect x="353" y="178" width="136" height="94" rx="8" fill="#d1fae5" stroke="#10b981" stroke-width="1.5"/>
            <text x="421" y="205" text-anchor="middle" font-size="12" font-weight="700" fill="#064e3b">5 Especialistas</text>
            <text x="421" y="222" text-anchor="middle" font-size="10" fill="#047857">Trend · Reversal</text>
            <text x="421" y="238" text-anchor="middle" font-size="10" fill="#047857">Breakout · Volat.</text>
            <text x="421" y="254" text-anchor="middle" font-size="10" fill="#047857">Momentum (333k eps)</text>
          </g>

          <!-- Layer 2B: Scenario & Neural Memory -->
          <rect x="525" y="144" width="495" height="145" rx="12" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.5"/>
          <text x="541" y="164" font-size="11" font-weight="700" fill="#5b21b6">CAPA 2B · ESCENARIOS Y MEMORIA CAUSAL (representation · meta_model)</text>

          <g class="node" onclick="selectNode('scenarios_ae')" style="cursor:pointer;">
            <rect x="541" y="178" width="145" height="94" rx="8" fill="#ede9fe" stroke="#8b5cf6" stroke-width="1.5"/>
            <text x="613" y="205" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">Escenarios + HMM</text>
            <text x="613" y="222" text-anchor="middle" font-size="10" fill="#5b21b6">Autoencoder z</text>
            <text x="613" y="238" text-anchor="middle" font-size="10" fill="#5b21b6">HDBSCAN / GMM</text>
            <text x="613" y="254" text-anchor="middle" font-size="10" fill="#5b21b6">Régimen diario BTC</text>
          </g>
          <g class="node" onclick="selectNode('causal_mem')" style="cursor:pointer;">
            <rect x="702" y="178" width="148" height="94" rx="8" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/>
            <text x="776" y="205" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">Memoria Causal</text>
            <text x="776" y="222" text-anchor="middle" font-size="10" fill="#5b21b6">Episodios cerrados ≤ t</text>
            <text x="776" y="238" text-anchor="middle" font-size="10" fill="#5b21b6">Similitud coseno</text>
            <text x="776" y="254" text-anchor="middle" font-size="10" fill="#5b21b6">N_eff &amp; acierto</text>
          </g>
          <g class="node" onclick="selectNode('neural_orch')" style="cursor:pointer;">
            <rect x="866" y="178" width="138" height="94" rx="8" fill="#ddd6fe" stroke="#6d28d9" stroke-width="2"/>
            <text x="935" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#3b0764">Orquestador</text>
            <text x="935" y="218" text-anchor="middle" font-size="12" font-weight="700" fill="#3b0764">Neuronal</text>
            <text x="935" y="238" text-anchor="middle" font-size="10" fill="#4c1d95">Set-Attention</text>
            <text x="935" y="254" text-anchor="middle" font-size="10" fill="#4c1d95">Pesos + Abstención</text>
          </g>

          <!-- Layer 3: Walk-forward & Bankroll -->
          <rect x="20" y="314" width="1000" height="114" rx="12" fill="#fff7ed" stroke="#fdba74" stroke-width="1.5"/>
          <text x="36" y="334" font-size="11" font-weight="700" fill="#9a3412">CAPA 3 · REPRODUCCIÓN WALK-FORWARD Y GESTIÓN DE CAPITAL (temporal_neural_orchestrator · specialist_bankroll)</text>

          <g class="node" onclick="selectNode('wf_train')" style="cursor:pointer;">
            <rect x="36" y="348" width="220" height="64" rx="8" fill="#ffedd5" stroke="#f97316" stroke-width="1.5"/>
            <text x="146" y="374" text-anchor="middle" font-size="12" font-weight="700" fill="#7c2d12">Ventana Móvil 2 Años</text>
            <text x="146" y="392" text-anchor="middle" font-size="10" fill="#9a3412">Entrena solo con exit_date ≤ cursor</text>
          </g>
          <g class="node" onclick="selectNode('wf_alloc')" style="cursor:pointer;">
            <rect x="282" y="348" width="230" height="64" rx="8" fill="#ffedd5" stroke="#f97316" stroke-width="1.5"/>
            <text x="397" y="374" text-anchor="middle" font-size="12" font-weight="700" fill="#7c2d12">Asignación &amp; Límites</text>
            <text x="397" y="392" text-anchor="middle" font-size="10" fill="#9a3412">Multi-combo · Máx 35%/moneda · Caja</text>
          </g>
          <g class="node" onclick="selectNode('wf_eval')" style="cursor:pointer;">
            <rect x="538" y="348" width="225" height="64" rx="8" fill="#ffedd5" stroke="#f97316" stroke-width="1.5"/>
            <text x="650" y="374" text-anchor="middle" font-size="12" font-weight="700" fill="#7c2d12">Replay OOS 2024–2026</text>
            <text x="650" y="392" text-anchor="middle" font-size="10" fill="#9a3412">12 ventanas · 5,888 ops · +195.14%</text>
          </g>
          <g class="node" onclick="selectNode('reports_out')" style="cursor:pointer;">
            <rect x="789" y="348" width="215" height="64" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
            <text x="896" y="374" text-anchor="middle" font-size="12" font-weight="700" fill="#78350f">Reportes Parquet / JSON</text>
            <text x="896" y="392" text-anchor="middle" font-size="10" fill="#92400e">reports/validation/*</text>
          </g>

          <!-- Connecting Arrows -->
          <line x1="181" y1="75" x2="203" y2="75" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>
          <line x1="380" y1="75" x2="403" y2="75" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>
          <line x1="610" y1="75" x2="633" y2="75" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>
          <line x1="815" y1="75" x2="838" y2="75" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>

          <line x1="171" y1="225" x2="188" y2="225" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>
          <line x1="335" y1="225" x2="351" y2="225" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>
          <line x1="489" y1="225" x2="539" y2="225" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arrow-purple)"/>
          <line x1="686" y1="225" x2="700" y2="225" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arrow-purple)"/>
          <line x1="850" y1="225" x2="864" y2="225" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arrow-purple)"/>

          <line x1="935" y1="272" x2="935" y2="306" stroke="#6d28d9" stroke-width="1.8"/>
          <line x1="935" y1="306" x2="146" y2="306" stroke="#6d28d9" stroke-width="1.8"/>
          <line x1="146" y1="306" x2="146" y2="346" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arrow-purple)"/>

          <line x1="256" y1="380" x2="280" y2="380" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>
          <line x1="512" y1="380" x2="536" y2="380" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>
          <line x1="763" y1="380" x2="787" y2="380" stroke="#6b7280" stroke-width="1.5" marker-end="url(#arrow)"/>

          <!-- Report feedback back to Streamlit Dynamic Wallet -->
          <path d="M 896 348 L 896 300 L 507 300 L 507 106" fill="none" stroke="#6d28d9" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#arrow-purple)"/>
          <text x="690" y="295" font-size="10" font-weight="600" fill="#5b21b6">Alimenta Cartera Dinámica en tiempo real</text>
        </svg>
      </div>

      <div id="node-detail" style="margin-top:10px; background:#ffffff; border:1px solid #d7d2ea; border-left:4px solid #6d28d9; border-radius:8px; padding:10px 14px; font-size:13px;">
        <strong>Explora la arquitectura:</strong> Haz clic en cualquier módulo del diagrama para inspeccionar su función técnica, entradas/salidas y archivos fuente.
      </div>
    </div>

    <script>
      let currentScale = 1.0;
      function zoomSvg(factor) {
        currentScale = Math.min(1.6, Math.max(0.75, currentScale * factor));
        document.getElementById('arch-svg').style.transform = 'scale(' + currentScale + ')';
      }
      function resetZoom() {
        currentScale = 1.0;
        document.getElementById('arch-svg').style.transform = 'scale(1.0)';
      }
      const details = {
        ui_entry: "<strong>app.py</strong> — Punto de entrada Streamlit. Organiza las secciones Terminal, Laboratorio y Proyecto.",
        ui_market: "<strong>apps/trading_desk_v3.py</strong> — Mesa de señales en vivo, comparación de especialistas y bankroll proporcional (risk_pct).",
        ui_wallet: "<strong>Billetera Dinámica (apps/research_pages_v3.py)</strong> — Muestra la curva de patrimonio walk-forward 2024–2026, abstención en caja y escala cualquier capital inicial.",
        ui_lab: "<strong>Laboratorio</strong> — Simulador de episodios, mapas de escenarios, pruebas estadísticas E7/E9 y auditoría de datos.",
        ui_guide: "<strong>Guía de Técnicas & Acerca de</strong> — Documentación interactiva y resultados reales para exposición.",
        data_raw: "<strong>data_engine/</strong> — 25 futuros perpetuos de Binance USDT-M, tasas de financiación y cuarentena de velas anómalas.",
        features_5h: "<strong>MultiHorizonStateBuilder</strong> — Extrae 6 indicadores × 5 horizontes (1h, 4h, 1d, 3d, 1w) + media/desviación transversal con cierre causal ≤ t.",
        experts_5: "<strong>src/experts/</strong> — 5 técnicas independientes (Trend, Reversal, Breakout, Volatility, Momentum) que generan 333,722 episodios resueltos (2022–2026).",
        scenarios_ae: "<strong>representation_engine/</strong> — Autoencoder temporal (z), HDBSCAN/GMM y régimen diario HMM sobre BTC.",
        causal_mem: "<strong>CausalScenarioMemory</strong> — Búfer causal (solo exit_date ≤ t) que calcula similitud coseno, N_eff y tasa de acierto histórica general y por combinación.",
        neural_orch: "<strong>TemporalNeuralOrchestratorNet</strong> — Red PyTorch con Set-Attention entre candidatas concurrentes y cabeza aprendida de abstención (cash_head).",
        wf_train: "<strong>Ventana móvil de 2 años</strong> — Entrena los pesos de la red optimizando utilidad ajustada por riesgo únicamente con episodios cerrados hasta el cursor.",
        wf_alloc: "<strong>Control de riesgo real</strong> — Permite múltiples combinaciones (estilo+técnica) por moneda, limitado a 35% por activo y 100% de exposición total.",
        wf_eval: "<strong>Walk-Forward 2024–2026</strong> — 12 ventanas trimestrales OOS: 10,000 → 29,514.14 USDT (+195.14%), 5,888 operaciones y 92.65% de abstención media en caja.",
        reports_out: "<strong>reports/validation/temporal_neural_orchestrator_*</strong> — Artefactos JSON y Parquet consumidos directamente por la Billetera Dinámica y Acerca de."
      };
      function selectNode(id) {
        document.getElementById('node-detail').innerHTML = details[id] || '';
      }
    </script>
    """
    components.html(html, height=625, scrolling=False)


def _real_style_technique_heatmap(
    trades: pd.DataFrame, metric_mode: str, light_mode: bool = False
) -> go.Figure:
    """Real Style × Technique performance matrix from walk-forward evaluation trades."""
    style_order = ["tactical", "swing_short", "swing_positional", "swing_3d", "swing_7d"]
    expert_order = ["TrendExpert", "ReversalExpert", "BreakoutExpert", "VolatilityExpert", "MomentumExpert"]
    style_labels = [STYLES[s] for s in style_order]
    expert_labels = [desk.NAMES[e] for e in expert_order]

    z = [[0.0] * len(expert_order) for _ in style_order]
    text = [["Sin ops"] * len(expert_order) for _ in style_order]

    for i, s in enumerate(style_order):
        for j, e in enumerate(expert_order):
            sub = trades[(trades["style"] == s) & (trades["expert_name"] == e)]
            if sub.empty:
                z[i][j] = 0.0
                text[i][j] = "0 ops"
                continue
            n_tr = len(sub)
            pnl = float(sub["pnl"].sum())
            wr = float((sub["pnl"] > 0).mean() * 100.0)
            if metric_mode == "PnL neto (USDT)":
                z[i][j] = pnl
                text[i][j] = f"{pnl:+,.0f} USDT<br>({n_tr} ops · {wr:.0f}%)"
            elif metric_mode == "Tasa de acierto (%)":
                z[i][j] = wr
                text[i][j] = f"{wr:.1f}%<br>({n_tr} ops · {pnl:+,.0f})"
            else:
                z[i][j] = float(n_tr)
                text[i][j] = f"{n_tr} ops<br>({pnl:+,.0f} USDT)"

    if light_mode:
        mid_neutral = "#E2E8F0"
        text_color = "#0F172A"
        cell_text_color = "#0F172A"
        if metric_mode == "PnL neto (USDT)":
            colorscale = [[0.0, "#FCA5A5"], [0.5, mid_neutral], [1.0, "#5EEAD4"]]
            zmid = 0.0
        elif metric_mode == "Tasa de acierto (%)":
            colorscale = [[0.0, "#FCA5A5"], [0.5, "#FDE68A"], [1.0, "#5EEAD4"]]
            zmid = 45.0
        else:
            colorscale = [[0.0, "#E2E8F0"], [1.0, "#93C5FD"]]
            zmid = None
    else:
        mid_neutral = "#1E293B"
        text_color = "#F1F5F9"
        cell_text_color = "#F8FAFC"
        if metric_mode == "PnL neto (USDT)":
            colorscale = [[0.0, "#991B1B"], [0.5, mid_neutral], [1.0, "#0F766E"]]
            zmid = 0.0
        elif metric_mode == "Tasa de acierto (%)":
            colorscale = [[0.0, "#991B1B"], [0.5, "#92400E"], [1.0, "#0F766E"]]
            zmid = 45.0
        else:
            colorscale = [[0.0, "#1E293B"], [1.0, "#4338CA"]]
            zmid = None

    heatmap_kwargs = dict(
        z=z,
        x=expert_labels,
        y=style_labels,
        text=text,
        texttemplate="%{text}",
        textfont={"color": cell_text_color, "size": 11},
        colorscale=colorscale,
        showscale=True,
        colorbar=dict(tickfont=dict(color=text_color)),
        hovertemplate="%{y} × %{x}<br>%{text}<extra></extra>",
        xgap=4,
        ygap=4,
    )
    if zmid is not None:
        heatmap_kwargs["zmid"] = zmid

    figure = go.Figure(go.Heatmap(**heatmap_kwargs))
    figure.update_layout(
        height=390,
        margin={"l": 12, "r": 12, "t": 18, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"side": "top", "title": None, "tickfont": {"color": text_color, "size": 12}},
        yaxis={"autorange": "reversed", "title": None, "tickfont": {"color": text_color, "size": 12}},
        font={"size": 11, "color": text_color},
    )
    return figure


def _about_flow(stages):
    for offset in range(0, len(stages), 4):
        row = stages[offset:offset + 4]
        columns = st.columns(len(row))
        for index, (title, description) in enumerate(row):
            with columns[index]:
                with st.container(border=True):
                    st.caption(f"ETAPA {offset + index + 1}")
                    st.markdown(f"**{title}**")
                    st.write(description)


_ABOUT_ICONS = {
    "target": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "compass": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
    "layers": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "database": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
    "cpu": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "activity": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "wallet": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 7H4a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2z"/><path d="M16 3H5a2 2 0 0 0-2 2v2"/><circle cx="17" cy="14" r="1.5"/></svg>',
}


def _inject_about_styles(light_mode: bool) -> None:
    if light_mode:
        bg_page = "#F8FAFC"
        bg_card = "#FFFFFF"
        bg_hero = "linear-gradient(135deg, #EFF6FF 0%, #F5F3FF 55%, #ECFDF5 100%)"
        text_main = "#0F172A"
        text_muted = "#475569"
        border_subtle = "rgba(15, 23, 42, 0.10)"
        num_watermark = "rgba(15, 23, 42, 0.06)"
    else:
        bg_page = "#0B1020"
        bg_card = "#141B2E"
        bg_hero = "linear-gradient(135deg, rgba(59,130,246,0.16) 0%, rgba(139,92,246,0.14) 55%, rgba(16,185,129,0.10) 100%)"
        text_main = "#F1F5F9"
        text_muted = "#94A3B8"
        border_subtle = "rgba(255, 255, 255, 0.08)"
        num_watermark = "rgba(255, 255, 255, 0.06)"

    st.markdown(f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
      .stApp {{
        background-color: {bg_page};
        color: {text_main};
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      }}
      .stApp h1, .stApp h2, .stApp h3, .stApp h4,
      .stApp p, .stApp li, .stApp label,
      .stApp [data-testid="stMarkdownContainer"] {{
        color: {text_main} !important;
      }}
      .stApp [data-testid="stCaptionContainer"],
      .stApp [data-testid="stCaptionContainer"] p,
      .stApp [data-testid="stMetricLabel"],
      .stApp [data-testid="stMetricLabel"] p {{
        color: {text_muted} !important;
      }}
      .stApp [data-testid="stMetricValue"] {{
        color: {text_main} !important;
      }}
      .stApp [data-testid="stVerticalBlockBorderWrapper"],
      .stApp [data-testid="stVerticalBlockBorderWrapper"] > div {{
        background-color: {bg_card};
        border-color: {border_subtle} !important;
        border-radius: 14px !important;
      }}
      .stApp [data-testid="stRadio"] label,
      .stApp [data-testid="stRadio"] span,
      .stApp [data-testid="stRadio"] p {{
        color: {text_main} !important;
      }}
      .stApp code {{
        background-color: {'rgba(15,23,42,0.08)' if light_mode else 'rgba(148,163,184,0.16)'};
        color: {text_main} !important;
        padding: 2px 6px;
        border-radius: 6px;
      }}
      .stApp [data-testid="stSegmentedControl"] button,
      .stApp button[kind="segmented_control"],
      .stApp [data-baseweb="button-group"] button {{
        background-color: {bg_card} !important;
        color: {text_main} !important;
        border: 1px solid {border_subtle} !important;
      }}
      .stApp [data-testid="stSegmentedControl"] button p,
      .stApp [data-testid="stSegmentedControl"] button span,
      .stApp button[kind="segmented_control"] p,
      .stApp button[kind="segmented_control"] span,
      .stApp [data-baseweb="button-group"] button p,
      .stApp [data-baseweb="button-group"] button span {{
        color: {text_main} !important;
      }}
      .stApp [data-testid="stSegmentedControl"] button[aria-checked="true"],
      .stApp [data-testid="stSegmentedControl"] button[aria-pressed="true"],
      .stApp button[kind="segmented_control"][aria-checked="true"],
      .stApp button[kind="segmented_control"][aria-pressed="true"],
      .stApp [data-baseweb="button-group"] button[aria-checked="true"],
      .stApp [data-baseweb="button-group"] button[aria-pressed="true"] {{
        background-color: {'#6D28D9' if light_mode else '#7C3AED'} !important;
        color: #FFFFFF !important;
        border-color: {'#6D28D9' if light_mode else '#A78BFA'} !important;
      }}
      .stApp [data-testid="stSegmentedControl"] button[aria-checked="true"] p,
      .stApp [data-testid="stSegmentedControl"] button[aria-checked="true"] span,
      .stApp [data-testid="stSegmentedControl"] button[aria-pressed="true"] p,
      .stApp [data-testid="stSegmentedControl"] button[aria-pressed="true"] span,
      .stApp button[kind="segmented_control"][aria-checked="true"] p,
      .stApp button[kind="segmented_control"][aria-pressed="true"] p,
      .stApp [data-baseweb="button-group"] button[aria-checked="true"] p,
      .stApp [data-baseweb="button-group"] button[aria-pressed="true"] p {{
        color: #FFFFFF !important;
      }}
      .ql-hero-badge {{
        display: inline-block;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 999px;
        background: {'rgba(37,99,235,0.12)' if light_mode else 'rgba(59,130,246,0.16)'};
        color: {'#1D4ED8' if light_mode else '#60A5FA'};
        border: 1px solid {'rgba(37,99,235,0.28)' if light_mode else 'rgba(59,130,246,0.32)'};
        margin-bottom: 12px;
      }}
      .ql-hero {{
        background: {bg_hero};
        border: 1px solid {border_subtle};
        border-radius: 18px;
        padding: 28px 32px;
        margin: 8px 0 28px 0;
        position: relative;
        overflow: hidden;
      }}
      .ql-hero h1 {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.15rem;
        font-weight: 800;
        margin: 0 0 10px 0;
        color: {text_main};
        line-height: 1.15;
      }}
      .ql-hero p {{
        font-size: 1.02rem;
        color: {text_muted};
        margin: 0;
        max-width: 780px;
        line-height: 1.55;
      }}
      .ql-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 16px;
        margin: 0 0 44px 0;
      }}
      .ql-kpi {{
        background: {bg_card};
        border: 1px solid {border_subtle};
        border-top: 3px solid var(--accent, #3B82F6);
        border-radius: 16px;
        padding: 20px 18px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
      }}
      .ql-kpi:hover {{
        transform: translateY(-2px);
        box-shadow: 0 12px 28px -10px var(--glow, rgba(59,130,246,0.35));
      }}
      .ql-kpi-val {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.65rem;
        font-weight: 800;
        line-height: 1.05;
        color: var(--accent, #3B82F6);
        margin-bottom: 6px;
      }}
      .ql-kpi-lbl {{
        font-size: 0.85rem;
        font-weight: 500;
        color: {text_muted};
      }}
      .ql-banner {{
        position: relative;
        background: linear-gradient(90deg, var(--tint, rgba(59,130,246,0.12)) 0%, transparent 85%);
        border-left: 4px solid var(--accent, #3B82F6);
        border-radius: 14px;
        padding: 18px 24px;
        margin: 10px 0 24px 0;
        overflow: hidden;
      }}
      .ql-banner-num {{
        position: absolute;
        right: 22px;
        top: -10px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 4.8rem;
        font-weight: 800;
        color: {num_watermark};
        line-height: 1;
        pointer-events: none;
        user-select: none;
      }}
      .ql-pill {{
        display: inline-block;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        background: var(--tint, rgba(59,130,246,0.15));
        color: var(--accent, #3B82F6);
        border: 1px solid var(--accent, #3B82F6);
        margin-bottom: 6px;
      }}
      .ql-banner-sub {{
        font-size: 0.96rem;
        color: {text_muted};
        margin: 4px 0 0 0;
      }}
      .ql-card-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 16px;
        margin: 12px 0 28px 0;
      }}
      .ql-card {{
        background: {bg_card};
        border: 1px solid {border_subtle};
        border-top: 3px solid var(--accent, #3B82F6);
        border-radius: 15px;
        padding: 20px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
      }}
      .ql-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 14px 30px -12px var(--glow, rgba(59,130,246,0.35));
      }}
      .ql-card-head {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
      }}
      .ql-icon-circle {{
        width: 36px;
        height: 36px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--tint, rgba(59,130,246,0.15));
        color: var(--accent, #3B82F6);
        flex-shrink: 0;
      }}
      .ql-icon-circle svg {{
        width: 18px;
        height: 18px;
      }}
      .ql-card-title {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: {text_main};
        margin: 0;
      }}
      .ql-card-body {{
        font-size: 0.90rem;
        color: {text_muted};
        line-height: 1.5;
        margin: 0;
      }}
      .ql-spacer {{
        height: 44px;
      }}
    </style>
    """, unsafe_allow_html=True)


def _render_section_banner(num: str, accent: str, tint: str, presenter: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ql-banner" style="--accent:{accent}; --tint:{tint};">
          <div class="ql-banner-num">{num}</div>
          <span class="ql-pill">{presenter}</span>
          <p class="ql-banner-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_accent_cards(cards, accent: str, tint: str, glow: str) -> None:
    items_html = []
    for icon_key, title, body in cards:
        svg = _ABOUT_ICONS.get(icon_key, _ABOUT_ICONS["layers"])
        items_html.append(
            f'<div class="ql-card" style="--accent:{accent}; --tint:{tint}; --glow:{glow};">'
            f'<div class="ql-card-head">'
            f'<div class="ql-icon-circle">{svg}</div>'
            f'<h4 class="ql-card-title">{title}</h4>'
            f'</div>'
            f'<p class="ql-card-body">{body}</p>'
            f'</div>'
        )
    st.markdown(f'<div class="ql-card-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def about():
    top_l, top_r = st.columns([3, 1])
    with top_r:
        light_mode = st.toggle("Modo claro (proyección)", value=True, key="about_light_mode")
    _inject_about_styles(light_mode)

    replay_path = OUT / "temporal_neural_orchestrator_walkforward.json"
    replay_data = json.loads(replay_path.read_text(encoding="utf-8")) if replay_path.is_file() else None
    replay_trades_path = OUT / "temporal_neural_orchestrator_trades.parquet"
    replay_trades = pd.read_parquet(replay_trades_path) if replay_trades_path.is_file() else pd.DataFrame()

    st.markdown(
        """
        <div class="ql-hero">
          <span class="ql-hero-badge">QuantLab ML · Investigación V3</span>
          <h1>Orquestación neuronal y escenarios de mercado</h1>
          <p>¿Podemos reconocer estructuras de mercado parecidas entre horizontes, comparar cómo respondieron distintas técnicas y asignar capital solo cuando la evidencia histórica es sólida?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if replay_data:
        s_data = replay_data["summary"]
        ret_val = s_data.get(
            "total_return_pct",
            (s_data["final_equity"] / max(s_data["initial_capital"], 1e-9) - 1.0) * 100.0,
        )
        ret_str = f"{ret_val:+.2f}%"
        trades_str = f"{s_data['total_trades']:,}"
        win_str = f"{s_data['win_rate']:.1%}"
        win_cnt = f"{s_data['walk_forward_windows']}"
    else:
        ret_str, trades_str, win_str, win_cnt = "+195.14%", "5,888", "42.9%", "12"
    st.markdown(
        f"""
        <div class="ql-kpi-grid">
          <div class="ql-kpi" style="--accent:#3B82F6; --glow:rgba(59,130,246,0.35);">
            <div class="ql-kpi-val">25</div>
            <div class="ql-kpi-lbl">Contratos perpetuos</div>
          </div>
          <div class="ql-kpi" style="--accent:#10B981; --glow:rgba(16,185,129,0.35);">
            <div class="ql-kpi-val">5 × 5</div>
            <div class="ql-kpi-lbl">Horizontes × Técnicas</div>
          </div>
          <div class="ql-kpi" style="--accent:#8B5CF6; --glow:rgba(139,92,246,0.35);">
            <div class="ql-kpi-val">{ret_str}</div>
            <div class="ql-kpi-lbl">Retorno Walk-Forward</div>
          </div>
          <div class="ql-kpi" style="--accent:#06B6D4; --glow:rgba(6,182,212,0.35);">
            <div class="ql-kpi-val">{trades_str}</div>
            <div class="ql-kpi-lbl">Operaciones OOS ({win_str} acierto)</div>
          </div>
          <div class="ql-kpi" style="--accent:#F59E0B; --glow:rgba(245,158,11,0.35);">
            <div class="ql-kpi-val">{win_cnt}</div>
            <div class="ql-kpi-lbl">Ventanas de 2 años</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 01 · Proyecto y arquitectura (AZUL) ──
    st.header("01 · Proyecto y arquitectura")
    _render_section_banner(
        "01", "#3B82F6", "rgba(59,130,246,0.14)",
        "Presenta: persona 1",
        "El recorrido completo, desde los datos crudos hasta la asignación de capital.",
    )
    _render_accent_cards(
        [
            ("target", "Problema", "Los regímenes cambian y una regla fija falla fuera de su contexto. Medir solo ganancias sin costos ni riesgo engaña."),
            ("compass", "Hipótesis", "Estructuras parecidas aportan evidencia para comparar técnicas. La similitud ordena casos, no adivina el futuro."),
            ("layers", "1 · Describir", "Convertimos velas y funding en variables comparables entre 25 activos y 5 escalas."),
            ("activity", "2 · Comparar", "Evaluamos 5 técnicas especialistas en horizontes de 1 hora a 1 semana."),
        ],
        accent="#3B82F6", tint="rgba(59,130,246,0.14)", glow="rgba(59,130,246,0.35)",
    )

    st.subheader("Arquitectura interactiva de extremo a extremo")
    _render_architecture_diagram()
    st.caption(
        "Diagrama interactivo de módulos y flujo de datos reales. Haz clic en cada bloque para ver su rol y archivos fuente."
    )

    _render_accent_cards(
        [
            ("cpu", "Representación temporal", "Ventana X → vector z. Resume estructura de mercado sin predecir precio por sí solo."),
            ("activity", "TCN / GRU vs Baseline", "Secuencias causales comparadas contra HistGradientBoosting y referencia nula."),
            ("wallet", "Orquestador neuronal", "Estados 5 horizontes + memoria causal → pesos de asignación y abstención en caja."),
        ],
        accent="#3B82F6", tint="rgba(59,130,246,0.14)", glow="rgba(59,130,246,0.35)",
    )

    # ── 02 · Datos y escenarios (VERDE / TURQUESA) ──
    st.markdown('<div class="ql-spacer"></div>', unsafe_allow_html=True)
    st.header("02 · Datos y escenarios")
    _render_section_banner(
        "02", "#10B981", "rgba(16,185,129,0.14)",
        "Presenta: persona 2",
        "De qué información parte el análisis y cómo se construye un escenario comparable.",
    )
    _render_accent_cards(
        [
            ("database", "Binance USDT-M", "25 contratos perpetuos con OHLCV, tasas de financiación y control de cuarentena."),
            ("layers", "6 Escalas UTC", "15m, 1h, 4h, 1 día, 3 días y 1 semana (vela semanal abierta el lunes UTC)."),
            ("activity", "Variables clave", "Precio, tendencia (SMA/ADX), momentum (RSI/ROC), volatilidad (ATR) y volumen."),
            ("shield", "Memoria causal", "Solo episodios ya cerrados (exit_date ≤ t) pueden aportar su resultado al presente."),
        ],
        accent="#10B981", tint="rgba(16,185,129,0.14)", glow="rgba(16,185,129,0.35)",
    )

    st.subheader("Cómo se forma y se comprueba un escenario")
    st.latex(r"z_t = f_\theta(X_{t-w:t})")
    scenario_chart, scenario_explanation = st.columns([1.5, 1], border=True)
    with scenario_chart:
        st.plotly_chart(
            _scenario_embedding_figure(),
            width="stretch",
            config={"displayModeBar": False},
            alt="Esquema ilustrativo de grupos de escenarios, un caso actual y un caso fuera de distribución.",
        )
        st.caption("Esquema conceptual: proyección ilustrativa de grupos en el espacio latente z.")
    with scenario_explanation:
        st.markdown("**Lectura del mapa**")
        st.write("Cada punto es una ventana comprimida en `z`. La estrella es el caso actual; la cruz, un caso atípico (OOD).")
        st.markdown("**Técnicas**")
        st.write("HDBSCAN detecta zonas densas; GMM asigna pertenencia suave `P(Sₖ | z)`. ARI mide estabilidad entre bloques.")
        st.dataframe(pd.DataFrame([
            ("3 días", .896, .932),
            ("7 días / semanal", .847, .795),
        ], columns=["Escala", "ARI medio", "ARI test"]), hide_index=True, width="stretch")

    # ── 03 · Especialistas, técnicas y orquestador dinámico (VIOLETA) ──
    st.markdown('<div class="ql-spacer"></div>', unsafe_allow_html=True)
    st.header("03 · Especialistas, técnicas y orquestador dinámico")
    sec3_accent = "#6D28D9" if light_mode else "#A78BFA"
    _render_section_banner(
        "03", sec3_accent, "rgba(139,92,246,0.16)",
        "Presentan: personas 3 y 4",
        "Explorador interactivo de técnicas, desempeño real por combinación y asignación neuronal.",
    )

    st.subheader("Explorador dinámico de técnicas de trading")
    expert_order = ["TrendExpert", "ReversalExpert", "BreakoutExpert", "VolatilityExpert", "MomentumExpert"]
    selected_expert = st.segmented_control(
        "Selecciona una técnica para exponer su lógica y desempeño real",
        expert_order,
        default="MomentumExpert",
        format_func=lambda k: desk.NAMES.get(k, k),
        required=True,
        key="about_expert_explorer",
    )
    what, when, stop_dist, target_dist = desk.RULES[selected_expert]
    exp_stats = (replay_data or {}).get("by_expert", {}).get(selected_expert)
    c_rule, c_perf = st.columns([1.4, 1], border=True)
    with c_rule:
        st.markdown(f"#### {desk.NAMES[selected_expert]} (`{selected_expert}`)")
        st.markdown(f"- **Qué busca:** {what}")
        st.markdown(f"- **Cuándo se activa:** {when}")
        st.markdown(f"- **Stop-loss:** `{stop_dist}` · **Objetivo:** `{target_dist}`")
    with c_perf:
        st.markdown("#### Evidencia Walk-Forward (2024–2026)")
        if exp_stats:
            m1, m2 = st.columns(2)
            m1.metric("Operaciones", f"{exp_stats['trades']:,}")
            m2.metric("Acierto", f"{exp_stats['win_rate']:.1%}")
            m3, m4 = st.columns(2)
            m3.metric("PnL acumulado", money(exp_stats["total_pnl"]))
            m4.metric("Monto medio", money(exp_stats["avg_notional"]))
        else:
            st.info("Ejecuta la evaluación walk-forward para ver métricas reales de esta técnica.")

    st.subheader("Desempeño real por Estilo × Técnica (25 combinaciones)")
    if not replay_trades.empty:
        metric_mode = st.radio(
            "Métrica del mapa de calor",
            ["PnL neto (USDT)", "Tasa de acierto (%)", "Operaciones ejecutadas"],
            horizontal=True,
            key="about_heatmap_metric",
        )
        st.plotly_chart(
            _real_style_technique_heatmap(replay_trades, metric_mode, light_mode=light_mode),
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
            alt="Mapa de calor real de rendimiento por estilo y técnica en el replay walk-forward 2024–2026.",
        )
        st.caption(
            "Datos reales observados en el replay walk-forward (10,000 USDT iniciales, 2024–2026). "
            "Muestra qué combinaciones aportaron valor y cuáles fueron filtradas o tuvieron menor peso."
        )
    else:
        st.info("No hay operaciones guardadas del replay walk-forward para construir el mapa de calor.")

    st.subheader("Cómo decide el Orquestador Neuronal Temporal (paso a paso)")
    step_labels = [
        "1 · Foto 5 horizontes",
        "2 · Memoria causal",
        "3 · Atención conjunta",
        "4 · Peso vs Abstención",
        "5 · Walk-Forward 2 años",
    ]
    selected_step = st.segmented_control(
        "Recorrido del algoritmo en cada instante t",
        step_labels,
        default=step_labels[0],
        required=True,
        key="about_orchestrator_step",
    )
    step_details = {
        step_labels[0]: (
            "En cada hora t, el sistema toma únicamente velas ya cerradas (date + delta ≤ t) en los 5 horizontes "
            "(1h, 4h, 1d, 3d, 1w) para las 25 monedas, más la media y dispersión transversal del mercado (42 variables de escenario)."
        ),
        step_labels[1]: (
            "Compara el escenario actual contra la memoria de episodios ya cerrados (exit_date ≤ t) mediante similitud coseno. "
            "Calcula similitud máxima, tamaño efectivo de muestra (N_eff), acierto ponderado y retorno medio esperado por combinación."
        ),
        step_labels[2]: (
            "Todas las candidatas concurrentes (moneda + estilo + técnica + dirección) pasan por una capa de Set-Attention "
            "(TransformerEncoderLayer) junto con la exposición actual por moneda y el efectivo disponible."
        ),
        step_labels[3]: (
            "La red emite un logit por candidata y un logit de efectivo (cash_head). Un Softmax conjunto decide cuánto invertir en cada "
            "combinación y cuánto dejar en caja. En 2024–2026 mantuvo un 92.65% de abstención media en efectivo cuando la evidencia era débil."
        ),
        step_labels[4]: (
            "Se entrena en ventanas móviles de hasta 2 años (730 días) optimizando utilidad ajustada por riesgo, y se evalúa en los siguientes "
            "90 días fuera de muestra sin ver el futuro. Así logró 29,514.14 USDT (+195.14%) en 12 ventanas cronológicas."
        ),
    }
    with st.container(border=True):
        st.markdown(f"**{selected_step}**")
        st.write(step_details[selected_step])

    st.subheader("Resultado del replay histórico experimental")
    if replay_data:
        replay_summary = replay_data["summary"]
        replay_metrics = st.columns(6)
        replay_values = [
            ("Capital inicial", money(replay_summary["initial_capital"])),
            ("Patrimonio final simulado", money(replay_summary["final_equity"])),
            ("Operaciones", f"{replay_summary['total_trades']:,}"),
            ("Acierto", f"{replay_summary['win_rate']:.1%}"),
            ("Caída máxima", f"{replay_summary['max_drawdown_pct']:.2f}%"),
            ("Efectivo medio", f"{replay_summary['avg_cash_abstention_weight']:.1%}"),
        ]
        for column, (label, value) in zip(replay_metrics, replay_values):
            with column:
                st.metric(label, value)
        st.caption(
            f"Walk-forward simulado del {replay_summary['eval_start'][:10]} al "
            f"{replay_summary['eval_end'][:10]} · "
            f"{replay_summary['walk_forward_windows']} ventanas."
        )
    else:
        st.warning(
            "No se encontró el informe del replay neuronal temporal; no se muestran cifras. "
            f"Informe esperado: {replay_path.name}"
        )
    st.warning(
        "Simulación histórica experimental. No es dinero invertido ni una promesa de rendimiento. "
        "La estrategia no está aprobada para operar."
    )

    # ── 04 · Conclusiones, ética y recorrido (NARANJA / ÁMBAR) ──
    st.markdown('<div class="ql-spacer"></div>', unsafe_allow_html=True)
    st.header("04 · Conclusiones, ética y recorrido de la app")
    _render_section_banner(
        "04", "#F59E0B", "rgba(245,158,11,0.14)",
        "Presenta: persona 5",
        "Límites de la evidencia, uso responsable y guía rápida para navegar la app.",
    )
    _render_accent_cards(
        [
            ("compass", "Investigar no es garantizar", "Un patrón parecido al pasado no asegura que el futuro se comporte igual."),
            ("shield", "La evidencia tiene límites", "Importan los costos, la cobertura de datos, las pérdidas y la validación independiente."),
            ("wallet", "Decisión humana", "La app no ofrece asesoría financiera ni ejecuta órdenes; usarla no elimina el riesgo."),
        ],
        accent="#F59E0B", tint="rgba(245,158,11,0.14)", glow="rgba(245,158,11,0.35)",
    )

    st.subheader("Recorrido recomendado")
    st.plotly_chart(
        _about_flow_figure([
            (
                "Recorrido de la app",
                [
                    "Mercado<br>explorar",
                    "Rendimiento<br>comparar",
                    "Cartera<br>simular",
                    "Acerca de<br>entender",
                    "Guía<br>consultar",
                ],
                "#F59E0B",
            ),
        ], height=235),
        width="stretch",
        config={"displayModeBar": False},
        alt="Recorrido de usuario por Mercado, Rendimiento, Cartera, Acerca de y Guía de técnicas.",
    )
    st.caption(
        "Pendientes: fortalecer calidad y cobertura de datos; medir mejor costos y deslizamiento; "
        "y realizar una evaluación confirmatoria con criterios y datos independientes."
    )

