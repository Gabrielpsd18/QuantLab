"""Read-only views for progress and evidence from the V2 rebuild."""

from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.forecasting.forecast_engine import ForecastRequest
from src.meta_model.arbitration import arbitrate_candidates
from src.meta_model.forecast import forecast_for_decision
from src.simulator import EpisodeSimulator, ExecutionCosts
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS
from src.validation.v2_rebuild import RUNS_ROOT, read_progress


BLOCKER_LABELS = {
    "episodios_insuficientes": "Episodios independientes insuficientes",
    "bloques_insuficientes": "Bloques temporales insuficientes",
    "intervalo_no_positivo": "Intervalo de rendimiento sin límite inferior positivo",
    "sin_ventaja_frente_a_referencias": "Sin ventaja sobre las referencias",
    "sin_significancia_ajustada": "Sin significancia ajustada",
}
DECISION_LABELS = {
    "scenario_ood": "Escenario fuera del soporte de entrenamiento",
    "sin_experto_factible": "Ningún experto habilitado para este escenario",
    "sin_distribucion_de_expertos": "Falta una distribución probabilística calibrada",
}


def select_run(project_root: Path) -> tuple[Path, dict | None]:
    st.sidebar.button("Actualizar estado", key="refresh_rebuild")
    runs = sorted((p.parent.name for p in RUNS_ROOT.glob("*/progress.json")), reverse=True)
    selection = st.sidebar.selectbox(
        "Resultados",
        [*runs, "Históricos"],
        format_func=_run_label,
        key="v2_results",
    )
    if selection == "Históricos":
        return project_root, None
    run = RUNS_ROOT / selection
    return run, read_progress(run)


def _run_label(value: str) -> str:
    try:
        date = datetime.strptime(value, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return value
    return f"Recálculo · {date.astimezone(ZoneInfo('America/Lima')):%d/%m %H:%M}"


def _replay_example() -> None:
    with st.expander("Probar el simulador con un ejemplo"):
        st.caption(
            "Datos sintéticos. Entrada a 100, stop y objetivo al 10 %, horizonte de siete días. "
            "El precio toca un nivel al día siguiente y la serie termina ahí."
        )
        direction = st.radio("Dirección", ("largo", "corto"), horizontal=True, key="replay_side")
        triggered = st.radio("Nivel alcanzado", ("Objetivo", "Stop"), horizontal=True, key="replay_level")
        goes_up = (direction == "largo") == (triggered == "Objetivo")
        high, low = (112.0, 99.0) if goes_up else (101.0, 88.0)
        dates = pd.date_range("2024-01-01", periods=2, tz="UTC")
        bars = pd.DataFrame({
            "date": dates, "open": [100.0, 100.0], "high": [101.0, high],
            "low": [99.0, low], "close": [100.0, 100.0],
        })

        class Plan:
            name = "Ejemplo"
            horizon_days = 7

            @staticmethod
            def evaluate_playbook(_row):
                return {
                    "estado": "disparado", "direccion": direction, "aplicabilidad": 1.0,
                    "invalidacion": 0.10, "objetivo": 0.10,
                }

        bars["symbol"] = "EJEMPLO"
        result = EpisodeSimulator(ExecutionCosts(5, 0, 2)).simulate_candidates(bars, Plan()).iloc[0]
        cols = st.columns(4)
        cols[0].metric("Salida", f'{result["exit_price"]:.2f}')
        cols[1].metric("Retorno bruto", f'{result["gross_return"]:+.2%}')
        cols[2].metric("Resultado tras costos", f'{result["episode_return_R"]:+.3f} R')
        cols[3].metric("Días hasta cierre", int(result["days_to_resolution"]))
        st.caption(
            f'MAE {result["MAE_R"]:+.2f} R · MFE {result["MFE_R"]:+.2f} R. '
            "En la vela de salida se usan la apertura y el precio de ejecución."
        )


def _decision_example(matrix: pd.DataFrame) -> None:
    with st.expander("Probar una decisión del orquestador"):
        st.caption("Candidato sintético evaluado contra la matriz seleccionada. El ejemplo no aporta una distribución de precios.")
        scenarios = sorted(matrix["scenario_id"].unique())
        scenario = st.selectbox("Escenario para el ejemplo", scenarios)
        experts = sorted(matrix.loc[matrix["scenario_id"].eq(scenario), "expert"].unique())
        expert = st.selectbox("Experto candidato", experts)
        probability = st.slider("Probabilidad de éxito del ejemplo", 0.0, 1.0, 0.6, 0.01)
        is_ood = st.checkbox("Simular escenario fuera de distribución")
        fold = str(matrix["target_fold_id"].iloc[0])
        date = next(spec.validation_start for spec in DEFAULT_WALK_FORWARD_FOLDS if spec.fold_id == fold)
        horizon = int(matrix["horizon_days"].iloc[0])
        decision = arbitrate_candidates(
            matrix, fold_id=fold, scenario_id=int(scenario), horizon_days=horizon, is_ood=is_ood,
            candidates=[{
                "expert": expert, "horizon_days": horizon, "state": "disparado",
                "direction": "largo", "applicability": 1.0, "p_exito": probability,
                "p_equilibrio": 0.5, "p_exito_calibrado": True,
                "plan": {"invalidation": 0.05, "target": 0.05},
            }],
        )
        result = forecast_for_decision(
            ForecastRequest(
                symbol="EJEMPLO", decision_date=pd.Timestamp(date, tz="UTC"),
                horizon_days=horizon, spot_price=100.0, orchestration_decision="abstain",
                scenario_id=int(scenario), is_ood=is_ood,
            ),
            decision,
        )
        st.write("**Arbitraje:** " + ("Abstención" if decision["decision"] == "abstain" else expert))
        st.write(f"**Salida del pronóstico:** {DECISION_LABELS.get(result.reason, result.reason or result.status)}")


def replay_overview(run: Path, progress: dict | None) -> None:
    st.title("Simulador")
    st.caption("Recrea operaciones con precios históricos y mide cómo habrían terminado.")
    replay_summary = run / "reports" / "replay_summary.csv"
    if not progress:
        st.info("Selecciona una ejecución corregida para ver los resultados de la simulación.")
    elif progress["stages"].get("replay") == "complete" and replay_summary.is_file():
        outcomes = pd.read_csv(replay_summary)
        totals = outcomes.groupby("outcome_status")["episodes"].sum()
        st.subheader("Resultados de la simulación")
        cols = st.columns(3)
        cols[0].metric("Casos analizados", f"{totals.sum():,}")
        cols[1].metric("Operaciones cerradas", f"{totals.get('resolved', 0):,}")
        cols[2].metric("Sin datos para cerrar", f"{totals.get('censored', 0) + totals.get('data_gap', 0):,}")
        with st.expander("Ver el desglose"):
            outcomes["outcome_status"] = outcomes["outcome_status"].replace({
                "resolved": "Cerrada", "censored": "Historial insuficiente",
                "data_gap": "Faltan precios", "not_actionable": "Sin señal de entrada",
                "not_executable": "Plan inviable",
            })
            st.dataframe(
                outcomes.rename(columns={
                    "horizon_days": "Horizonte (días)", "direction": "Dirección",
                    "outcome_status": "Estado", "episodes": "Registros",
                }),
                hide_index=True, width="stretch", alt="Resultados de las operaciones simuladas",
            )
    else:
        st.info("El resumen estará disponible al terminar la simulación de esta ejecución.")
    _replay_example()


def orchestrator_overview(run: Path, progress: dict | None) -> None:
    st.title("Orquestador")
    st.caption("Revisa en qué situaciones hay evidencia suficiente para elegir a un especialista.")
    if progress and progress.get("failed_script"):
        st.warning("La ejecución se interrumpió. El avance detallado está en Acerca de.")
    if not progress:
        st.warning("Matriz histórica. Corresponde a resultados obtenidos antes de las correcciones.")

    if progress and progress["stages"]["competence"] != "complete":
        st.info("La tabla de decisiones aparecerá al terminar el nuevo análisis de los especialistas y escenarios. Puedes seleccionar «Históricos» para consultar la versión anterior.")
        return
    paths = sorted((run / "experiments" / "meta_model" / "v2_competence").glob("competence_F*.csv"))
    if not paths:
        st.info("Esta ejecución aún no tiene una matriz de competencia.")
        return

    path = st.selectbox("Pliegue", paths, format_func=lambda p: p.stem.removeprefix("competence_"))
    matrix = pd.read_csv(path)
    horizons = sorted(matrix["horizon_days"].unique())
    selected = st.selectbox("Horizonte", horizons, format_func=lambda h: f"{h} días")
    scoped = matrix.loc[matrix["horizon_days"].eq(selected)]
    counts = scoped["status"].value_counts()
    cols = st.columns(3)
    for column, (key, label) in zip(cols, (
        ("factible", "Factibles"), ("no_factible", "Sin ventaja acreditada"),
        ("desconocido", "Evidencia insuficiente"),
    )):
        column.metric(label, int(counts.get(key, 0)))
    if not counts.get("factible", 0):
        st.info("El arbitraje se abstiene en las combinaciones de este pliegue y horizonte.")
    st.caption("La compuerta neuronal B está pendiente. A/C utiliza evidencias de la matriz y pesos iguales en el consenso.")

    experts = sorted(scoped["expert"].unique())
    active = st.multiselect("Especialistas", experts, default=experts)
    columns = ["expert", "scenario_id", "scenario_name", "n_independent", "cell_n_blocks",
               "cell_mean_R", "cell_ci_lower", "status"]
    shown = scoped.loc[scoped["expert"].isin(active), columns].copy()
    if "blocking_reasons" in scoped:
        shown["Motivos"] = scoped["blocking_reasons"].fillna("").map(
            lambda value: " · ".join(BLOCKER_LABELS.get(reason, reason) for reason in value.split("|") if reason)
        )
    else:
        st.caption("Los informes históricos solo registran el estado de cada celda.")
    st.dataframe(shown.rename(columns=dict(zip(columns, [
        "Especialista", "Escenario", "Descripción", "Episodios independientes",
        "Bloques", "R medio", "Límite inferior en R", "Estado",
    ]))), hide_index=True, width="stretch", alt="Celdas de competencia por especialista y escenario")
    _decision_example(scoped)



def overview(run: Path, progress: dict | None) -> None:
    """Keep the previous dashboard entrypoint usable."""
    replay_overview(run, progress)
    st.divider()
    orchestrator_overview(run, progress)
