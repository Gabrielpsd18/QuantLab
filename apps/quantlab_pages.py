"""Research views and plain-language project documentation for QuantLab ML."""

from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.feature_engine.labels import HORIZON_WINDOWS
from src.validation.splits import DEFAULT_WALK_FORWARD_FOLDS


STAGE_GUIDE = (
    ("1", "Datos de mercado", "Reunimos precios diarios de criptomonedas y revisamos si hay fechas faltantes o valores inválidos.", None),
    ("2", "Indicadores", "Convertimos los precios en medidas sencillas, como cuánto se mueve una moneda o si mantiene una tendencia.", None),
    ("2b", "Pruebas con el pasado", "Simulamos operaciones y anotamos qué ocurrió. Separamos los datos por fecha para que las pruebas usen precios que el modelo aún no había visto.", "replay"),
    ("3", "Resumir los gráficos", "El programa resume cada tramo del gráfico en un conjunto corto de números para poder compararlo con otros.", "representation"),
    ("4", "Escenarios", "Agrupamos tramos que se parecen, como periodos de subidas, bajadas o poco movimiento.", "scenarios"),
    ("5", "Especialistas", "Cinco modelos estudian señales distintas. Los evaluamos en fechas posteriores a las que usaron para aprender.", "specialists"),
    ("6", "Orquestador", "Compara la evidencia de los especialistas y puede quedarse sin elegir a ninguno si los resultados no son suficientes.", "competence"),
)
STATUS_NAMES = {
    "complete": "Disponible",
    "running": "En curso",
    "pending": "Pendiente",
    "failed": "Interrumpido",
    "partial": "Parcial",
}
EXPERT_NAMES = {
    "TrendExpert": "Tendencia",
    "ReversalExpert": "Reversión",
    "BreakoutExpert": "Ruptura",
    "VolatilityExpert": "Volatilidad",
    "MomentumExpert": "Impulso",
}


def _palette() -> list[str]:
    return st.get_option("theme.chartCategoricalColors") or [
        "#41806A", "#337370", "#205060", "#19324D", "#121A36",
    ]


def _chart(figure: go.Figure, height: int, alt: str) -> None:
    figure.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=10, b=10),
        hoverlabel=dict(namelength=-1),
        font=dict(color=_palette()[3]),
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False}, alt=alt)


@st.cache_data(show_spinner=False, max_entries=32)
def _prices(path: Path, revision: int) -> pd.DataFrame:
    """Read prices, using the file modification time to refresh the cache."""
    return pd.read_csv(path, usecols=["date", "close"], parse_dates=["date"]).sort_values("date")


def _pair(path: Path) -> str:
    symbol = path.stem.removesuffix("_processed")
    return f"{symbol.removesuffix('USDT').rstrip('_')} / USDT"


def market(project: Path, run: Path, progress: dict | None) -> None:
    st.title("Mercado")
    st.caption("Explora el historial de precios que utiliza QuantLab ML.")
    root = project / "data" / "processed" / "crypto"
    assets = sorted(root.glob("*_processed.csv"))
    if not assets:
        st.info("El historial aparecerá aquí cuando estén disponibles los datos procesados.")
        return

    start = next((i for i, path in enumerate(assets) if path.stem == "BTCUSDT_processed"), 0)
    left, right = st.columns([1, 2], vertical_alignment="bottom")
    asset = left.selectbox("Par de monedas", assets, index=start, format_func=_pair, key="market_asset")
    periods = {"1 mes": 30, "3 meses": 90, "1 año": 365, "Todo": None}
    period = right.segmented_control("Periodo", periods, default="3 meses") or "3 meses"
    history = _prices(asset, asset.stat().st_mtime_ns).dropna()
    if history.empty:
        st.info("Este par aún no tiene cierres disponibles.")
        return

    days = periods[period]
    last = history.iloc[-1]
    shown = history if days is None else history.loc[history["date"].gt(last["date"] - pd.Timedelta(days=days))]
    first = shown.iloc[0]
    delta = last["close"] / first["close"] - 1 if first["close"] > 0 and len(shown) > 1 else None
    with st.container(border=True):
        st.subheader(_pair(asset))
        numbers = st.columns(3)
        numbers[0].metric("Último cierre", f"{last['close']:,.6g} USDT")
        numbers[1].metric("Cambio en el periodo", f"{delta:+.2%}" if delta is not None else "—")
        numbers[2].metric("Última fecha del archivo", last["date"].strftime("%d/%m/%Y"))
        figure = go.Figure(go.Scatter(
            x=shown["date"], y=shown["close"], mode="lines" if len(shown) > 1 else "markers",
            line=dict(color=_palette()[1], width=2.5),
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:,.6g} USDT<extra></extra>",
        ))
        figure.update_xaxes(showgrid=False, title=None)
        figure.update_yaxes(title="USDT", zeroline=False)
        _chart(figure, 352, f"Historial del precio de cierre para {_pair(asset)}")
    st.caption("Fuente: archivos locales de precios diarios de Binance. El gráfico muestra valores históricos.")
    st.divider()
    from apps.market_analysis import analyze_asset

    analyze_asset(project, run, progress, asset.stem.removesuffix("_processed"))


def _historical_or_wait(progress: dict | None, stage: str, description: str) -> bool:
    if progress is None:
        st.caption("Resultados históricos de la versión anterior a las correcciones.")
        return True
    status = progress["stages"].get(stage)
    if status != "complete":
        text = STATUS_NAMES.get(status, "Pendiente")
        st.info(f"{description} · {text}. Puedes seleccionar «Históricos» en la barra lateral para consultar la versión anterior.")
        return False
    return True


def _period_label(value: str) -> str:
    return next((fold.validation_start[:4] for fold in DEFAULT_WALK_FORWARD_FOLDS if fold.fold_id == value), value)


def scenarios(run: Path, progress: dict | None) -> None:
    st.title("Escenarios")
    st.caption("Situaciones del mercado que el programa reconoció por su parecido.")
    if not _historical_or_wait(progress, "scenarios", "Nuevos catálogos"):
        return
    root = run / "data" / "scenarios"
    folds = sorted(path for path in root.glob("fold_*") if any(path.glob("window_*/scenario_registry.json")))
    if not folds:
        st.info("Los escenarios aparecerán cuando esté listo el catálogo.")
        return
    a, b = st.columns(2)
    fold = a.selectbox("Periodo evaluado", folds, format_func=lambda path: _period_label(path.name.removeprefix("fold_")))
    windows = sorted(
        (path for path in fold.glob("window_*") if (path / "scenario_registry.json").is_file()),
        key=lambda path: int(path.name.removeprefix("window_")),
    )
    window = b.selectbox("Días observados por tramo", windows, format_func=lambda path: path.name.removeprefix("window_"))
    registry = json.loads((window / "scenario_registry.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame([
        {"Situación": item["nombre_interpretado"], "Días que suele durar": float(item["duracion_media"]),
         "Resultado de la prueba": "Cumplió el criterio" if item["es_valido_oos"] else "Evidencia insuficiente"}
        for item in registry["scenarios"].values()
    ])
    if rows.empty:
        st.info("El catálogo de este periodo aún no contiene situaciones reconocidas.")
        return
    st.dataframe(rows, hide_index=True, width="stretch", alt="Situaciones reconocidas y resultado en fechas posteriores")
    st.caption("La prueba comprueba si la situación conservó valor informativo en fechas posteriores.")


def specialists(run: Path, progress: dict | None) -> None:
    st.title("Especialistas")
    st.caption("Compara los cinco modelos que estudian maneras distintas en que cambia el precio.")
    if not _historical_or_wait(progress, "specialists", "Nuevos resultados de especialistas"):
        return
    path = run / "reports" / "experts" / "specialist_walk_forward_v2.csv"
    if not path.is_file():
        st.info("Los resultados aparecerán cuando termine la evaluación de los modelos.")
        return
    frame = pd.read_csv(path)
    if frame.empty:
        st.info("Todavía no hay resultados para comparar.")
        return
    a, b, c = st.columns(3)
    fold = a.selectbox("Periodo evaluado", sorted(frame["fold_id"].unique()), format_func=_period_label)
    horizon = b.selectbox("Días de evaluación", sorted(HORIZON_WINDOWS))
    labels = {"validation": "Activos habituales", "reserved_validation": "Activos reservados"}
    partition = c.selectbox("Grupo de activos", sorted(frame["partition"].unique()), format_func=lambda key: labels.get(key, key))
    shown = frame.loc[
        frame["fold_id"].eq(fold) & frame["horizon_days"].eq(horizon) & frame["partition"].eq(partition),
        ["expert", "n_episodes", "hit_rate", "mean_R"],
    ].copy()
    if shown.empty:
        st.info("No hay resultados para esta combinación. Prueba otro periodo, grupo o número de días.")
        return
    shown["expert"] = shown["expert"].map(EXPERT_NAMES).fillna(shown["expert"])
    shown.columns = ["Especialista", "Operaciones evaluadas", "Proporción con ganancia", "Resultado medio (R)"]
    st.dataframe(
        shown, hide_index=True, width="stretch",
        column_config={"Proporción con ganancia": st.column_config.NumberColumn(format="percent"),
                       "Resultado medio (R)": st.column_config.NumberColumn(format="%.3f")},
        alt="Resultados de los especialistas para el filtro seleccionado",
    )
    st.caption("1 R equivale al riesgo previsto para una operación. Un espacio vacío indica que no hubo un resultado evaluable.")


def about(progress: dict | None) -> None:
    st.title("Acerca de")
    st.write(
        "QuantLab ML es un proyecto de investigación que usa precios históricos de criptomonedas "
        "para reconocer situaciones parecidas y estudiar qué señales funcionaron en cada una."
    )
    records = []
    for number, label, _, key in STAGE_GUIDE:
        status = progress["stages"].get(key, "pending") if progress and key else (
            "partial" if key == "competence" else "complete"
        )
        if progress and key == "replay" and status == "complete" and progress["stages"].get("journal") != "complete":
            status = "partial"
        records.append({
            "Etapa": number, "Parte del proyecto": label,
            "Estado": STATUS_NAMES[status],
        })
    title = "Avance de la ejecución seleccionada" if progress else "Estado de la versión histórica"
    st.subheader(title)
    table = pd.DataFrame(records)
    counts = table["Estado"].value_counts().rename_axis("Estado").reset_index(name="Etapas")
    colors = dict(zip(
        ["Disponible", "En curso", "Parcial", "Interrumpido", "Pendiente"],
        _palette(),
    ))
    fig = px.bar(
        counts, x="Estado", y="Etapas", color="Estado", color_discrete_map=colors,
        category_orders={"Estado": [label for label in colors if label in counts["Estado"].values]},
        text="Etapas",
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Número de etapas", dtick=1, rangemode="tozero")
    fig.update_traces(textposition="outside", cliponaxis=False)
    _chart(fig, 235, "Cantidad de etapas en cada estado")
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={"Etapa": st.column_config.TextColumn(width="small"),
                       "Estado": st.column_config.TextColumn(width="small")},
        alt="Estado de cada etapa de desarrollo hasta el orquestador",
    )
    st.subheader("Qué hace cada etapa")
    labels = {number: name for number, name, _, _ in STAGE_GUIDE}
    stage = st.selectbox("Etapa", tuple(labels), format_func=lambda number: f"{number} · {labels[number]}")
    st.write(next(description for number, _, description, _ in STAGE_GUIDE if number == stage))
    if progress:
        steps = (
            ("replay", "Simulación"), ("specialists", "Entrenamiento de especialistas"),
            ("representation", "Resumen de gráficos"), ("scenarios", "Catálogos de escenarios"),
            ("journal", "Registro de casos"), ("competence", "Selección de especialistas"),
        )
        with st.expander("Ver el orden del recálculo"):
            st.dataframe(
                [{"Tarea": label, "Estado": STATUS_NAMES[progress["stages"].get(key, "pending")]}
                 for key, label in steps],
                hide_index=True, width="stretch", alt="Secuencia de tareas del recálculo",
            )
    st.caption("El estado muestra qué resultados están disponibles para revisar. La etapa 6 puede abstenerse si la evidencia es insuficiente.")
