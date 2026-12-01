# Segmentación de datos entre Streamlit y el backend

QuantLab ML usa una interfaz Streamlit y un motor Python en el mismo proyecto. Hoy, Streamlit llama a funciones de Python y algunas vistas leen directamente archivos CSV o JSON. La segmentación de este documento define qué datos necesita cada vista para que la interfaz pueda conservar sus pantallas aunque cambie la forma de almacenar los resultados.

## Flujo actual

```mermaid
flowchart LR
    A["Usuario elige moneda, periodo o ejecución"] --> B["Interfaz Streamlit · app.py y apps/"]
    B --> C["Lectura, predicciones y cálculos · Python"]
    C --> D["Precios, indicadores, escenarios, modelos y progreso locales"]
    D --> C
    C --> B
    B --> E["Gráficos, tablas y avisos"]
```

La interfaz recoge los filtros y muestra los resultados. El backend identifica los datos que coinciden con esos filtros, valida su procedencia y calcula el ranking y los retornos. Los archivos son parte del almacenamiento del backend. Sus rutas y formatos no necesitan formar parte de la respuesta pública.

## Segmentos y consultas

Los nombres de consulta de la tabla describen el contrato de referencia. En la implementación actual, estas responsabilidades están repartidas entre las funciones que se indican más abajo.

| Segmento | La interfaz envía | El backend devuelve | Dónde se usa |
|---|---|---|---|
| Mercado | Símbolo y rango de fechas | Lista de monedas disponibles o serie ordenada con fecha, precio de cierre y moneda de cotización | Selector y gráfico principal |
| Escenario | Símbolo, horizonte y ejecución | Id del escenario, nombre, fecha evaluada, inicio del tramo, pliegue y marca de estructura desconocida | Panel de la moneda y gráfico del escenario |
| Especialistas | Símbolo, horizonte, escenario o fecha y ejecución | Especialista, estrategia, estado de la señal, dirección, probabilidad calibrada, mínimo de equilibrio y fecha efectiva de la predicción | Lista ordenada y detalle del especialista |
| Técnica | Técnica, símbolo y rango de fechas | Nombre, explicación, nombres de series y puntos del indicador para esas fechas | Gráfico del especialista y guía |
| Retornos | Horizonte, pliegue, escenario, moneda, dirección y ejecución | Operaciones cerradas, ganancias, pérdidas, balance y retorno medio por especialista y estrategia, con el escenario cuando se pide el desglose | Ganancias y pérdidas |
| Simulación | Parámetros del plan o ejecución | Estado de cierre, motivo, resultado en R y resumen por tipo de episodio | Simulador |
| Orquestador | Ejecución, pliegue, horizonte y escenario | Decisión o abstención, especialistas elegidos cuando proceda y evidencia de la matriz de competencia | Orquestador |
| Progreso | Identificador de ejecución | Estado de cada paso, último día usado por la ejecución y paso fallido cuando exista | Acerca de y selector de resultados |

## Campos compartidos

| Campo | Significado y formato |
|---|---|
| `symbol` | Identificador del archivo o catálogo, por ejemplo `BTCUSDT`. Se resuelve contra la lista de monedas disponible. |
| `horizon_days` | Horizonte permitido de 7, 14, 30 o 90 días. Las ventanas asociadas son de 30, 60, 60 y 120 días, respectivamente. |
| `run_id` | Identificador de la ejecución corregida. La referencia histórica usa `null` con procedencia `historical`. |
| `fold_id` | Tramo de evaluación. F1 corresponde a 2021, F2 a 2022, F3 a 2023 y F4 a 2024. |
| `partition` | Grupo de datos de evaluación, `validation` o `reserved_validation`. |
| `scenario_id` | Identificador local al catálogo. Para identificar un escenario se necesita también la ejecución, el pliegue y el tamaño de ventana. |
| `scenario_date` y `prediction_date` | Fechas diarias UTC en formato `YYYY-MM-DD`. Se comunican por separado porque la última señal disponible puede ser anterior al último escenario. |
| `p_exito` | Probabilidad de que el plan del especialista tenga un resultado positivo. Se comunica como decimal de 0 a 1 y se presenta como porcentaje. Usa `null` cuando no hay una estimación comparable. |
| `episode_return_R` | Resultado simulado en unidades de riesgo de cada operación. El balance agregado suma esos resultados tras costos. |

## Ejemplo de intercambio

Este ejemplo ilustrativo muestra cómo puede viajar el análisis de una moneda en una sola respuesta, con los datos de cada sección agrupados. Los números son de ejemplo.

**Petición de la interfaz**

```json
{
  "symbol": "BTCUSDT",
  "horizon_days": 7,
  "run_id": null
}
```

**Respuesta del backend**

```json
{
  "schema_version": 1,
  "status": "ready",
  "symbol": "BTCUSDT",
  "horizon_days": 7,
  "fold_id": "F4",
  "partition": "reserved_validation",
  "scenario": {
    "source": "historical",
    "id": 2,
    "name": "Compresión del rango",
    "date": "2024-12-31",
    "window_days": 30,
    "is_ood": false
  },
  "predictions": {
    "source": "historical",
    "date": "2024-12-20",
    "is_fallback": true,
    "items": [
      {
        "expert": "BreakoutExpert",
        "technique": "breakout",
        "playbook_state": "disparado",
        "direction": "largo",
        "p_exito": 0.62,
        "p_equilibrio": 0.48
      }
    ]
  },
  "historical_returns": {
    "source": "historical",
    "unit": "R",
    "items": [
      {
        "expert": "BreakoutExpert",
        "technique": "breakout",
        "operations": 40,
        "gains": 30.5,
        "losses": -18.5,
        "net": 12.0,
        "mean": 0.3
      }
    ]
  }
}
```

## Reglas de la frontera

- **Coincidencia de datos.** Las predicciones se enlazan con escenarios por símbolo, fecha y partición, dentro del pliegue y horizonte solicitados. Un mismo número de escenario puede significar algo diferente en otro catálogo.
- **Procedencia por segmento.** El escenario y el retorno pueden provenir del archivo histórico mientras que la predicción se calcula con los modelos de una ejecución corregida. Guarda el origen de cada segmento. Cuando el origen es `corrected_run`, incluye el `run_id` de ese segmento.
- **Ranking.** Solo se ordenan por probabilidad las señales activas con dirección larga o corta y probabilidad calibrada. Una señal anterior conserva su propia fecha. Un escenario desconocido mantiene su marca, incluso si un modelo devuelve una estimación.
- **Retornos.** Agrega episodios operados y cerrados. `gains` suma valores positivos, `losses` suma valores negativos y `net` es la suma de ambos. La unidad R permite comparar episodios, incluidos los que se solapan. El retorno se atribuye a la estrategia completa del especialista.
- **Datos faltantes.** Devuelve `null` para una cifra sin estimación, `[]` para una lista sin filas y `0` para una medición que realmente vale cero. El backend conserva suficiente contexto para que Streamlit explique la diferencia.

| Estado de respuesta | Acción de la interfaz |
|---|---|
| `ready` | Muestra los segmentos disponibles y sus fechas. |
| `pending` | Indica qué paso de la ejecución debe terminar para publicar datos. |
| `empty` | Indica que no hay resultados para esos filtros. Permite elegir otra combinación. |
| `invalid_input` | Señala el filtro inválido sin intentar calcular el resultado. |
| `error` | Muestra un aviso de lectura o cálculo, con un código útil para diagnosticarlo. |

Estos estados se refieren a la consulta. La decisión `abstain` del orquestador es un resultado del análisis y puede venir en una respuesta `ready`.

## Correspondencia con el código actual

| Responsabilidad | Ubicación |
|---|---|
| Navegación y selección de vista | [app.py](../app.py) |
| Mercado, catálogos, métricas de especialistas y avance | [apps/quantlab_pages.py](../apps/quantlab_pages.py) |
| Lectura y cruce de predicciones y escenarios, ranking y retornos | [src/evaluation/market_explorer.py](../src/evaluation/market_explorer.py) |
| Predicción local y presentación de resultados por activo | [apps/market_analysis.py](../apps/market_analysis.py) |
| Catálogo y explicaciones de técnicas | [Registro de técnicas](../src/feature_engine/technique_registry.py) y [Guía](../apps/technique_guide.py) |
| Lectura del estado de la ejecución | [src/validation/v2_rebuild.py](../src/validation/v2_rebuild.py) |
| Decisiones del orquestador | [src/meta_model/arbitration.py](../src/meta_model/arbitration.py) |

El JSON ejemplifica el contrato para separar estas responsabilidades. La comunicación actual se realiza por llamadas de Python dentro del proceso de Streamlit.
