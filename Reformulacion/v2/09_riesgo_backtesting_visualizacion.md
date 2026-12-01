# Módulo 09 — Riesgo, Backtesting y Visualización

## A. Risk Engine

- Stop loss y objetivos derivados de la **distribución predictiva** (cuantiles) y de la volatilidad (ATR), no de números fijos.
- Los niveles de **invalidación** y **objetivo** de los expertos con mayor peso en el orquestador (módulo 05, contrato de salida) son la referencia principal del stop y del objetivo.
- Tamaño de posición según incertidumbre y volatilidad (p. ej. volatility targeting, fracción de Kelly reducida).
- Reglas de no operar: predicción **OOD**, abstención del meta-modelo, probabilidad cerca del azar tras costos.
- Límites de exposición por activo y por correlación (las cripto se mueven en bloque con BTC).

## B. Backtesting Engine

- Ejecución realista: señal al cierre `t`, entrada en la **apertura de `t+1`**.
- Costos: comisiones, deslizamiento (*slippage*) y *spread*; sensibilidad a distintos niveles de costo.
- Solo trading **por escenarios validados** fuera de muestra.
- Sin look-ahead ni supervivencia (incluir activos delistados).
- Reportar: CAGR, Sharpe, Sortino, max drawdown, profit factor, número de operaciones, exposición, rendimiento por régimen.
- Comparar con buy & hold y con estrategias simples.
- Cuidado con el *backtest overfitting*: limitar el número de configuraciones probadas y registrarlas.

## B2. Replay Engine (v2)

- **Replay día a día:** revela una vela por vez; el experto actúa sobre datos hasta *t+k* (módulo 12).
- **Orden intra-vela:** si una vela toca stop y objetivo, regla del **caso peor**, resuelta con 4H cuando esté disponible.
- **Ejecución:** apertura de *t+1* más comisiones, *spread* y deslizamiento; stops en caídas bruscas con peor ejecución.
- **Ensayo en vivo:** último tramo (p. ej. los últimos 90 días del test final) corrido día a día con el diseño congelado.
- **Registro de revisiones** con fecha; sin redibujar con hindsight.

## C. Visualization Engine

El gráfico debe **explicar** la predicción, como ayuda visual de la técnica:

- Velas con **zonas de soporte y resistencia** detectadas (módulo 02).
- Resaltado de la **ventana analizada** (30, 60 o 120 velas según el horizonte) y duración del escenario.
- Etiqueta del escenario, probabilidad de pertenencia y bandera OOD.
- **Cono de proyección** con cuantiles P10–P90 por horizonte (7/14/30/90).
- Panel de **escenarios similares** (miniaturas de vecinos históricos y su resultado).
- Panel de **expertos y orquestador**: estado de cada experto (`inactivo`/`setup`/`disparado`), su peso, la celda de la matriz de competencia aplicada y la **traza de reglas** de su playbook (qué condiciones se cumplieron).
- Líneas de **invalidación** y **objetivo** dibujadas sobre el gráfico, más el **plan condicional** (qué hará si rompe cada lado) y las **revisiones** con su fecha.
- Bandera de **admisión de la moneda** (admitida / con advertencia / no admitida).
- Reliability diagram y métricas por escenario.
- Mapa del espacio latente (UMAP) con la posición actual.

**Stack sugerido:** Plotly o mplfinance para gráficos; Streamlit/Dash para el dashboard de investigación.

## Interpretabilidad (principio transversal)

Cada predicción debe poder responder: *qué estructura se detectó, qué expertos intervinieron, qué casos históricos se parecen y de dónde salen las probabilidades.*

## Incremento mínimo disponible

El comparador de `scripts/evaluate_v2_policies.py` incluye un backtest OOF por fold, horizonte y tipo de activo, con nocional por posición configurable, límite de exposición bruta al abrir posiciones, una posición simultánea por activo/horizonte, costos del replay, retorno total, CAGR, drawdown de equity cerrada, exposición, factor de beneficio e intervalos por bloques de calendario. La atribución exploratoria agrega por activo, escenario, dirección y costo, identifica omisiones por solapamiento/capacidad y añade un baseline largo emparejado por oportunidad. La ablación de salidas por operación conserva entrada, mezcla direccional, costos y nocional, pero no reconstruye una cartera alternativa. La comparación adicional a nivel de cartera simula ambas reglas en el mismo universo común de señales y vuelve a calcular solapamiento, capacidad, exposición y equity; su bootstrap mide exceso diario medio anualizado, no retorno total. Ambas ablaciones son exploratorias. Una caída de equity puede elevar la exposición observada de posiciones ya abiertas por encima del límite de entrada; no hay liquidación forzada en este incremento.

Es una evaluación de investigación, no un motor de riesgo de producción. El drawdown se calcula solo con resultados realizados; no se dispone aún de una serie mark-to-market diaria por operación. Tampoco se implementan límites de correlación, dimensionamiento por volatilidad, sensibilidad de costos ni ejecución 4H. La ablación por operación no estima drawdown ni exposición de la cartera contrafactual. El dashboard Streamlit muestra los resultados agregados, no señales o gráficos intratrade.
