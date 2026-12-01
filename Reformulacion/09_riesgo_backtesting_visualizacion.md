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

## C. Visualization Engine

El gráfico debe **explicar** la predicción, como ayuda visual de la técnica:

- Velas con **zonas de soporte y resistencia** detectadas (módulo 02).
- Resaltado de la **ventana analizada** (p. ej. 60 velas) y duración del escenario.
- Etiqueta del escenario, probabilidad de pertenencia y bandera OOD.
- **Cono de proyección** con cuantiles P10–P90 por horizonte (7, 14, 30 y 90 días calendario).
- Panel de **escenarios similares** (miniaturas de vecinos históricos y su resultado).
- Panel de **expertos y orquestador**: estado de cada experto (`inactivo`/`setup`/`disparado`), su peso, la celda de la matriz de competencia aplicada y la **traza de reglas** de su playbook (qué condiciones se cumplieron).
- Líneas de **invalidación** y **objetivo** dibujadas sobre el gráfico.
- Reliability diagram y métricas por escenario.
- Mapa del espacio latente (UMAP) con la posición actual.

**Stack sugerido:** Plotly o mplfinance para gráficos; Streamlit/Dash para el dashboard de investigación.

## Interpretabilidad (principio transversal)

Cada predicción debe poder responder: *qué estructura se detectó, qué expertos intervinieron, qué casos históricos se parecen y de dónde salen las probabilidades.*
