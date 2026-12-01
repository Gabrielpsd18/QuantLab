# Módulo 08 — Evaluación y validación

**Función:** comprobar si el sistema aprende algo real y no se engaña a sí mismo.

## Separación de datos

Punto de partida: separación **cronológica 60/20/20** (train/val/test). Mejoras recomendadas:

- **Walk-forward** (ventana expansiva o deslizante) con varios cortes, para evaluar en distintos regímenes.
- **Purging + embargo:** eliminar de train las muestras cuyo horizonte de resultado se solapa con val/test; el embargo debe cubrir como mínimo 90 días calendario.
- El **test** se usa una sola vez al final.
- Todo ajuste (scalers, clustering, encoder, calibración, umbrales) usa **solo train/val**.

## Generalización entre criptomonedas (prueba central)

| Conjunto | Activos |
|---|---|
| Entrenamiento | p. ej. BTC, ETH, BNB, XRP, ADA, … |
| Validación | grupo de activos separado |
| Test cross-asset | activos que el modelo **nunca vio** |

Hay que combinar ambos ejes: **tiempo** (períodos futuros) y **activo** (monedas no vistas). Repetir con varias particiones de activos (validación cruzada por grupos).

## Métricas — cuatro dimensiones

| Dimensión | Métricas |
|---|---|
| Predicción | Log Loss, Brier Score, PR-AUC, pinball loss (cuantiles) |
| Calibración | Reliability diagrams, Expected Calibration Error, cobertura de intervalos |
| Escenarios | Estabilidad de clusters, recurrencia, separación (silhouette), diferencia de resultados entre escenarios |
| Trading | CAGR, Sharpe, Sortino, max drawdown, profit factor — **tras costos** |

## Líneas base (referencia mínima)

- Probabilidad incondicional (frecuencia histórica).
- Regresión logística / gradient boosting con features.
- Estrategias simples (buy&hold, cruce de medias).

Si el sistema complejo no supera a estos fuera de muestra, no hay justificación.

## Evaluación de expertos y del orquestador

**Expertos (cada uno por separado, sin escenarios):** hit-rate y retorno de sus eventos tras costos, profit factor, drawdown, calibración de `p_exito`, validez del score de aplicabilidad, frente a V1, frecuencia incondicional y disparador aleatorio.

**Módulos de técnica (dentro de cada experto):** cada técnica se valida sola frente a su regla fija estándar (V1) con las mismas reglas de entrada/invalidación/salida y costos incluidos. Se reporta la **sensibilidad a los parámetros** (variando el parámetro dentro de su rango, el resultado no debe depender de un valor "mágico") y se verifica el comportamiento condicionado al contexto (p. ej. cruces de medias con ADX alto vs bajo). Se miden las **hipótesis pendientes del catálogo** (umbrales 20/25 del ADX, 70/30 del RSI, volumen relativo de 120 %, ventana de retesteo, 120 velas de squeeze) en lugar de darlas por buenas.

**Matriz de competencia:** estabilidad de las celdas `factible` entre cortes de *walk-forward* y entre activos; proporción de celdas `factible` que sobreviven fuera de muestra (tasa de falsos descubrimientos); corrección FDR.

**Orquestador:** debe superar fuera de muestra a promedio simple, mejor experto único, mejor experto por escenario sin gating y stacking (módulo 06 §8). Se evalúan también:
- calidad de la **abstención** (¿las predicciones evitadas eran de hecho peores que las emitidas?),
- manejo de **conflictos** (calibración cuando los expertos discrepan),
- distribución de pesos (sin colapso hacia un solo experto).

**Ablaciones del sistema:** sin matriz, sin gating, sin arbitraje, sin abstención.

## Comparación de tres versiones por experto

Cada experto se evalúa en sus tres versiones (ver módulo 05):

| Versión | Qué mide |
|---|---|
| V1 — Reglas fijas | Valor de la técnica tradicional sola |
| V2 — ML sobre la técnica | Cuánto aporta aprender el contexto de la técnica |
| V3 — Red neuronal | Cuánto aporta la complejidad temporal adicional |

Se comparan con las mismas métricas (predicción, calibración, trading tras costos), en activos y periodos no vistos y **por escenario**. Resultado esperado: una matriz *escenario × experto × versión → desempeño*. Se selecciona la versión más simple que no sea superada de forma significativa.

## Controles contra el autoengaño

- **Experimento nulo:** barajar etiquetas o usar series sintéticas aleatorias; el sistema no debería encontrar "escenarios rentables".
- Corrección por **comparaciones múltiples** al evaluar muchos escenarios/expertos.
- Reportar **intervalos de confianza** (bootstrap por bloques) y no solo medias.
- Análisis por régimen (alcista, bajista, lateral) y por activo.
- Ablaciones: quitar un módulo y medir cuánto empeora.

## Calibración

Si el sistema dice 70%, entre muchas predicciones del 70% aproximadamente el 70% debe cumplirse. Se mide con reliability diagrams y ECE, por horizonte y por escenario.
