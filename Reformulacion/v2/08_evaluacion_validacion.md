# Módulo 08 — Evaluación y validación

**Función:** comprobar si el sistema aprende algo real y no se engaña a sí mismo.

## Separación de datos (v2)

La división 60/20/20 por moneda de v1 queda **sustituida** por el protocolo del módulo 13:

- **Fechas globales** iguales para todas las monedas, con **walk-forward** (F1–F4) y **test final** usado una sola vez.
- **Monedas reservadas** (≈5 de 25) que nunca se entrenan.
- **Purga** igual al margen del replay (horizonte máximo + espera) y embargo pequeño.
- Scalers, encoders, clustering y biblioteca de escenarios ajustados **solo con el entrenamiento del pliegue**.
- **Calendario anidado** para entrenar el orquestador con salidas de expertos fuera de muestra.
- **Ensayo en vivo** final y comparación **modo prueba** (todos los episodios) vs **modo uso real** (último episodio abierto).

## Generalización entre criptomonedas (requisito del producto)

Matriz de pruebas: **monedas vistas / reservadas × periodo de entrenamiento / futuro**. La diferencia entre celdas dice cuánto depende el sistema de la moneda y cuánto del periodo, y calibra los umbrales de la **admisión de monedas** (módulo 14).

## Métricas — cuatro dimensiones

| Dimensión | Métricas |
|---|---|
| Predicción | Log Loss, Brier Score, PR-AUC, pinball loss (cuantiles) |
| Calibración | Reliability diagrams, Expected Calibration Error, cobertura de intervalos |
| Escenarios | Estabilidad de clusters, recurrencia, separación (silhouette), diferencia de resultados entre escenarios |
| Trading | CAGR, Sharpe, Sortino, max drawdown, profit factor — **tras costos**; **R realizado medio, expectativa por episodio, MAE/MFE** (módulo 12) |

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

## Evaluación por episodios (v2)

- Se evalúan los episodios **resueltos** del periodo de test; los censurados al final solo se evalúan a los horizontes completos.
- **Estadística con calendario compartido:** bootstrap por **bloques de fecha** (todas las monedas a la vez), tamaño de muestra efectivo y resultados por pliegue y por régimen.
- Se comparan las decisiones de **abstención** contra los contrafactuales.

## Controles contra el autoengaño

- **Experimento nulo:** barajar etiquetas o usar series sintéticas aleatorias; el sistema no debería encontrar "escenarios rentables".
- Corrección por **comparaciones múltiples** al evaluar muchos escenarios/expertos.
- Reportar **intervalos de confianza** (bootstrap por bloques) y no solo medias.
- Análisis por régimen (alcista, bajista, lateral) y por activo.
- Ablaciones: quitar un módulo y medir cuánto empeora.

## Calibración

Si el sistema dice 70%, entre muchas predicciones del 70% aproximadamente el 70% debe cumplirse. Se mide con reliability diagrams y ECE, por horizonte y por escenario.

## Primer incremento ejecutable de evaluación V2

`scripts/evaluate_v2_policies.py` compara en F3/F4 y horizontes 7/14 días:

- Abstención y arbitraje con matriz A/C (solo permite señales calibradas en celdas `factible`).
- Ensemble con peso igual de expertos calibrados, experto elegido únicamente con `validation` de folds anteriores y reglas de playbook disparadas sin filtro probabilístico.
- Selección determinista de un experto entre los playbooks disparados, un baseline rolling largo a horizonte fijo y una regla larga SMA 20 > SMA 50. El baseline rolling no es buy & hold clásico.

La cartera simulada entra en la apertura siguiente, asigna un nocional objetivo del 10 % del equity por posición y limita al 100 % la exposición bruta al abrir nuevas posiciones. Tras pérdidas realizadas, las posiciones aún abiertas podrían superar ese porcentaje; el sistema no las liquida forzosamente. Solo mantiene una posición abierta por activo dentro de cada horizonte. Los retornos especialistas usan el replay neto de costos; las dos reglas de mercado usan apertura siguiente/cierre al horizonte y los costos registrados en los episodios. Para diferencias de políticas se reporta el retorno total observado y un intervalo pareado del exceso de retorno diario medio anualizado; este último remuestrea bloques de 30 días alineados en calendario. El test final 2025 está prohibido por el lector OOF y no se consulta ni consume.

La promoción del ensemble a **revisión confirmatoria** exige, por separado en F3/F4 y en activos vistos/reservados, al menos 30 operaciones y 6 bloques temporales, además de que el límite inferior del intervalo bootstrap del exceso diario medio anualizado sea positivo frente a buy & hold y a las reglas disparadas. El retorno total se muestra como resultado observado, no como cantidad sobre la cual se interpreta ese intervalo. Cumplirlo no autoriza uso operativo ni sustituye un test final independiente.

El informe se guarda en `reports/evaluation/v2_policy_comparison.csv` y puede explorarse con `streamlit run apps/v2_evaluation_dashboard.py`. Las métricas de drawdown son de equity realizada: los artefactos actuales no contienen curvas diarias mark-to-market por operación, por lo que no se presentan como drawdown intratrade. Esta primera cartera tampoco modela límites de riesgo por correlación ni sensibilidad a costos.

Como diagnóstico adicional, `reports/evaluation/v2_policy_attribution.md` y sus CSV desglosan operaciones cerradas por activo, escenario, dirección y costo; también registran omisiones por solapamiento/capacidad y comparan cada operación con un largo rolling de mismo activo, fecha, horizonte y nocional. Los aportes de P&L son aditivos sobre equity inicial, no retornos compuestos ni intervalos de confianza. La atribución usa folds ya consultados, es exploratoria y no debe usarse para seleccionar retrospectivamente escenarios o activos. El costo observado actual es uniforme en 14 bps por operación, por lo que la sensibilidad a costos sigue pendiente.

La ablación `reports/evaluation/v2_exit_management_ablation.md` compara, para operaciones realmente abiertas y cerradas por el ensemble, el plan de salida del replay con mantener la misma entrada, mezcla direccional y nocional hasta el horizonte fijo. Aplica la fórmula corta del simulador, los mismos costos y bootstrap pareado por bloques de 30 días; calcula intervalos solo con al menos 30 operaciones emparejadas y 6 bloques temporales. El CSV incluye cobertura y desgloses por dirección, activo y escenario. Es un contrafactual por operación: **no** vuelve a simular la cartera ni recalcula exposición, solapamiento, capacidad, equity o drawdown. Sus intervalos son exploratorios sobre validación ya consultada; no justifican cambiar el plan de salida ni habilitar gating B. El dashboard Streamlit presenta la ablación junto a la atribución.

La comparación `reports/evaluation/v2_portfolio_exit_ablation.md` repite el replay de cartera del plan actual y del horizonte fijo sobre un universo común de señales, y vuelve a calcular solapamiento, capacidad, tamaño de posición, exposición y equity en cada variante. Se excluyen del universo común señales cuyo plan original no quedó resuelto o cuya ventana de precios al horizonte no es completa y válida; el CSV registra esa cobertura. El drawdown sigue siendo de equity realizada, no mark-to-market. El intervalo bootstrap compara el exceso diario medio anualizado, no el retorno total. Los resultados son exploratorios porque F3/F4 y ambas particiones ya se consultaron; el test final 2025 sigue intacto.
