# Módulo 06 — Orquestador (Meta-Model)

## 1. Función

El orquestador es el módulo que **aprende a usar a los expertos**. Los expertos (módulo 05) saben aplicar su técnica; el orquestador sabe **cuándo hacerles caso**. Concretamente aprende:

1. **Qué escenarios son factibles para qué expertos** (matriz de competencia escenario × experto × horizonte).
2. **A qué expertos pesar ahora**, dado el escenario, el contexto del activo y el estado de cada experto.
3. **Cómo combinar o arbitrar** cuando los expertos coinciden, discrepan o están correlacionados.
4. **Cuándo abstenerse**, si ningún experto es fiable en esta situación o el escenario es desconocido.

Inspirado en **Mixture of Experts (MoE)**, pero con una capa estadística interpretable antes de la red neuronal.

> Los expertos no conocen los escenarios. Es el orquestador quien conecta el mundo de las **técnicas** (05) con el mundo de las **estructuras** (04).

---

## 2. Flujo

```
Feature Engine ─► Expertos (05) ─► contrato de salida (estado, aplicabilidad, p_exito, cuantiles…)
                                              │
Scenario Engine (04) ─► z_t, P(escenario), OOD │
                                              ▼
                    ┌───────────────────────────────────────────┐
                    │  ORQUESTADOR                                │
                    │  Capa A: Matriz de competencia              │
                    │  Capa B: Gating neuronal                    │
                    │  Capa C: Arbitraje de conflictos y abstención│
                    └───────────────────────────────────────────┘
                                              ▼
                    Forecast Engine (07): probabilidades, escenarios futuros, cuantiles
```

---

## 3. Arquitectura en tres capas

### Capa A — Matriz de competencia (estadística, interpretable)

Para cada celda (escenario *s*, experto *e*, horizonte *h*) se estima, **solo con datos de entrenamiento y con eventos independientes**:

- **Ventaja (edge):** desempeño de los eventos disparados por *e* dentro de *s* frente a (a) los mismos eventos fuera de *s* y (b) la línea base incondicional.
- **Número de episodios independientes** *n* y **intervalo de confianza** (bootstrap por bloques).
- **Estado de la celda:**
  - `factible` — ventaja significativa y estable fuera de muestra;
  - `no factible` — sin ventaja o ventaja negativa;
  - `desconocido` — pocos episodios (no se afirma nada).

Para que las celdas con pocos datos no engañen se usa **contracción jerárquica (shrinkage / empirical Bayes)**: la estimación de cada celda se acerca a la del experto en general y a la del escenario en general, y se separa de ellas solo si hay datos suficientes. Se corrige por **comparaciones múltiples** (FDR) porque se evalúan muchas celdas.

**Ejemplo ilustrativo (valores ficticios, no resultados reales):**

| Escenario | Trend | Reversal | Breakout | Volatility | Momentum |
|---|---|---|---|---|---|
| Tendencia alcista persistente | factible | no factible | desconocido | no factible | factible |
| Consolidación de baja volatilidad | no factible | factible | factible | factible | desconocido |
| Volatilidad creciente | desconocido | no factible | factible | factible | no factible |
| Caída acelerada | desconocido | factible | no factible | desconocido | no factible |
| Estructura atípica (OOD) | — | — | — | — | — |

### Capa B — Gating neuronal (pesos dinámicos)

Aprende pesos dependientes del contexto que la matriz no captura (interacciones entre escenario, activo, régimen y estado del experto).

- **Entradas:** $z_t$ y P(escenario); contrato de salida de cada experto (estado, aplicabilidad, p_exito, confianza); **fila de la matriz de competencia** del escenario actual (como *prior*); horizonte; contexto del activo (capitalización, volatilidad, correlación con BTC); régimen de mercado; rendimiento reciente de cada experto; evidencia de vecinos históricos.
- **Salida:** peso por experto (softmax si se normaliza, sigmoide si son puertas independientes) + salida de **abstención**.
- **Arquitectura inicial:** MLP pequeño (2–3 capas, 64–128 unidades) con regularización de balance de carga (evitar que un solo experto reciba todo).

### Capa C — Arbitraje de conflictos y abstención

- **Concordancia:** si los expertos factibles coinciden en dirección, se refuerza la señal.
- **Conflicto:** si discrepan (p. ej. Trend largo, Reversal corto), **no se promedia a ciegas**. El orquestador devuelve **escenarios condicionales** ("si rompe X → …; si pierde Y → …") y una distribución más ancha, con mayor incertidumbre.
- **Ajuste por correlación:** señales redundantes entre expertos (indicadores compartidos) se descuentan para no contar la misma información dos veces.
- **Abstención** cuando: el escenario es OOD, ningún experto activo es `factible`, la aplicabilidad de todos es baja, o la incertidumbre supera un umbral. El sistema responde "sin ventaja identificable" en lugar de forzar una predicción.

---

## 4. Salidas hacia el Forecast Engine (módulo 07)

- Pesos por experto y su justificación (celda de la matriz + peso del gating).
- Predicción combinada por horizonte (distribución, no punto).
- Estado de conflicto o concordancia y escenarios condicionales.
- Nivel de confianza global y bandera de abstención.
- Traza completa (qué escenario, qué celdas, qué reglas de cada experto) para interpretabilidad y visualización.

---

## 5. Ejemplo de decisión (pesos hipotéticos, escenario de consolidación)

| Experto | Estado | Celda matriz | Peso |
|---|---|---|---|
| Breakout | `setup` | factible | 0.80 |
| Volatility | `disparado` (salida de squeeze) | factible | 0.75 |
| Reversal | `inactivo` | factible | 0.30 |
| Momentum | `setup` | desconocido | 0.20 |
| Trend | `inactivo` | no factible | 0.05 |

Los pesos son ilustrativos: no son probabilidades de subida ni resultados reales. Con puertas independientes no suman 1; con softmax sí.

---

## 6. Entrenamiento

Orden estricto:

1. **Expertos validados** por separado (módulo 05).
2. **Scenario Engine estable** (módulo 04).
3. **Matriz de competencia (Capa A)** calculada solo con train; se recalcula en cada corte de *walk-forward*.
4. **Gating neuronal (Capa B)** entrenado con las salidas de los expertos **out-of-fold** (si se entrena con predicciones en muestra, aprende a confiar en expertos sobreajustados).
5. **Capa C** (reglas de arbitraje y umbrales de abstención) ajustada en validación.

Pérdida del gating: la del forecast final sobre la mezcla ponderada (log loss / pinball), más regularización de balance de carga y entropía.

---

## 7. Aprendizaje continuo y monitoreo

- **Rendimiento móvil por experto:** si un experto se degrada, el orquestador reduce su peso o lo desactiva y lo marca.
- **Deriva de escenarios:** al reentrenar el Scenario Engine, los IDs cambian; se mantiene un **mapeo entre versiones** y se recalcula la matriz con el nuevo mapeo.
- **Deriva de régimen:** alertas cuando la matriz de competencia cambia significativamente entre periodos (la ventaja de una técnica puede desaparecer).
- Toda actualización se versiona y se valida en *walk-forward* antes de usarse.

---

## 8. Comparaciones obligatorias (líneas base)

El orquestador solo se justifica si supera, fuera de muestra y en activos no vistos, a:

1. Promedio simple de expertos.
2. Mejor experto único.
3. Mejor experto por escenario según la matriz (sin gating neuronal).
4. Stacking con gradient boosting.
5. Matriz sola (Capa A) frente a Matriz + Gating (A+B) frente a sistema completo (A+B+C).

---

## 9. Riesgos

1. **Sobreajuste de la matriz:** muchas celdas, pocos episodios por celda. Mitigar con shrinkage, mínimos de *n*, FDR y marcar `desconocido`.
2. **Comparaciones múltiples:** con muchas celdas, algunas saldrán "significativas" por azar.
3. **Deriva de escenarios:** una celda "factible" puede no sobrevivir al reentrenamiento del clustering.
4. **Colapso del gating:** un experto domina o siempre se abstiene; vigilar la distribución de pesos.
5. **Circularidad:** la matriz se calcula con la misma partición que el gating; separar los datos.
6. **Correlación entre expertos:** doble conteo de la misma información.
7. **Poca muestra en 90 días:** las celdas de ese horizonte tendrán pocos episodios independientes; tratarlo como exploratorio y marcar `desconocido` si no hay evidencia suficiente.
