# Módulo 11 — Redes neuronales de QuantLab ML

Documento transversal que reúne **todas las redes neuronales** del sistema: qué hace cada una, dónde se conecta, cómo se entrena y cuándo se justifica. Los detalles de cada módulo están en sus documentos; aquí se unifican.

> **Principio:** ninguna red se añade por tener un modelo más complejo. Cada una cumple una función, debe superar una línea base simple y se valida por separado antes de conectarse.

---

## 1. Mapa general

```
Ventana X_t (30/60/120 velas según horizonte × variables normalizadas)
        │
        ├─► [N1] CNN 1D / TCN ────────┐
        │                              ├─► [N2] Autoencoder temporal ─► z_t (embedding)
        │      [N3] Contrastivo ───────┘                                   │
        │                                                                   ▼
        │                                                    Scenario Engine (HDBSCAN/GMM)
        │                                                                   │
        ├─► [N4] Expertos V3 (independientes de escenarios; z_t solo opcional)
        │                                   │                               │
        │                                   ▼                               │
        │                         [N5] Orquestador ◄─────────────────────┘
        │                                   │
        │                                   ▼
        └────────────────────► [N6] Forecast Engine probabilístico (7 · 14 · 30 · 90 d)
                                            │
                      [N7] LSTM/GRU de evolución · [N8] Transformer (experimentales)
```

---

## 2. Catálogo de redes

| ID | Red | Módulo | Aprendizaje | Prioridad | Fase |
|---|---|---|---|---|---|
| N1 | CNN 1D / TCN | 03 | Auto-supervisado | **Alta** | 1 |
| N2 | Autoencoder temporal | 03 | No supervisado | **Alta** | 1 |
| N3 | Aprendizaje contrastivo | 03 | Auto-supervisado | Media | 2 |
| N4 | Expertos V3 | 05 | Supervisado | **Alta** (tras validar V1/V2) | 2 |
| N5 | Orquestador (gating + matriz + arbitraje) | 06 | Supervisado / meta-learning | **Alta** (tras validar expertos) | 3 |
| N6 | Forecast Engine | 07 | Probabilístico | **Alta** | 3 |
| N7 | LSTM / GRU de evolución | 03 / 04 | Supervisado / auto-supervisado | Media | 2–3 |
| N8 | Transformer temporal | 03 | Auto-supervisado / supervisado | Experimental | 4 |

---

## 3. Ficha de cada red

### N1 — CNN 1D / TCN (patrones locales)
- **Función:** aprender estructuras locales en la secuencia: impulsos, retrocesos, compresiones, cambios de momentum, secuencias de volatilidad.
- **Entrada:** $X_t \in \mathbb{R}^{W \times F}$ con W = 30, 60 o 120 según el horizonte (F = número de variables normalizadas).
- **Arquitectura inicial (punto de partida):** 3–4 bloques Conv1D (kernel 3–7, canales 32→64→128), normalización (BatchNorm/LayerNorm), activación GELU/ReLU, dropout 0.1–0.3. TCN: convoluciones causales dilatadas (dilatación 1, 2, 4, 8) para ampliar el campo receptivo sin mirar al futuro.
- **Salida:** mapa de características que alimenta al autoencoder y a los expertos.
- **Entrenamiento:** auto-supervisado (reconstrucción o predicción de máscaras) o como encoder del autoencoder.
- **Validación:** que los filtros respondan a estructuras reconocibles; estabilidad entre semillas.

### N2 — Autoencoder temporal (representación latente)
- **Función:** comprimir $X_t$ en un vector pequeño $z_t$ que describe la estructura.

$$ X_t \xrightarrow{Encoder} z_t \xrightarrow{Decoder} \hat{X}_t \qquad \mathcal{L} = \lVert X_t - \hat{X}_t \rVert^2 $$

- **Dimensión latente inicial:** 16–64 (probar 16, 32, 64).
- **Variantes a comparar:** autoencoder convolucional, con GRU, denoising (con ruido en la entrada) y variacional (VAE).
- **Salida:** $z_t$ → Scenario Engine.
- **Validación (antes de pasar a escenarios):**
  - Error de reconstrucción en validación, test y **activos no vistos**.
  - UMAP/t-SNE del espacio latente coloreado por activo, volatilidad y tendencia.
  - Vecinos más cercanos: ¿se parecen visualmente?
  - **Prueba de fuga de identidad:** si un clasificador predice el activo a partir de $z_t$ con facilidad, el embedding codifica la moneda y no la estructura.
- **Riesgo:** aprender solo lo fácil (nivel de volatilidad). Mitigar con normalización por ventana y pérdidas auxiliares.

### N3 — Aprendizaje contrastivo (fase posterior)
- **Función:** que ventanas estructuralmente semejantes, aunque sean de **activos distintos**, tengan embeddings próximos. Apoya directamente la hipótesis "lo aprendido en una moneda sirve en otra".
- **Idea:** pares positivos = misma ventana con aumentos (ruido, escalado, pequeño desplazamiento temporal) o ventanas de otros activos con estructura similar; negativos = el resto del lote. Pérdida InfoNCE / NT-Xent.
- **Cuidado:** los aumentos no deben destruir la estructura (no invertir el tiempo ni alterar la dirección de la tendencia).
- **Se incorpora solo si** mejora la generalización cross-asset respecto al autoencoder solo.

### N4 — Expertos V3 (versión neuronal de cada experto)
Cada experto es un **playbook** (condiciones, disparador, confirmación, invalidación, objetivo; módulo 05) con tres versiones (V1 reglas, V2 ML sobre la técnica, V3 red neuronal). V3 mantiene los **eventos y la lógica de salida del playbook** y aprende relaciones temporales más complejas para calificar cada evento.

- **Estructura interna:** módulos de técnica (uno por técnica del catálogo `05b`) + **integrador intra-experto** que aprende cuándo es fiable cada técnica según el contexto (ADX, percentiles de volatilidad, distancia a S/R, volumen relativo). En V2 el integrador puede ser gradient boosting; en V3, una red pequeña con compuertas por técnica.
- **Independiente de escenarios:** no recibe clusters ni $z_t$ en la versión base. Una variante con $z_t$ como contexto se prueba solo como ablación.
- **Entrada:** secuencia de variables propias de su técnica (módulo 02).
- **Cabezas de salida (multi-tarea):** (1) `p_exito` calibrada, (2) cuantiles de retorno por horizonte, (3) **aplicabilidad** (¿se dan las condiciones de mi técnica?), (4) niveles relativos de invalidación y objetivo.
- **Pérdida:** log loss (éxito) + pinball (cuantiles) + pérdida auxiliar de aplicabilidad.
- **Muestras:** eventos del playbook con etiquetas por barreras (triple barrier), balanceados por activo.
- **Arquitectura propuesta por experto (a validar experimentalmente):**

| Experto | Entrada principal | Arquitectura propuesta V3 |
|---|---|---|
| Trend | EMAs, MACD, ADX, estructura de máx./mín. | TCN o GRU |
| Reversal | RSI, Bollinger %B, divergencias, distancia a S/R, volumen | CNN 1D + cabeza densa |
| Breakout | Distancia a S/R, Donchian, volumen relativo, retesteos, compresión | CNN 1D + atención ligera sobre las últimas velas |
| Volatility | ATR relativo, Squeeze, Keltner, percentil de volatilidad | GRU (salida principal: magnitud) |
| Momentum | ROC, RSI, MACD, fuerza relativa | TCN |

- **Parámetros compartidos:** encoder compartido con cabezas por experto, o redes independientes; se comparan.
- **Criterio:** V3 se adopta solo si supera a V1 y V2 en validación y en activos no vistos.

### N5 — Orquestador (matriz de competencia + gating neuronal + arbitraje)
- **Función:** aprender a usar a los expertos: qué escenarios son factibles para qué expertos, a quién pesar ahora, cómo resolver conflictos y cuándo abstenerse (módulo 06).
- **Estructura de tres capas:** **A** matriz de competencia (estadística, no neuronal); **B** gating neuronal; **C** arbitraje de conflictos y abstención (reglas + umbrales ajustados).
- **Capa B — entradas:** $z_t$ y P(escenario), contrato de salida de cada experto, **fila de la matriz de competencia** del escenario (prior), horizonte, contexto del activo, régimen, rendimiento reciente de cada experto, vecinos históricos.
- **Capa B — arquitectura inicial:** MLP pequeño (2–3 capas, 64–128 unidades), salida softmax (pesos normalizados) o sigmoide (puertas independientes) más salida de **abstención**.
- **Pérdida:** la del forecast final sobre la mezcla ponderada (log loss / pinball), más balance de carga y entropía.
- **Regla crítica:** entrenar con predicciones **out-of-fold** de los expertos y calcular la matriz solo con datos de train.
- **Comparar contra:** promedio simple, mejor experto único, mejor experto por escenario (matriz sola) y stacking con gradient boosting.

### N6 — Forecast Engine probabilístico
- **Función:** producir, para 7, 14, 30 y 90 días, probabilidades (+ / − / lateral), distribución de retornos, cuantiles e incertidumbre.
- **Cabezas posibles (comparar):**
  - Regresión cuantílica (pérdida pinball) para P10–P90, con restricción de cuantiles no cruzados.
  - Clasificación multiclase (+/−/lateral) con log loss.
  - Red de densidad de mezcla (mixture density network) o distribución paramétrica (Student-t).
- **Incertidumbre:** *aleatoria* (ruido del mercado) vs *epistémica* (falta de datos/escenario raro), mediante ensambles de redes, MC-dropout o conformal prediction.
- **Calibración posterior:** isotónica o temperature scaling, ajustada en validación.
- **Horizonte 90 días:** pocos episodios independientes; usar redes más pequeñas, más regularización y tratarlo como exploratorio.

### N7 — LSTM / GRU de evolución (estudio de la dinámica)
- **Función:** estudiar cómo evoluciona un escenario y cuánto lleva desarrollándose (duración, transición a otros escenarios).
- **Uso concreto:** modelar la secuencia de $z_t$ (o de probabilidades de cluster) a lo largo del tiempo, y apoyar la comparación con HMM.
- **Entrada:** secuencia de embeddings de las últimas *k* ventanas. **Salida:** estado del escenario/duración o predicción de transición.
- **Preferir GRU** sobre LSTM si el rendimiento es similar (menos parámetros).

### N8 — Transformer temporal (experimental)
- **Función:** dependencias complejas entre segmentos temporales distantes.
- **Cuándo:** solo después de tener una línea base sólida; necesita cuidado por tamaño de datos y sobreajuste.
- **Versión inicial:** Transformer pequeño (2 capas, 4 cabezas, d_model 64) con *patching* (agrupar velas en parches) y posicional relativa.
- **Criterio:** se adopta solo si supera a CNN/TCN y GRU en validación y en activos no vistos.

---

## 4. Orden de entrenamiento (no se entrena todo junto)

| Fase | Qué se entrena | Condición para avanzar |
|---|---|---|
| 0 | **Líneas base sin red neuronal** (regresión logística / gradient boosting) | Métricas de referencia medidas |
| 1 | N1 + N2 (encoder / autoencoder) | Embeddings estables, vecinos coherentes, sin fuga de identidad de activo |
| 2 | Scenario Engine sobre $z_t$; después N3 y N7 | Clusters estables y generalizables entre monedas |
| 3 | N4 (expertos V1 → V2 → V3, uno por uno; pueden avanzar **en paralelo** a las fases 1–2 porque no dependen de los escenarios) | V3 supera a V1/V2 y está calibrado en activos no vistos |
| 4 | N5: matriz de competencia + gating con predicciones out-of-fold + arbitraje | Supera al promedio simple, al mejor experto y a la matriz sola |
| 5 | N6 (forecast) + calibración | ECE aceptable por horizonte |
| 6 | N8 (Transformer) y variantes avanzadas | Mejora demostrada sobre la mejor red previa |

---

### Entrenamiento por episodios (v2)

Los expertos V2/V3 y el integrador aprenden de **episodios** generados por el simulador (módulo 12): plan condicional → replay día a día → resultado en R. Etapas: supervisado sobre planes fijos, luego esperar/actuar/cerrar con etiquetas retrospectivas y, solo si mejora, refuerzo offline. Los candidatos no operados se usan como **contrafactuales**. El orquestador (N5) se entrena con salidas **fuera de muestra** de los expertos en el calendario anidado del módulo 13, y su simulación de inversión sirve para calibrar umbrales, no para optimizar ganancia directamente. Los episodios se archivan en el diario de casos (módulo 14), que además sirve de memoria de recuperación.

## 5. Entrenamiento: configuración recomendada de partida

| Aspecto | Propuesta |
|---|---|
| Framework | PyTorch |
| Optimizador | AdamW (lr 1e-3 → 1e-4 con *scheduler* coseno o ReduceLROnPlateau) |
| Regularización | Dropout, weight decay, parada temprana, aumentos suaves (ruido gaussiano, escalado de amplitud) |
| Batches | Balanceados por activo para que BTC/ETH no dominen |
| Semillas | Varias (≥ 5) y se reporta media ± desviación |
| Separación | Fechas globales + walk-forward + monedas reservadas + purga por replay; test final una sola vez (módulo 13) |
| Escalado | Ajustado solo con train |
| Registro | Configuración YAML, semilla, métricas y artefactos en `experiments/` |
| Hardware | Los modelos son pequeños; una GPU modesta o incluso CPU es suficiente para 1D con ~25 activos |

---

## 6. Qué se evalúa en las redes

- **Representación (N1–N3):** error de reconstrucción, vecinos más cercanos, estabilidad entre semillas, prueba de fuga de identidad.
- **Predicción (N4–N6):** Log Loss, Brier, pinball loss, PR-AUC.
- **Calibración:** reliability diagrams y ECE; cobertura de intervalos.
- **Ablaciones:** quitar cada red y medir cuánto empeora el sistema.
- **Experimento nulo:** etiquetas barajadas o series sintéticas; las redes no deberían "encontrar" estructura rentable.
- **Generalización:** rendimiento en activos nunca vistos y en periodos futuros.

---

## 7. Riesgos específicos de las redes con estos datos

1. **Pocos datos.** ~1 800 velas diarias por activo × ~25 activos son pocas muestras efectivas para redes grandes. Mantener las redes **pequeñas** y regularizadas.
2. **Ventanas solapadas.** Las ventanas de 30–120 días con paso de 1 día son casi idénticas entre sí; contarlas como muestras independientes infla el rendimiento aparente.
3. **Correlación entre activos.** Las cripto se mueven en bloque; el aprendizaje cross-asset puede estar capturando solo el factor BTC.
4. **Sobreajuste al régimen.** 5 años contienen pocos regímenes de mercado; evaluar por régimen.
5. **Colapso del gating.** Un experto domina o el gating siempre abstiene; vigilar la distribución de pesos.
6. **Probabilidades mal calibradas.** Las redes tienden a ser sobreconfiadas; la calibración posterior es obligatoria.
7. **Complejidad sin beneficio.** Si una línea base simple rinde igual, se conserva la simple.
