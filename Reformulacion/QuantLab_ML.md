# QuantLab ML — Documento principal de arquitectura (v1.0)

> Plataforma de investigación cuantitativa basada en **descubrimiento automático de escenarios** y **modelos especializados interconectados**, con salida **probabilística** (no una señal binaria de comprar/vender).

---

## 1. Idea central

Los traders modernos analizan estructuras del gráfico (tendencia, soportes, compresión de volatilidad, ruptura…) y, a partir de ellas, razonan en términos de **escenarios** y de qué **técnica** aplica a cada uno. Muchas veces eso se hace por intuición. QuantLab ML busca **traducir esa intuición a matemáticas**:

1. Tomar una ventana de mercado (p. ej. 60 días).
2. Convertirla en una **representación matemática** (embedding).
3. Descubrir qué estructuras **se repiten** (escenarios), sin definirlas a mano.
4. Averiguar **qué ocurrió después** en cada escenario, a 7, 14, 30 y 90 días.
5. Determinar **qué técnicas/especialistas funcionan** en cada escenario.
6. Entregar una **distribución de resultados**, con probabilidades, rangos e incertidumbre, y un gráfico que lo explique.

**Definición operativa de "escenario":** una estructura matemática recurrente en el comportamiento del precio, volumen y volatilidad, que el sistema logró captar a partir de los datos, y a la que se asocia una distribución empírica de resultados futuros.

**Qué NO es:** no reemplaza a un economista, no usa noticias ni datos externos; modela la *reacción humana traducida a números* (precio, volumen, volatilidad). No promete predecir el futuro: estima **distribuciones condicionadas a la información disponible**.

---

## 2. Decisiones de diseño tomadas

| Decisión | Elección |
|---|---|
| Descubrimiento de escenarios | **B/C:** descubrimiento automático (sin etiquetas técnicas iniciales); las reglas técnicas se usan solo como *referencia de interpretación* y visualización |
| Universo | **Criptomonedas** (20–30 activos líquidos; ampliable) |
| Temporalidad inicial | **Diaria (1D)**, UTC; 4H más adelante |
| Salida | **Escenarios + probabilidades + rangos de precio**, por horizonte |
| Horizontes de pronóstico | **7 días (1 semana), 14 días (2 semanas), 30 días (1 mes) y 90 días (3 meses)** |
| Estrategia de desarrollo | Validar **cada módulo por separado** antes de conectarlos |
| Naturaleza de los expertos | **Escuelas de trading completas (playbooks coherentes)**: condiciones, disparador, confirmación, invalidación y objetivo; reglas estructuradas + ML que aprende parámetros y calidad de cada señal. **Independientes de los escenarios** |
| Versiones de cada experto | Comparar **V1 reglas fijas · V2 ML sobre la técnica · V3 red neuronal** |
| Orquestador | **Aprende a usar a los expertos**: matriz de competencia escenario × experto (qué técnica es factible en qué escenario) + gating neuronal + arbitraje de conflictos + abstención |

---

## 3. Arquitectura general

```
01 Crypto Data Engine
        ↓
02 Feature Engine  (variables normalizadas, independientes del precio nominal)
        ↓
03 Market Representation Engine  (CNN1D/TCN + Autoencoder → embedding z_t)
        ↓
04 Scenario Discovery Engine  (HDBSCAN · GMM · HMM opcional · detección OOD)
        ↓                         ↘
05 Specialist Models           Biblioteca de escenarios (retrieval)
   (expertos en técnicas:             ↓
    Trend, Reversal, Breakout,        ↓
    Volatility, Momentum)             ↓
        ↓                             ↓
06 Orquestador (Meta-Model)  ←─────┘
        ↓
07 Probabilistic Forecast Engine  (7 · 14 · 30 · 90 días)
        ↓
08 Evaluación y validación   +   09 Riesgo · Backtesting · Visualización
```

**Nota de diseño:** los expertos (05) se alimentan directamente del Feature Engine y son **independientes de los escenarios**. El orquestador (06) es quien conecta ambos mundos: aprende en qué escenarios es fiable cada experto.

Cada módulo tiene su propio documento en `modulos/`:

| # | Módulo | Archivo |
|---|---|---|
| 01 | Crypto Data Engine | `modulos/01_data_engine.md` |
| 02 | Feature Engine | `modulos/02_feature_engine.md` |
| 03 | Market Representation Engine | `modulos/03_representation_engine.md` |
| 04 | Scenario Discovery Engine | `modulos/04_scenario_engine.md` |
| 05 | Specialist Models (expertos / playbooks) | `modulos/05_specialist_models.md` |
| 05b | Catálogo de técnicas de trading (cómo funciona cada técnica) | `modulos/05b_catalogo_tecnicas_trading.md` |
| 06 | Orquestador (Meta-Model) | `modulos/06_meta_model.md` |
| 07 | Probabilistic Forecast Engine | `modulos/07_forecast_engine.md` |
| 08 | Evaluación y validación | `modulos/08_evaluacion_validacion.md` |
| 09 | Riesgo, Backtesting y Visualización | `modulos/09_riesgo_backtesting_visualizacion.md` |
| 10 | Hoja de ruta y estructura del repositorio | `modulos/10_roadmap_repositorio.md` |
| 11 | Redes neuronales (catálogo, arquitecturas y orden de entrenamiento) | `modulos/11_redes_neuronales.md` |

---

## 3b. Expertos y orquestador

**Expertos = escuelas de trading completas.** Cada experto (Trend, Reversal, Breakout, Volatility, Momentum) tiene un *playbook* coherente con su técnica: condiciones de aplicabilidad, disparador, confirmación, invalidación y objetivo. Las reglas generan los eventos y el Machine Learning aprende los parámetros y **qué eventos funcionan** (meta-labeling). Cada experto se compara en tres versiones (reglas fijas, ML sobre la técnica, red neuronal) y se entrena **sin usar escenarios**. Detalle en `modulos/05_specialist_models.md`.

**Orquestador = quien aprende a usar a los expertos.** En tres capas: (A) una **matriz de competencia** escenario × experto × horizonte que mide dónde cada técnica es factible, con estadística rigurosa (contracción jerárquica, FDR, mínimos de episodios); (B) un **gating neuronal** que pesa expertos según el contexto; (C) **arbitraje de conflictos y abstención**: si los expertos discrepan se devuelven escenarios condicionales, y si ninguno es fiable el sistema se abstiene. Detalle en `modulos/06_meta_model.md`.

**Cada experto trabaja con varias técnicas.** Internamente tiene un módulo por técnica (con su fórmula, parámetros y modos de fallo documentados en `modulos/05b_catalogo_tecnicas_trading.md`) y un integrador que aprende cuándo es fiable cada una según el contexto.

**Qué se gana con esta separación:** cada técnica se evalúa por sí misma, no hay circularidad entre escenarios y expertos, y se puede responder con datos la pregunta *"¿qué técnica funciona en qué escenario?"*.

## 4. Respuesta a tu pregunta clave: ¿lo aprendido en una moneda sirve en otra?

Es **la hipótesis central** y hay que *medirla*, no suponerla.

- **Por qué podría funcionar:** si las variables son normalizadas (retornos, distancias relativas, ATR/precio), BTC y DOGE pueden compartir "forma" aunque su precio nominal sea muy distinto. La psicología de mercado (miedo, euforia, compresión previa a ruptura) es similar entre activos.
- **Por qué podría fallar:** la estructura puede repetirse pero **el resultado posterior difiere** (liquidez, capitalización, correlación con BTC, comportamiento de mercado de cada moneda).
- **Cómo lo probamos:** entrenamiento con un grupo de activos, validación en otro y test en activos **nunca vistos**. Si el rendimiento cae drásticamente, el modelo memoriza monedas en vez de aprender estructuras.
- **Diseño que lo favorece:** representación compartida + el *contexto del activo* (capitalización, volatilidad histórica, correlación con BTC) como entrada al meta-modelo, de modo que el sistema aprenda *cuándo* una estructura se comporta igual y cuándo no.

---

## 5. Advertencias metodológicas importantes (honestidad técnica)

1. **Pocos datos para 90 días.** 5 años de datos diarios ≈ 1 800 velas por activo → solo ~20 ventanas *no solapadas* de 90 días por activo. Con 25 activos son ~500 observaciones independientes (y muy correlacionadas entre sí, porque las cripto se mueven en bloque). El horizonte de 90 días será el más incierto y debe tratarse como **exploratorio** (régimen/tendencia estructural), no como predicción fina.
2. **"5 años estables" no es lo mismo que "5 años representativos".** Incluyen pocos regímenes (mercado alcista, bajista, lateral). Hay que evaluar por régimen y buscar más historia siempre que sea posible.
3. **Fuga de información (data leakage).** El clustering, los scalers y los encoders deben **ajustarse solo con datos de entrenamiento**. Las etiquetas de hasta 90 días se solapan: usar *purging* y un *embargo* mínimo de 90 días entre train/val/test.
4. **Sesgo de supervivencia.** Incluir monedas que dejaron de cotizar o perdieron liquidez.
5. **Correlación entre activos.** 25 monedas no son 25 muestras independientes; la correlación con BTC es alta.
6. **Descubrir un cluster ≠ descubrir una oportunidad.** Cada escenario debe demostrar, con estadística y fuera de muestra, que sus resultados posteriores difieren del azar tras costos.
7. **Complejidad justificada.** Cada red neuronal añadida debe superar una línea base simple (regresión logística / gradient boosting con las mismas features).
8. **Probabilidades calibradas.** Un "70%" solo tiene valor si, entre muchas predicciones del 70%, ~70% se cumplen.

---

## 6. Resultado final esperado (ejemplo ilustrativo, valores ficticios)

**BTC/USDT — escenario: consolidación con volatilidad decreciente**

| Horizonte | P(retorno +) | P(retorno −) | P(lateral) | P10 | P50 | P90 | Incertidumbre |
|---|---|---|---|---|---|---|---|
| 7 d (1 semana) | 52% | 38% | 10% | −6.0% | +0.8% | +7.0% | media |
| 14 d (2 semanas) | 55% | 36% | 9% | −8.5% | +1.5% | +10% | media |
| 30 d (1 mes) | 51% | 40% | 9% | −15% | +1% | +17% | media |
| 90 d (3 meses) | 48% | 45% | 7% | −30% | −2% | +35% | **alta** |

Más: escenarios similares históricos (en qué activos aparecieron y qué pasó), especialistas que intervinieron y sus pesos, indicador *fuera de distribución* y gráfico con soportes/resistencias.

---

## 7. Siguientes pasos

1. Construir **Crypto Dataset v1.0** (20–30 activos, 1D, UTC, con exchange y par registrados).
2. Implementar el Feature Engine y una **línea base** (modelo simple) para tener contra qué comparar.
3. Entrenar encoder + autoencoder y **diseñar formalmente el Scenario Engine** (núcleo conceptual del proyecto).
4. Avanzar según `modulos/10_roadmap_repositorio.md`.
