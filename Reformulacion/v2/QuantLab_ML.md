# QuantLab ML — Documento principal de arquitectura (v2.0)

> Plataforma de investigación cuantitativa basada en **descubrimiento automático de escenarios**, **expertos en técnicas de trading que aprenden por episodios** y un **orquestador** que aprende cuándo usar a cada experto. Salida **probabilística**, no una señal binaria de comprar/vender.

**Novedades de la v2:** horizontes 7/14/30/90 con ventanas por escala; episodio con paso del tiempo simulado; nueva división de datos (fechas globales + monedas reservadas); orquestador entrenado con salidas fuera de muestra; diario de casos; admisión de monedas. Resumen en `CAMBIOS_v2.md`.

---

## 1. Idea central

Los traders analizan estructuras del gráfico (tendencia, soportes, triángulos, compresión de volatilidad, ruptura…) y razonan en términos de **escenarios** y de qué **técnica** aplica a cada uno. QuantLab ML **traduce esa intuición a matemáticas**:

1. Tomar una ventana de mercado (30, 60 o 120 velas según el horizonte).
2. Convertirla en una **representación matemática** (embedding) y descubrir estructuras que **se repiten** (escenarios).
3. Hacer que **expertos en técnicas** formulen un **plan condicional** sobre esa estructura (entrada, invalidación, objetivo, qué hacer si rompe).
4. **Simular el paso del tiempo** día a día para saber si el plan funcionó, sin conocer el futuro.
5. Un **orquestador** aprende en qué escenarios es fiable cada experto y cómo combinarlos o abstenerse.
6. Entregar una **distribución de resultados** (probabilidades, rangos, incertidumbre) y un gráfico que explique la decisión.

**Definición de escenario:** estructura matemática recurrente en el comportamiento del precio, volumen y volatilidad, captada a partir de los datos, a la que se asocia una distribución empírica de resultados futuros.

**Qué NO es:** no reemplaza a un economista, no usa noticias; modela la *reacción humana traducida a números*. No promete predecir el futuro: estima **distribuciones condicionadas a la información disponible**.

---

## 2. Decisiones de diseño

| Decisión | Elección v2 |
|---|---|
| Descubrimiento de escenarios | Automático (sin etiquetas técnicas iniciales); las reglas técnicas solo como referencia de interpretación y visualización |
| Universo | Criptomonedas (20–30 de entrenamiento). **El usuario elige sus monedas**: generalización a monedas nuevas = requisito del producto (módulo 14) |
| Temporalidad | Diaria (1D, UTC); 4H para resolver el orden intra-vela y como extensión |
| **Horizontes** | **7, 14, 30 días + 90 días exploratorio** (propuesta; se confirma con una rejilla de horizontes sobre los datos, módulo 07) |
| **Ventanas de entrada** | **30 velas (7 d) · 60 (14 y 30 d) · 120 (90 d)**; bibliotecas de escenarios **por escala** |
| Salida | Escenarios + probabilidades + rangos + magnitud esperada, por horizonte |
| Expertos | Escuelas de trading con playbook coherente, varias técnicas (módulo de técnica + integrador), **independientes de los resultados de los escenarios** pero que **sí ven la estructura de la ventana** |
| **Aprendizaje de expertos** | **Por episodios** con plan condicional y **replay día a día** (módulo 12) |
| Versiones de cada experto | V1 reglas fijas · V2 ML sobre la técnica · V3 red neuronal |
| Orquestador | Matriz de competencia + gating + arbitraje + abstención, **entrenado con salidas fuera de muestra** |
| **División de datos** | **Fechas globales + walk-forward + monedas reservadas + purga por replay** (módulo 13) |
| Desarrollo | Validar cada módulo por separado antes de conectarlos |

---

## 3. Arquitectura general

```
01 Crypto Data Engine
        ↓
02 Feature Engine  (variables normalizadas, independientes del precio nominal)
        ↓
03 Market Representation Engine  (CNN1D/TCN + Autoencoder → embedding z_t, por escala)
        ↓
04 Scenario Discovery Engine  (HDBSCAN · GMM · HMM opcional · OOD)  →  Biblioteca de escenarios
        ↓                                                                   ↓
05 Expertos en técnicas  ←─ 12 Episodios y simulador (replay día a día) ─→ 14 Diario de casos
   (Trend · Reversal · Breakout · Volatility · Momentum)                       ↓
        ↓                                                                   ↓
06 Orquestador  ←──────────────────────────────────────────────────────────┘
        ↓
07 Probabilistic Forecast Engine  (7 · 14 · 30 · 90 días)
        ↓
08 Evaluación y validación (+13 División de datos)  ·  09 Riesgo · Backtesting · Visualización
```

**Nota de diseño:** los expertos (05) se alimentan del Feature Engine y de la **estructura** de la ventana; no usan las estadísticas de resultados de los clústeres. El orquestador (06) conecta ambos mundos y aprende en qué escenarios es fiable cada experto.

### Módulos

| # | Módulo | Archivo |
|---|---|---|
| 01 | Crypto Data Engine | `modulos/01_data_engine.md` |
| 02 | Feature Engine | `modulos/02_feature_engine.md` |
| 03 | Market Representation Engine | `modulos/03_representation_engine.md` |
| 04 | Scenario Discovery Engine | `modulos/04_scenario_engine.md` |
| 05 | Specialist Models (expertos / playbooks) | `modulos/05_specialist_models.md` |
| 05b | Catálogo de técnicas de trading | `modulos/05b_catalogo_tecnicas_trading.md` |
| 06 | Orquestador (Meta-Model) | `modulos/06_meta_model.md` |
| 07 | Probabilistic Forecast Engine | `modulos/07_forecast_engine.md` |
| 08 | Evaluación y validación | `modulos/08_evaluacion_validacion.md` |
| 09 | Riesgo, Backtesting y Visualización | `modulos/09_riesgo_backtesting_visualizacion.md` |
| 10 | Hoja de ruta y repositorio | `modulos/10_roadmap_repositorio.md` |
| 11 | Redes neuronales | `modulos/11_redes_neuronales.md` |
| **12** | **Episodios y simulador** (nuevo) | `modulos/12_episodios_y_simulador.md` |
| **13** | **División de datos y validación** (nuevo) | `modulos/13_division_de_datos_y_validacion.md` |
| **14** | **Diario de casos y admisión de monedas** (nuevo) | `modulos/14_diario_de_casos_y_admision.md` |

---

## 3b. Expertos y orquestador

**Expertos = escuelas de trading completas.** Cada experto tiene un *playbook* (condiciones, disparador, confirmación, invalidación, objetivo, modos de fallo) y varias técnicas; internamente hay un **módulo por técnica** (con fórmula, parámetros y fallos documentados en `05b`) y un **integrador** que aprende cuándo es fiable cada una según el contexto. Las reglas generan los eventos y el ML aprende parámetros y qué eventos funcionan (*meta-labeling*). Detalle en `05` y `05b`.

**Orquestador = quien aprende a usar a los expertos.** Tres capas: (A) **matriz de competencia** escenario × experto × horizonte; (B) **gating neuronal** de pesos según contexto; (C) **arbitraje de conflictos y abstención**. En v2 se entrena con **salidas fuera de muestra** de los expertos y **simula inversión** (capital, riesgo, correlación con BTC, costos) para calibrar umbrales y tamaño, mientras que los pesos se aprenden con pérdidas de pronóstico estables. Detalle en `06`.

## 3c. Episodios y paso del tiempo

Un experto aprende y se evalúa como un trader: formula la estructura (p. ej. las dos líneas de un triángulo), emite un **plan condicional** (entrada, invalidación = pérdida de 1R, objetivo, qué hacer si rompe el lado favorable, tiempo máximo), y el simulador **revela un día a la vez** hasta que el plan se resuelve. Puede "pedir un día más" hasta un tope igual al horizonte. Entra solo si su probabilidad calibrada supera el punto de equilibrio $p^*=(1+c)/(R+1)$. Se calculan también los **contrafactuales** de lo que no operó. Detalle en `12`.

**Regla del corte causal:** el experto usa la ventana y su estructura, la historia previa y otras monedas en la misma fecha; **no** usa estadísticas de resultados del escenario en la formulación ni datos posteriores a la decisión.

## 3d. División de datos

Cortes **por fechas globales** (iguales para todas las monedas) con **walk-forward** (F1–F4 y test final 2025 usado una sola vez), **~5 monedas reservadas** que nunca se entrenan, **purga** igual al margen del replay y un **ensayo en vivo** final que simula el uso real. Calendario anidado: los expertos generan salidas fuera de muestra con las que se entrena el orquestador. Detalle en `13`.

---

## 4. ¿Lo aprendido en una moneda sirve en otra?

Es la **hipótesis central**, y como el usuario elegirá sus monedas, es también un **requisito del producto**:

- **Por qué podría funcionar:** con variables normalizadas, BTC y DOGE pueden compartir "forma"; la psicología de mercado (compresión previa a ruptura, euforia, miedo) es similar entre activos.
- **Por qué podría fallar:** la estructura puede repetirse pero **el resultado posterior difiere** (liquidez, capitalización, correlación con BTC).
- **Cómo se mide:** monedas reservadas × periodo futuro (módulo 13).
- **Cómo se protege el uso:** **admisión de monedas** con bandera de fuera de distribución y niveles `admitida / con advertencia / no admitida` (módulo 14); el contexto del activo entra al orquestador.

---

## 5. Advertencias metodológicas

1. **Pocos episodios independientes a horizontes largos.** Sobre ~2 200 velas por moneda: 7 d ≈ 310, 14 d ≈ 155, 30 d ≈ 73, **90 d ≈ 24** episodios no solapados por moneda (y en un año de test, 90 d ≈ 4). Las monedas están muy correlacionadas: la muestra efectiva es menor. **El horizonte de 90 días es exploratorio.**
2. **Calendario compartido.** Dividir solo por monedas, o por tiempo con cortes distintos, filtra información entre entrenamiento y test; por eso se usan fechas globales (módulo 13).
3. **Fuga por replay.** Un episodio de entrenamiento no puede terminar después del corte; se aplica purga.
4. **Datos de "5 años estables" ≠ representativos.** Pocos regímenes; evaluar por pliegue y por régimen.
5. **Sesgo de supervivencia.** Incluir monedas delistadas o que perdieron liquidez.
6. **Descubrir un clúster ≠ descubrir una oportunidad.** Cada escenario debe demostrar ventaja fuera de muestra tras costos.
7. **Complejidad justificada.** Cada red debe superar una línea base simple.
8. **Probabilidades calibradas.** Un "70 %" solo vale si el 70 % se cumple.
9. **Sesgo de selección en el aprendizaje.** Aprender solo de lo operado sesga; se usan contrafactuales (módulo 12).
10. **Orden intra-vela.** Si una vela toca stop y objetivo, se asume el caso peor hasta resolver con 4H.
11. **Optimizar ganancia simulada con pocas operaciones memoriza la historia.** El simulador calibra umbrales; los pesos se aprenden con pérdidas de pronóstico.

---

## 6. Resultado esperado (ejemplo ilustrativo, valores ficticios)

**BTC/USDT — escenario: consolidación con volatilidad decreciente**

| Horizonte | P(+) | P(−) | P(lateral) | P10 | P50 | P90 | Incertidumbre |
|---|---|---|---|---|---|---|---|
| 7 d | 52% | 38% | 10% | −6.0% | +0.8% | +7.0% | media |
| 14 d | 55% | 36% | 9% | −8.5% | +1.5% | +10% | media |
| 30 d | 50% | 42% | 8% | −15% | +1.0% | +18% | media-alta |
| 90 d (exploratorio) | 48% | 45% | 7% | −30% | −2% | +35% | **alta** |

Más: plan condicional del experto con mayor peso (entrada, invalidación, objetivo), escenarios similares históricos (casos del diario), expertos que intervinieron y bandera fuera de distribución.

---

## 7. Siguientes pasos

1. **Crypto Dataset v1.0** (20–30 monedas, 1D, UTC, hasta 2025-12-31) y **registro de las monedas reservadas** antes de entrenar.
2. Feature Engine + **línea base simple** + **rejilla de horizontes** (3–90 d) para confirmar 7/14/30/90.
3. **Motor de episodios y simulador** con tests de look-ahead (módulo 12) y **protocolo de división** definido (módulo 13).
4. Encoder + autoencoder por escala y Scenario Engine.
5. Expertos: módulos de técnica → integrador → V1/V2/V3 con replay.
6. Orquestador con salidas fuera de muestra; ensayo en vivo final.
