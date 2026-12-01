# Módulo 05 — Specialist Models (Expertos en técnicas de trading)

## 1. Principio de diseño

Un experto **no es una función ni un indicador**: es una **escuela de trading completa y coherente** que domina una familia de técnicas y sabe aplicarlas de principio a fin (cuándo se dan las condiciones, cuándo entrar, qué confirmar, cuándo está equivocado, qué objetivo esperar).

**Separación de responsabilidades (decisión clave de esta versión):**

| Nivel | Responde a | Dónde vive |
|---|---|---|
| **Experto** | *¿Cómo se aplica correctamente mi técnica y qué resultado produce cuando se dan sus condiciones?* | Módulo 05 |
| **Orquestador** | *¿En qué escenarios es fiable cada experto, a cuál le hago caso ahora y qué hago si discrepan?* | Módulo 06 |

Por tanto, **los expertos se entrenan de forma independiente de los escenarios**. El conocimiento "este experto funciona en este escenario" no se mete dentro del experto: lo aprende el orquestador (módulo 06) a partir del desempeño observado de cada experto dentro de cada escenario (módulo 04).

Motivos de esta separación:
1. **Evita circularidad** (escenario → experto → escenario) y fugas entre módulos.
2. Permite **evaluar cada técnica por sí misma**, sin depender de que el clustering haya salido bien.
3. Si cambian o se reentrenan los escenarios, **no hay que reentrenar los expertos**.
4. Hace medible la pregunta central: *¿qué técnica funciona en qué escenario?* (porque el experto no la responde de antemano).

> Las técnicas son su conocimiento especializado; el Machine Learning aprende **cómo, cuándo y con qué parámetros** aplicarlas.

**Aclaración v2 — corte causal:** el experto **sí ve la estructura de la ventana** (p. ej. las dos líneas de un triángulo, sus pivotes y su compresión), porque es la materia prima de su técnica. **No ve** las estadísticas de resultados posteriores del escenario/clúster ni ningún dato posterior a la fecha de decisión *t*. Su evaluación se hace **fuera de la ventana de formación**, mediante el replay día a día del módulo 12.

---

## 2. Qué es un experto: el *playbook*

Cada experto contiene un **playbook**: un conjunto de reglas **coherentes entre sí**, propias de su técnica. Todo playbook se descompone en los mismos seis bloques:

| Bloque | Pregunta que responde |
|---|---|
| **1. Condiciones de aplicabilidad (setup)** | ¿Se dan hoy las condiciones en que mi técnica tiene sentido? |
| **2. Disparador (trigger)** | ¿Qué evento concreto activa la técnica? |
| **3. Confirmación / filtros** | ¿Qué evidencia adicional distingue una señal buena de una débil? |
| **4. Invalidación y salida** | ¿Qué nivel o evento demuestra que la lectura es errónea? |
| **5. Objetivo y gestión** | ¿Qué recorrido y qué horizonte esperar? |
| **6. Modos de fallo conocidos** | ¿Cómo suele fallar esta técnica? (falsas señales, mercados laterales, etc.) |

**Coherencia de reglas:** las reglas de un playbook se rigen por la lógica de la técnica y no se mezclan arbitrariamente. Ejemplos: el Trend Expert no abre contra la tendencia porque el RSI esté en sobreventa (eso es lógica del Reversal Expert); el Breakout Expert no usa el cruce de medias como disparador. Cada indicador entra al experto **dentro del papel que le asigna su técnica**.

---

## 2b. Un experto trabaja con **varias técnicas**: módulos de técnica + integrador

Cada experto domina varias técnicas (p. ej. el Trend Expert usa medias móviles, MACD, ADX y estructura de máximos/mínimos). Para que **aprenda a usar cada una** y no solo una mezcla opaca de indicadores, su estructura interna es:

1. **Un módulo por técnica.** Recibe solo las variables de su técnica y produce una lectura estándar (estado, dirección, aplicabilidad, calidad de señal). Se entrena y valida por separado frente a su regla fija (V1).
2. **Integrador intra-experto.** Modelo pequeño que aprende **cuándo cada técnica es fiable según el contexto** (p. ej. pesar el MACD cuando el ADX es alto; ignorar cruces de medias cuando es bajo), respetando las reglas de coherencia del playbook.
3. **Salida del experto:** el contrato estándar (§5), con `traza_reglas` que indica qué módulos de técnica aportaron.

Para que cada módulo "sepa cómo funciona su técnica", el conocimiento está documentado y codificado en el **catálogo de técnicas** (`05b_catalogo_tecnicas_trading.md`): fórmula, parámetros estándar, rangos de búsqueda, lectura clásica, rol, condiciones de aplicabilidad, invalidación y modos de fallo. Ese catálogo se traduce a un **registro de técnicas** (`technique_registry`, archivos declarativos) que el código lee, de modo que añadir una técnica no obliga a reescribir el experto.

> Los valores del catálogo (14, 20, 70/30, ADX 25…) son **convenciones de la literatura**: se usan como valores iniciales y rangos acotados de búsqueda, y se reporta la sensibilidad del resultado a cada parámetro para evitar sobreajuste.

---

## 3. Cómo aprende un experto: reglas estructuradas + ML (meta-labeling)

Ni reglas fijas ni una red "caja negra" que ignore la técnica. El esquema:

1. **Generador de eventos (reglas del playbook).** Las reglas del playbook (setup + disparador) detectan los **eventos candidatos** (p. ej. "ruptura del canal Donchian con compresión previa"). Esto codifica la técnica.
2. **Modelo secundario (aprendizaje).** Para cada evento, un modelo aprende **qué eventos funcionan y cuáles fallan** a partir de las variables de confirmación (volumen, volatilidad, distancia a S/R, divergencias, fuerza de tendencia…), y estima la distribución de resultados. Es el *meta-labeling*: las reglas proponen, el ML califica.
3. **Parámetros aprendidos.** Los umbrales de la técnica (N del Donchian, k del Squeeze, nivel de ADX…) se **calibran con datos** en lugar de fijarse a mano, manteniendo la estructura lógica del playbook.
4. **Aplicabilidad aprendida.** Un modelo auxiliar estima *"¿se dan las condiciones de mi técnica ahora?"* (score 0–1), incluso antes de que haya disparador (estado `setup`).

### Etiquetado de resultados
- Etiquetas por **barreras** (triple barrier): objetivo y stop proporcionales a ATR, con límite de tiempo = horizonte (7, 14, 30 y 90 días).
- Resultado medido con la **lógica de salida del propio playbook** (su invalidación y su objetivo), de modo que el experto aprende su técnica completa y no solo "sube/baja".
- Muestras = **eventos**, no todos los días. Menos datos, pero más relevantes; hay que contar episodios **independientes** (no solapados).

### Tres versiones de cada experto (comparación obligatoria)

| Versión | Descripción |
|---|---|
| **V1 — Reglas fijas** | Playbook con parámetros estándar y sin aprendizaje |
| **V2 — ML sobre la técnica** | Playbook + modelo secundario (p. ej. gradient boosting) y parámetros calibrados |
| **V3 — Red neuronal** | CNN/TCN/GRU que además aprende relaciones temporales más complejas, manteniendo eventos y salida del playbook |

V1 y V2 son líneas base de V3. Se conserva la versión más simple que no sea superada de forma significativa fuera de muestra.

---

## 4. Playbooks por experto

> Fórmulas, parámetros, lecturas y fallos de cada técnica mencionada aquí: ver `05b_catalogo_tecnicas_trading.md`.

### Trend Expert — seguimiento y agotamiento de tendencia
- **Técnicas:** SMA, EMA, MACD, ADX, estructura de máximos/mínimos.
- **Setup:** tendencia definida (ADX alto, medias alineadas, máximos y mínimos crecientes/decrecientes).
- **Disparador:** continuación tras retroceso a media, cruce confirmado o nuevo máximo/mínimo.
- **Confirmación:** pendiente, ADX creciente, volumen acompañante.
- **Invalidación:** ruptura del último mínimo/máximo estructural o cierre bajo/sobre la media clave.
- **Objetivo:** continuidad proporcional a ATR; salida por agotamiento.
- **Fallos conocidos:** mercados laterales (whipsaws), giros bruscos.
- **Aprende:** cuándo seguir la tendencia y cuándo puede estar agotándose.

### Reversal Expert — reversión y agotamiento
- **Técnicas:** RSI, Bandas de Bollinger, divergencias, reversión a la media.
- **Setup:** movimiento extendido (distancia a la media, RSI extremo, banda externa).
- **Disparador:** pérdida de impulso (divergencia confirmada, cierre de vuelta dentro de la banda).
- **Confirmación:** cercanía a soporte/resistencia, desaceleración de volatilidad, volumen (recuperación vs rebote débil).
- **Invalidación:** nuevo extremo más allá del anterior.
- **Objetivo:** retorno hacia la media; horizonte corto.
- **Fallos conocidos:** tendencias fuertes ("el RSI < 30 no siempre es oportunidad"), caídas aceleradas.
- **Aprende:** cuándo un movimiento realmente pierde fuerza y cuándo solo se está extendiendo.

### Breakout Expert — rupturas y falsas rupturas
- **Técnicas:** soportes/resistencias, Donchian Channels, volumen, retesteos.
- **Setup:** compresión de rango cerca de un nivel.
- **Disparador:** cierre fuera de la zona (o del canal Donchian).
- **Confirmación:** volumen relativo, expansión de volatilidad, retesteo exitoso.
- **Invalidación:** regreso al interior de la zona (falsa ruptura).
- **Objetivo:** extensión proporcional a la altura de la estructura o a ATR.
- **Fallos conocidos:** falsas rupturas, rupturas sin volumen.
- **Aprende:** distinguir rupturas con continuidad de falsas rupturas.

### Volatility Expert — compresión y expansión de volatilidad
- **Técnicas:** ATR, Bollinger Squeeze, Keltner Channels, expansión de volatilidad.
- **Setup:** percentil de volatilidad bajo (squeeze) o alto (agotamiento de expansión).
- **Disparador:** salida del squeeze (bandas fuera de Keltner) o contracción tras pico.
- **Confirmación:** duración de la compresión, volumen, estructura de rango.
- **Invalidación:** la volatilidad no se expande dentro del plazo esperado.
- **Objetivo:** tamaño esperado de la expansión (no necesariamente dirección).
- **Fallos conocidos:** compresiones que se prolongan; expansión sin dirección útil.
- **Aprende:** cuándo cambian las condiciones de volatilidad y cuánto puede moverse el precio. Su salida principal es **magnitud**, y la dirección es opcional.

### Momentum Expert — aceleración y persistencia
- **Técnicas:** MACD, ROC, RSI, fuerza relativa (frente a BTC/mercado).
- **Setup:** fuerza relativa sostenida o aceleración del ROC.
- **Disparador:** aceleración, o cruce de momentum con confirmación.
- **Confirmación:** fuerza relativa, amplitud del movimiento, volumen.
- **Invalidación:** desaceleración sostenida o cruce inverso.
- **Objetivo:** persistencia del movimiento a horizonte medio.
- **Fallos conocidos:** agotamiento tras aceleraciones extremas.
- **Aprende:** si el movimiento acelera, se desacelera o persiste.

*(Un mismo indicador, como RSI o MACD, puede alimentar a varios expertos; cada uno lo interpreta desde su playbook. Esta redundancia se vigila: ver §8.)*

---

## 5. Contrato de salida estándar (interfaz con el orquestador)

Todos los expertos devuelven la misma estructura, por horizonte (7/14/30/90):

| Campo | Contenido |
|---|---|
| `estado` | `inactivo` · `setup` (condiciones dadas, sin disparador) · `disparado` |
| `aplicabilidad` | Score 0–1: ¿se dan las condiciones de mi técnica? |
| `direccion` | largo · corto · neutral (o solo magnitud, en el Volatility Expert) |
| `p_exito` | Probabilidad calibrada de que el evento alcance su objetivo antes de su invalidación |
| `cuantiles_retorno` | P10–P90 del resultado condicionado al evento |
| `invalidacion` | Nivel relativo de invalidación |
| `objetivo` | Zona de objetivo y horizonte esperado |
| `incertidumbre` | Aleatoria y epistémica |
| `traza_reglas` | Qué reglas del playbook se cumplieron (interpretabilidad y visualización) |
| `plan` | Plan condicional: entrada, invalidación (1R), objetivo, acción si rompe cada lado, tiempo máximo (módulo 12 §3) |
| `espera` | Días que puede esperar y política de revisión, con tope = horizonte |
| `p_equilibrio` | $p^*=(1+c)/(R+1)$: probabilidad mínima para que la operación tenga esperanza positiva |

---

## 6. Entrenamiento

- **Entrada:** variables propias de la técnica (módulo 02). **No** se usan escenarios ni clusters como entrada en la versión base. Como experimento opcional (ablación) se puede probar una variante con $z_t$ como contexto, para medir si aporta algo.
- **Datos:** todos los activos del universo, **balanceando por activo** para que BTC/ETH no dominen; separación cronológica con *purging* y *embargo* y grupos de activos separados (módulo 08).
- **Objetivo:** resultado de los eventos del playbook por horizonte (barreras).
- **Calibración:** `p_exito` calibrada (isotónica / temperature scaling) en validación.
- **Se entrena cada experto por separado** antes de conectarlo al orquestador.

### Definiciones que se fijan antes de entrenar
- **Movimiento lateral:** |retorno| menor que un umbral adaptado a la volatilidad ($k\cdot\sigma_h$) y a los costos.
- **Ruptura válida:** cierre fuera de la zona con confirmación (N cierres o volumen) y sin regresar a la zona en M velas.
- **Referencia de precio:** cierre actual → cierre futuro para investigación; siguiente apertura → apertura futura para backtesting.

---

## 6b. Aprendizaje por episodios y paso del tiempo (v2)

El experto no se evalúa con una etiqueta "sube/baja" sino con **episodios** (módulo 12):

1. **Formación:** dibuja la estructura de su técnica sobre la ventana (30/60/120 velas).
2. **Plan condicional:** entrada, invalidación, objetivo, acciones ante cada ruptura, tiempo máximo. Entra solo si $p>p^*$.
3. **Replay día a día:** el simulador revela una vela por vez; el experto puede mantener, revisar con información ya confirmada, cerrar o **esperar un día más** (tope = horizonte; esperar cuesta).
4. **Resultado en R** tras costos, con MAE/MFE y motivo de cierre; cada episodio se archiva en el **diario de casos** (módulo 14).

**Etapas:** (1) supervisado sobre planes fijos evaluados por replay; (2) añadir esperar/actuar/cerrar con etiquetas retrospectivas; (3) refuerzo offline solo si la etapa 2 mejora fuera de muestra.
**Contrafactuales:** se calcula el resultado de **todos** los candidatos (operados o no) para evitar el sesgo de aprender solo de lo que se operó.
**Datos:** episodios con replay terminado **antes del corte** del pliegue (purga, módulo 13); los últimos episodios del test se evalúan solo a los horizontes ya completos.

## 7. Validación individual de cada experto

Antes de entrar al orquestador, cada experto debe demostrar:

1. **Rendimiento propio** (sin escenarios): métricas de sus eventos (hit-rate, retorno medio, profit factor tras costos, drawdown) frente a V1, a la frecuencia incondicional y a un disparador aleatorio.
2. **Calibración** de `p_exito` y cobertura de sus cuantiles.
3. **Aplicabilidad válida:** que `aplicabilidad` alta se asocie con mejores resultados que baja.
4. **Generalización** a activos no vistos y a periodos posteriores.
5. **Coherencia del playbook:** la traza de reglas es consistente con la técnica (revisión manual de ejemplos).
6. **Experimento nulo:** con series barajadas/sintéticas no debe "encontrar" ventaja.

Un experto **no tiene que ganar siempre**. Puede ser mediocre en promedio y excelente en ciertas condiciones; esa condición la descubre el orquestador. Lo que sí debe cumplir es ser **honesto** (bien calibrado) y **coherente**.

---

## 8. Redundancia entre expertos

Varios expertos comparten indicadores (RSI, MACD), por lo que sus señales pueden estar correlacionadas y contarse dos veces. Se mide la **correlación entre salidas de expertos** y el orquestador la usa para no sobreponderar información duplicada (módulo 06).

---

## 9. Relación con los demás módulos

| Módulo | Relación |
|---|---|
| 02 Feature Engine | Provee las variables de cada técnica (especificadas en 05b) |
| 05b Catálogo de técnicas | Base de conocimiento de cada técnica: cómo funciona, cómo se usa y cómo falla |
| 04 Scenario Engine | **No** alimenta al experto; mide su desempeño por escenario (matriz de compatibilidad) |
| 06 Orquestador | Consume el contrato de salida y aprende en qué escenarios usar a cada experto |
| 09 Riesgo / Visualización | Usa `invalidacion`, `objetivo` y `traza_reglas` para stops y gráficos |

## Estado de implementación

El contrato `fit_episodes` entrena V2 únicamente con episodios resueltos por replay, etiquetados por R neto y calibrados sobre un bloque cronológico separado. `scripts/train_specialist_models.py` ahora dirige al flujo V2 de `scripts/train_specialist_models_v2.py`, que produce validación walk-forward y predicciones OOF; `fit`/`evaluate_dataset` se conservan para reproducir los informes históricos con forward-return, no como flujo V2 canónico. El replay actual aplica planes fijos y barreras; no aprende todavía la política diaria de esperar/revisar/cerrar. V3 temporal permanece pendiente y no se debe confundir con el Gradient Boosting de los informes históricos.
