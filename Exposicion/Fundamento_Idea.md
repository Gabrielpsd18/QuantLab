# Fundamentación académica de la hipótesis de investigación

## 1. La hipótesis central

La propuesta no consiste en construir una inteligencia artificial que piense como un economista. Busca reconocer manifestaciones recurrentes del comportamiento colectivo del mercado para anticipar sus posibles consecuencias.

Una formulación inicial de la hipótesis es:

> El comportamiento colectivo de los participantes del mercado, aunque sea consecuencia de innumerables factores económicos, financieros, políticos y psicológicos, puede manifestarse mediante patrones observables que presentan similitudes estructurales a lo largo del tiempo. Estas manifestaciones pueden identificarse, agruparse y estudiarse mediante modelos especializados, permitiendo anticipar sus posibles resultados sin necesidad de reconstruir todas las causas que las originaron.

La idea fundamental es que **las causas pueden ser diferentes, pero las reacciones observables pueden presentar estructuras similares**.

Por ejemplo, una caída del mercado en 2020 podría deberse a incertidumbre económica y otra en 2024 a problemas de liquidez. Aunque las causas sean distintas, ambas podrían mostrar incremento de ventas, aumento de volatilidad, ruptura de niveles de precios y una posterior recuperación o continuación de la caída.

Esto no significa que situaciones parecidas produzcan resultados idénticos. La hipótesis es que pueden compartir una estructura de comportamiento con consecuencias probabilísticas similares.

## 2. Diferencia entre el enfoque tradicional y la propuesta

### Enfoque de análisis económico tradicional

1. Mercado y participantes: empresas, personas, gobiernos, instituciones, noticias y expectativas.
2. Análisis de causas y contexto: investigación económica, financiera, política y empresarial.
3. Interpretación y decisión.
4. Resultados del mercado.

### Propuesta: reconocimiento de estructuras recurrentes

1. **Mercado y comportamiento colectivo:** todas las causas e interacciones, muchas de ellas desconocidas.
2. **Detección de episodios:** identificación de acontecimientos y singularidades observables.
3. **Clasificación y reconocimiento:** identificación de estructuras similares a situaciones conocidas.
4. **Agentes especializados:** cada modelo estudia un tipo de estructura y aprende sus posibles desenlaces.
5. **Estimación probabilística:** utilización de la experiencia acumulada para estimar posibles resultados.

La propuesta no intenta que un modelo sea un economista. Busca que un conjunto de modelos desarrolle una capacidad parecida a la de un trader experimentado: reconocer situaciones que ya conoce y aplicar el conocimiento adquirido sobre ellas.

## 3. Antecedentes académicos relacionados

Existen varias líneas de investigación que se aproximan a esta propuesta. No todas llegan desde la misma disciplina.

### A. Case-Based Reasoning: aprender de episodios anteriores

El **Case-Based Reasoning (CBR)**, o razonamiento basado en casos, utiliza experiencias anteriores para abordar situaciones nuevas.

Su principio general es:

1. Se almacena una experiencia anterior.
2. Se presenta una situación nueva.
3. Se buscan experiencias históricas similares.
4. Se estudian sus resultados.
5. Se utiliza ese conocimiento para evaluar la situación actual.

Esta lógica se parece a la de un trader que reconoce una estructura que ya ha visto.

Trabajos relevantes:

- **Case-Based Reasoning for Financial Decision Making (1991), Stephen Slade.** Estudia cómo representar computacionalmente la experiencia y las intenciones utilizadas en decisiones financieras.
- **Dynamic Adaptive Ensemble Case-Based Reasoning: Application to Stock Market Prediction (2005), Chun y Park.** Propone un sistema que utiliza razonamiento basado en casos y conjuntos adaptativos para predecir un índice bursátil.
- **Financial Market Monitoring by Case-Based Reasoning (2007).** Utiliza casos históricos para monitorear posibles situaciones de colapso financiero.

**Relación con la propuesta:** una biblioteca de episodios no sería simplemente un almacén de datos históricos. Se parecería a una memoria de experiencias del mercado, de la cual los modelos pueden extraer conocimiento.

Referencias de consulta:
- [Case-Based Reasoning for Financial Decision Making](https://www.google.com/search?q=%22Case-Based+Reasoning+for+Financial+Decision+Making%22+Slade)
- [Dynamic Adaptive Ensemble Case-Based Reasoning](https://www.google.com/search?q=%22Dynamic+Adaptive+Ensemble+Case-Based+Reasoning%22)
- [Financial Market Monitoring by Case-Based Reasoning](https://www.google.com/search?q=%22Financial+Market+Monitoring+by+Case-Based+Reasoning%22)

### B. Market Regime Detection: reconocer comportamientos recurrentes

Esta línea investiga cómo identificar estados o regímenes del mercado a partir de características observables.

Un trabajo relevante es **Classification of Normal and Abnormal Regimes in Financial Markets (2018)**, de Jun Chen y Edward P. K. Tsang. Estudia cómo identificar regímenes normales y anormales en diez mercados financieros utilizando *Directional Changes*. Los autores investigan características estadísticas compartidas entre regímenes normales de diferentes mercados.

Otro trabajo es **Detecting Market Pattern Changes: A Machine Learning Approach (2022)**, de Mustafa, Lin y Kakinaka. Utiliza redes neuronales para reconocer patrones del mercado y detectar cuándo cambia su estructura. Analiza el mercado estadounidense entre 2000 y 2021 y encuentra cambios estructurales asociados temporalmente con acontecimientos históricos.

**Relación con la propuesta:** las estructuras de comportamiento pueden reconocerse mediante propiedades observables, pero no necesariamente permanecen constantes. El sistema debe reconocer similitudes y cambios.

Referencias de consulta:
- [Classification of Normal and Abnormal Regimes in Financial Markets](https://www.google.com/search?q=%22Classification+of+Normal+and+Abnormal+Regimes+in+Financial+Markets%22)
- [Detecting Market Pattern Changes: A Machine Learning Approach](https://www.google.com/search?q=%22Detecting+Market+Pattern+Changes%22+machine+learning)

### C. Mixture of Experts: modelos especializados

La arquitectura **Mixture of Experts (MoE)** utiliza distintos modelos, cada uno especializado en una parte del problema, y un mecanismo que determina qué especialista debe intervenir.

Ejemplos de posibles especialistas:

| Especialista | Comportamiento que estudia |
|---|---|
| Experto de tendencias | Continuidad de movimientos |
| Experto de rupturas | Rupturas de estructuras |
| Experto de reversión | Cambios de dirección |
| Experto de volatilidad | Expansiones y contracciones |
| Experto de consolidación | Mercados laterales |

Un trabajo relacionado es **Mixture-of-Linear-Experts for Long-term Time Series Forecasting (2024)**, publicado en AISTATS. Propone modelos especializados en diferentes patrones temporales, coordinados mediante un mecanismo de selección adaptativa.

También se mencionó **Hybrid Recurrent Expert Gating (2026)**, que utiliza especialistas LSTM, GRU y RNN para adaptarse a diferentes condiciones del mercado. Esta referencia debe verificarse bibliográficamente antes de citarla en un trabajo académico.

**Relación con la propuesta:** los modelos no tienen que aprender a resolver exactamente el mismo problema. Pueden desarrollar capacidades diferenciadas.

Referencia de consulta:
- [Mixture-of-Linear-Experts for Long-term Time Series Forecasting](https://www.google.com/search?q=%22Mixture-of-Linear-Experts+for+Long-term+Time+Series+Forecasting%22)

### D. Event-Based Sampling: detectar acontecimientos en lugar de analizar cada instante

En *Advances in Financial Machine Learning*, Marcos López de Prado desarrolla el muestreo basado en eventos y el filtro CUSUM.

La idea es que no todas las observaciones del mercado tienen el mismo valor informativo. En lugar de estudiar cada intervalo temporal indiscriminadamente, se pueden seleccionar acontecimientos que representen movimientos significativos.

El filtro CUSUM detecta desviaciones acumuladas respecto de un comportamiento esperado y genera observaciones cuando se supera determinado umbral.

**Relación con la propuesta:**

- No es necesario activar a todos los especialistas en cada vela.
- Primero se identifica un acontecimiento relevante.
- Se construye un episodio alrededor de ese acontecimiento.
- Los especialistas estudian el episodio y su evolución.
- El resultado se incorpora al conocimiento histórico.

CUSUM no descubre por sí mismo una razón económica. Detecta un cambio observable que merece ser estudiado.

Referencia:
- Marcos López de Prado, *Advances in Financial Machine Learning* (2018).

## 4. Comparación de las líneas académicas

| Línea académica | Qué intenta resolver | Relación con la propuesta |
|---|---|---|
| Case-Based Reasoning | Aprender de experiencias anteriores | Memoria de episodios |
| Regime Detection | Reconocer estados y cambios del mercado | Identificación de comportamientos |
| Event-Based Sampling | Seleccionar acontecimientos informativos | Detección de episodios |
| Mixture of Experts | Distribuir problemas entre modelos especializados | Agentes especializados |
| Pattern Recognition | Identificar estructuras similares | Reconocimiento de situaciones conocidas |

Que estas líneas existan individualmente no significa que la arquitectura completa ya haya sido estudiada de la misma manera.

Una pregunta de investigación que integra estas ideas sería:

> ¿Puede un sistema basado en episodios históricos y modelos especializados reconocer estructuras recurrentes del comportamiento del mercado y utilizar ese conocimiento para estimar resultados futuros?

## 5. Una distinción teórica importante: explicar causas y reconocer manifestaciones

Hay que diferenciar dos afirmaciones:

1. **Explicar por qué las personas actuaron de determinada manera.**
2. **Reconocer cómo se manifestó colectivamente esa actuación y qué consecuencias suele tener.**

El sistema descrito está mucho más cerca de la segunda.

Por ejemplo, si detecta una ruptura acompañada de un incremento del volumen, no puede asegurar que ocurrió porque los inversionistas perdieron confianza. Podría deberse a liquidaciones, noticias, cambios de liquidez o varios factores simultáneos.

Sin embargo, sí puede estudiar qué características presentan situaciones similares y qué resultados siguieron históricamente.

Esto evita atribuirle al modelo una capacidad de comprender motivaciones humanas que no necesariamente puede observar.

## 6. Correspondencia entre la idea y QuantLab ML V3

La arquitectura documentada de QuantLab ML V3 puede relacionarse conceptualmente con estas líneas:

| Componente del sistema | Función conceptual | Línea relacionada |
|---|---|---|
| Detección de acontecimientos | Identificar movimientos significativos y generar episodios candidatos | Event-Based Sampling |
| Construcción de experiencias | Registrar contexto, estructura, plan y evolución posterior | Case-Based Reasoning |
| Especialización | Estudiar determinadas técnicas y estructuras | Mixture of Experts |
| Evaluación de resultados | Estudiar desenlaces, riesgo, costos y rendimiento neto | Aprendizaje empírico |
| Estimación ante nuevos episodios | Utilizar conocimiento adquirido para evaluar situaciones nuevas | Reconocimiento de patrones |

Hay algo que debe comprobarse en la implementación: que los especialistas realmente aprendan capacidades diferenciadas y no sean simplemente modelos con nombres o configuraciones distintas. La especialización debe demostrarse experimentalmente.

## 7. Posible espacio de originalidad de la investigación

No sería correcto afirmar que se ha inventado una metodología completamente nueva. Existen antecedentes desde 1991 en razonamiento financiero basado en episodios, y posteriormente se desarrollaron técnicas de detección de regímenes, muestreo de eventos y modelos especializados.

La posible contribución podría estar en la integración de estas ideas y en la forma de plantear el problema.

Se pueden distinguir tres niveles:

| Nivel | Pregunta |
|---|---|
| Detección | ¿Qué acontecimientos merecen convertirse en episodios? |
| Especialización | ¿Qué estructuras recurrentes puede aprender cada especialista? |
| Generalización | ¿Puede el conocimiento adquirido en episodios anteriores servir para interpretar situaciones nuevas, incluso si sus causas son diferentes? |

El tercer nivel es especialmente interesante.

Por ejemplo, un especialista aprende una estructura de ruptura en Bitcoin. Posteriormente aparece una estructura semejante en Ethereum, pero bajo condiciones económicas diferentes.

Las preguntas son:

- ¿Puede reconocerla?
- ¿Su conocimiento sigue siendo útil?
- ¿Qué diferencias hacen que su predicción deje de ser válida?

Estas preguntas pueden convertirse en pruebas experimentales de transferencia y generalización.

## 8. Formulación propuesta de la hipótesis

### Hipótesis general de investigación

> El comportamiento colectivo de los participantes de los mercados financieros puede manifestarse mediante estructuras observables recurrentes, aun cuando las circunstancias y causas que las originan sean diferentes. Mediante la detección sistemática de episodios y el entrenamiento de modelos especializados en determinadas estructuras de comportamiento, es posible identificar similitudes entre situaciones históricas y actuales, y estimar probabilísticamente sus posibles desenlaces.

### Principio fundamental

> No es necesario reconstruir todas las causas que originan un comportamiento para estudiar sus manifestaciones recurrentes y aprender de sus consecuencias.

Esta formulación debe entenderse como una hipótesis por contrastar, no como una conclusión demostrada.

## 9. Investigaciones recomendadas para comenzar

Las siguientes cinco referencias fueron priorizadas por su relación conceptual con la propuesta:

1. **Case-Based Reasoning for Financial Decision Making (1991)** — Stephen Slade. Para estudiar la memoria de experiencias y cómo un sistema puede aprender de episodios anteriores.
2. **Classification of Normal and Abnormal Regimes in Financial Markets (2018)** — Jun Chen y Edward P. K. Tsang. Para estudiar cómo reconocer comportamientos similares entre distintos mercados.
3. **Dynamic Adaptive Ensemble Case-Based Reasoning (2005)** — Se-Hak Chun y Yoon-Joo Park. Para investigar la combinación de experiencias históricas y modelos adaptativos.
4. **Mixture-of-Linear-Experts (2024)** — Ronghao Ni y colaboradores. Para estudiar cómo conseguir que distintos modelos aprendan patrones temporales especializados.
5. **Detecting Market Pattern Changes (2022)** — Andy Ali Mustafa, Ching-Yang Lin y Makoto Kakinaka. Para comprender cómo detectar cambios en estructuras previamente aprendidas.

Los títulos, autores, años y datos editoriales deben comprobarse en las publicaciones originales antes de incorporarlos a la bibliografía definitiva.

## 10. Pregunta experimental central

Antes de concentrarse en agregar más especialistas o mejorar algoritmos, conviene comprobar una cuestión más profunda:

> ¿Las estructuras de comportamiento que reconoce un especialista son transferibles entre episodios con causas, periodos y condiciones diferentes?

Si la respuesta es afirmativa, habría evidencia a favor del fundamento principal de la propuesta.

Si no lo es, también sería un resultado valioso: significaría que los patrones aparentemente similares dependen de condiciones contextuales que el sistema debe aprender a distinguir.

### Tres experimentos propuestos

**1. Repetición temporal**

Entrenar con episodios antiguos y evaluar con episodios posteriores, respetando estrictamente el orden temporal.

**2. Transferencia entre activos**

Entrenar con determinados contratos y evaluar en otros que no participaron en el entrenamiento.

**3. Transferencia entre contextos**

Identificar estructuras similares que ocurrieron bajo condiciones de mercado diferentes y comprobar si el especialista conserva su capacidad predictiva.

### Evaluación

Los resultados deberían medirse mediante:

- Rendimiento neto de costos.
- Calibración probabilística.
- Estabilidad fuera de muestra.
- Comparación con un modelo generalista.
- Comparación con modelos sin especialización.
- Robustez ante cambios de régimen.
- Desempeño por activo, estilo y tipo de episodio.

Es importante evitar fugas de información temporal: los datos utilizados para formar, etiquetar o seleccionar episodios de entrenamiento no deben incorporar información futura que no estaría disponible al tomar la decisión.

---

## Conclusión

La idea tiene antecedentes académicos sólidos, pero no se reduce a utilizar varios modelos para predecir precios.

Su fundamento más interesante es **construir conocimiento a partir de experiencias recurrentes del mercado y distribuir ese conocimiento entre especialistas capaces de reconocer situaciones nuevas**.

La contribución de QuantLab debería evaluarse no solo por su capacidad de predecir, sino por demostrar que:

1. Los episodios representan acontecimientos informativos y comparables.
2. Los especialistas aprenden capacidades realmente diferenciadas.
3. Las estructuras reconocidas contienen información útil sobre desenlaces futuros.
4. Ese conocimiento puede generalizarse a periodos, activos o contextos distintos.
5. La ventaja se mantiene después de costos, riesgo y validación fuera de muestra.

La dirección de investigación más prometedora es estudiar la generalización del conocimiento entre episodios: comprobar si una estructura observable puede conservar valor predictivo aunque cambien las circunstancias que la originaron.
