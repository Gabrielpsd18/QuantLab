# Bloque 1 — El proyecto y su arquitectura

**Expositor 1 · Duración orientativa: 3 minutos**

## Propósito del bloque

Presentar QuantLab ML, el problema que aborda y el recorrido completo desde los datos hasta una simulación de cartera. La audiencia debe entender que es una **plataforma de investigación histórica**, no un sistema que opere automáticamente ni una promesa de ganancias.

## Texto visible recomendado

### QuantLab ML
**Investigación de escenarios y especialistas para futuros de criptomonedas**

**Pregunta del proyecto:** ¿podemos reconocer estructuras de mercado parecidas, medir cómo respondieron distintos enfoques en el pasado y combinar la evidencia sin ocultar la incertidumbre?

**Objetivos**

1. Transformar datos de mercado en variables comparables entre activos.
2. Detectar agrupaciones de comportamientos y situaciones poco conocidas.
3. Comparar especialistas y estilos con evaluación cronológica.
4. Estudiar si una selección conjunta mejora una cartera simulada después de costos.

**Límite principal:** una coincidencia histórica o una buena simulación no predice ni garantiza el próximo resultado.

## Problema e hipótesis para explicar

- Los precios son ruidosos y cambian de comportamiento; una regla fija puede funcionar en un periodo y fallar en otro.
- El proyecto no afirma conocer todas las causas económicas de un movimiento. Busca describir **cómo se comportó el mercado** y comparar ese patrón con ejemplos previos.
- Hipótesis de trabajo: episodios con estructuras observables parecidas pueden aportar evidencia útil sobre qué especialista y estilo conviene estudiar. La similitud es una pista, no una causa ni una certeza.

## Diagrama principal: de extremo a extremo

Usar este diagrama como plano para una ilustración limpia. Mostrar las dos ramas de modelado por separado: el flujo de investigación V3 y el replay de cartera neuronal son relacionados, pero no equivalen a un único sistema de producción validado.

```mermaid
flowchart LR
    A["Fuentes locales<br/>velas y funding de Binance<br/>25 contratos USDT-M"] --> B["Control de datos<br/>fechas, huecos, duplicados<br/>y coherencia"]
    B --> C["Feature Engine<br/>retorno, tendencia,<br/>momentum, volatilidad,<br/>volumen y contexto"]
    C --> D["Representación temporal<br/>ventanas convertidas<br/>en vectores z"]
    D --> E["Escenarios V3<br/>HDBSCAN + GMM<br/>y detección OOD"]
    C --> F["Especialistas<br/>Trend · Reversal · Breakout<br/>Volatility · Momentum"]
    E --> F
    F --> G["Evaluación temporal<br/>HGB y benchmarks<br/>TCN/GRU"]
    G --> H["Política/orquestador<br/>comparación, filtro<br/>o abstención"]
    H --> I["Replay de cartera<br/>capital, costos,<br/>funding y drawdown"]
    I --> J["Streamlit<br/>Mercado · Rendimiento<br/>Cartera · explicación"]
    K["Artefactos locales<br/>Parquet/CSV, modelos<br/>y reportes JSON"] -. "lee / guarda" .-> B
    K -. "lee / guarda" .-> D
    K -. "lee / guarda" .-> G
    K -. "lee / guarda" .-> I
```

### Aclaración para el presentador

- El “intérprete” de resultados no es un chatbot ni un modelo de lenguaje. Son reglas, métricas y visualizaciones que traducen salidas numéricas a conceptos como escenario, probabilidad, costo, riesgo y abstención.
- Los datos y artefactos se guardan principalmente en archivos locales (por ejemplo, Parquet/CSV, pesos de modelos y reportes JSON); no se debe dibujar una base de datos central si no se implementa una.
- El entrenamiento/benchmark de especialistas, los modelos de escenarios y el replay neuronal son componentes diferentes. La existencia de los tres no demuestra que la cadena integrada esté aprobada para uso real.
- No hay conexión de ejecución de órdenes en un exchange en esta presentación.

## Redes neuronales: entradas, salidas y estado

Usar esta tabla como guía para explicar qué calcula cada red. No dibujarlas como un único “cerebro”:

| Componente | Entrada | Salida | Estado que debe comunicarse |
|---|---|---|---|
| Autoencoder temporal de representación | Ventana `X_t` de variables de mercado normalizadas | Vector latente `z_t` y reconstrucción aproximada de la ventana | Resume estructura para comparar escenarios; no predice por sí solo el precio futuro. La configuración documentada usa 16 dimensiones para el estilo táctico y 32 para swing corto/posicional. |
| TCN/GRU como especialistas de comparación | Secuencias causales de variables del especialista hasta la vela de decisión | Estimaciones del desenlace, comparadas con HistGradientBoosting y una referencia nula | Son alternativas experimentales sujetas a comparación, no el modelo ganador por defecto ni modelos aprobados para despliegue. |
| Gating neuronal V3 (nivel 2) | `z_t`, régimen HMM, percentil de volatilidad y salidas de expertos | Pesos por experto y probabilidad de abstención | Es una etapa documentada de la arquitectura; la evidencia CPCV no aprobó su ventaja ni habilitó el nivel. |
| Orquestador temporal neuronal de cartera | Estado en cinco horizontes, candidatas y sus atributos, resultados de casos históricos cerrados y contexto de cartera | Pesos de asignación, incluyendo efectivo, más estimaciones auxiliares de acierto y retorno neto | Rama de replay walk-forward experimental, separada del gating V3 y no conectada a órdenes reales. |

El HMM no es una red neuronal: es un modelo probabilístico de estados utilizado como contexto. El Feature Engine y la interfaz tampoco son redes neuronales.

## Guía visual

1. **Primera pantalla:** nombre grande, subtítulo corto y una pregunta central; incluir una gráfica de velas de fondo muy tenue, sin datos de ganancias.
2. **Segunda pantalla:** tres tarjetas pequeñas: *mercado cambiante*, *patrones comparables*, *evaluación con riesgo*. Evitar un párrafo largo.
3. **Tercera pantalla:** diagrama end-to-end en horizontal para escritorio; en móvil, apilarlo en cuatro franjas: datos, análisis, decisión experimental y evaluación.
4. Añadir debajo del diagrama una mini-ficha de redes neuronales con tres columnas: **entrada → transformación → salida**. Resaltar `X_t → z_t`, `secuencia → estimación` y `candidatas + memoria → asignación/efectivo`.
5. Colores sugeridos: azul = datos; violeta = modelos; verde = evaluación; ámbar = incertidumbre/pendientes. No usar verde para sugerir que una inversión “es segura”.
6. Hacer que la flecha termine en un **reporte/simulación**, no en una orden de compra o venta.

## Guion oral

> “QuantLab ML es una plataforma para estudiar patrones históricos de futuros de criptomonedas. La pregunta no es si podemos saber con certeza qué hará el precio, sino si la estructura observada se parece a casos anteriores y si esa evidencia ayuda a comparar especialistas. Los datos pasan por controles, se convierten en variables, se agrupan o se comparan con casos y luego se evalúan en una cartera simulada. Cada etapa puede fallar; por eso el resultado final es evidencia de investigación, no una promesa.”

**Transición al bloque 2:** “Para entender qué significa que dos situaciones se parezcan, primero veamos qué datos usa el proyecto y cómo construye los escenarios.”

## No mostrar como afirmación

- “La IA predice el mercado” o “el sistema encuentra la estrategia ganadora”.
- “La red neuronal controla el orquestador aprobado”. El replay neuronal es experimental y no tiene aprobación de despliegue.
- “Todos los componentes trabajan en vivo y automáticamente”.
