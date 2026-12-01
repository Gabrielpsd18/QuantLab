# Bloque 2 — Datos y escenarios

**Expositor 2 · Duración orientativa: 3 minutos**

## Propósito del bloque

Explicar de dónde provienen los datos, qué intervalos se comparan y qué significa “escenario” en este proyecto. La audiencia debe salir entendiendo que un escenario resume una forma de comportamiento, no una explicación causal ni una predicción segura.

## Texto visible recomendado

### Datos de mercado

- **Fuente primaria:** contratos perpetuos Binance USDT-M.
- **Universo de investigación:** 25 contratos; la cobertura temporal varía según activo y escala.
- **Escalas:** 15 minutos, 1 hora, 4 horas, 1 día, 3 días y vela semanal UTC.
- **Contexto adicional:** tasas de financiación cuando están disponibles.
- La vela semanal abre el lunes en UTC; en la interfaz se presenta como el estilo de 7 días.

Cada vela contiene apertura, máximo, mínimo, cierre y volumen. Las features derivadas resumen retornos, tendencia, momentum, volatilidad, volumen y contexto entre activos. Antes del modelado se revisan fechas, duplicados, huecos y discrepancias entre escalas; las fechas dudosas no se deben ocultar como si fueran datos exactos.

### ¿Cómo se construye un escenario?

1. Se forma una ventana con información disponible al cierre de la vela.
2. Un modelo de representación resume esa ventana como un vector numérico `z`.
3. **HDBSCAN** busca grupos densos sin obligar a que cada observación pertenezca a un grupo y puede marcar ruido.
4. **GMM** produce pertenencias suaves: una observación puede tener afinidad con más de un grupo.
5. Una revisión de densidad/distancia marca casos alejados de lo conocido (**OOD**, fuera de distribución).
6. La estabilidad de los grupos se compara entre bloques o reajustes con **ARI**; un clúster inestable no se debe presentar como una categoría fiable.

En paralelo, el HMM diario de BTC aporta un contexto de régimen de mercado. Ese régimen es una señal contextual distinta de los grupos locales de escenarios; no sustituye al análisis del escenario ni implica por sí mismo dirección futura.

## Diagrama visual: capas de escenario

```mermaid
flowchart TB
    A["Vela cerrada + historial<br/>OHLCV y variables disponibles"] --> B["Feature Engine<br/>normaliza precio, tendencia,<br/>momentum, volatilidad, volumen"]
    B --> C["Representación<br/>ventana → vector z"]
    C --> D["HDBSCAN<br/>grupos densos o ruido"]
    D --> E["GMM<br/>afinidad por escenario P(Sₖ | z)"]
    C --> F["Control OOD<br/>¿está lejos de los casos conocidos?"]
    E --> G["Ficha de escenario<br/>afinidades + ejemplos<br/>+ estabilidad ARI"]
    F --> G
    H["Retornos diarios BTC"] --> I["HMM<br/>contexto de régimen"]
    G --> J["Contexto para especialistas<br/>no es señal de trading"]
    I --> J
```

## Segunda capa: memoria de casos del replay neuronal

No confundir el agrupamiento de escenarios con la memoria del orquestador temporal. En el replay experimental, el sistema compara el estado multihorizonte actual con episodios pasados ya cerrados. Solo puede recuperar resultados cuyo desenlace era conocido para esa fecha simulada.

```mermaid
flowchart LR
    A["Estado actual<br/>1h · 4h · 1d · 3d · 1w"] --> B["Comparar con memoria<br/>de episodios cerrados"]
    B --> C["Casos parecidos<br/>similitud + tamaño efectivo"]
    C --> D["Resumen histórico<br/>aciertos, retorno neto,<br/>variabilidad e incertidumbre"]
    D --> E["Entrada de contexto<br/>para el selector neuronal"]
```

La **similitud no es el porcentaje de probabilidad de ganar**. El resultado histórico de los casos recuperados tampoco garantiza que el episodio actual se comporte igual.

## Conceptos que sí conviene definir

- **Feature:** medida calculada a partir de datos, por ejemplo, volatilidad relativa al precio.
- **Representación `z`:** resumen numérico de una ventana que permite comparar su forma.
- **Clustering:** agrupación de observaciones que se parecen en ese espacio numérico.
- **OOD:** observación suficientemente distinta de lo aprendido; es una alerta para ser prudente.
- **ARI:** indicador de cuánto se parecen las agrupaciones al repetir el análisis. No mide rentabilidad.
- **HMM:** modelo que resume cambios de régimen a partir de secuencias; no “ve” causas ocultas ni anticipa con certeza.

## Guía visual

1. Mostrar una vela y, debajo, seis bandas pequeñas de variables (retorno, tendencia, momentum, volatilidad, volumen y financiación/contexto).
2. Representar el vector `z` como un punto que viaja a un mapa de grupos; dibujar los puntos OOD fuera del contorno con color ámbar.
3. A un lado, mostrar el HMM como una banda temporal de estados contextuales, con una etiqueta “contexto, no señal”.
4. Para la memoria, ilustrar una situación actual y tres casos pasados conectados por líneas de similitud; añadir la nota “solo episodios cerrados hasta esa fecha”.
5. No representar similitud con medidores de “probabilidad de éxito”. Mantener separadas visualmente similitud, frecuencia histórica y probabilidad calibrada.

## Guion oral

> “Los datos vienen de futuros perpetuos y no todos los activos tienen la misma historia disponible. El sistema resume cada ventana en variables comparables y en una representación numérica. HDBSCAN encuentra zonas densas, GMM expresa afinidades y un control OOD avisa cuando el caso se aleja de lo conocido. Además, el HMM ofrece contexto diario. En la rama neuronal se consulta una memoria temporal de casos ya cerrados. Son herramientas para organizar evidencia: ninguna dice que el futuro vaya a repetir el pasado.”

**Transición al bloque 3:** “Con los datos y escenarios definidos, veamos quién analiza cada tipo de comportamiento y cómo se intenta combinar sus resultados.”

## Límites que deben aparecer en letra legible

- La cobertura y calidad varían por activo y temporalidad; hay fechas discrepantes auditadas y puestas en cuarentena.
- Una agrupación estable estadísticamente no es necesariamente útil económicamente.
- 3D y semanal/7D tienen modelos y resultados diagnósticos, pero no están aprobados para despliegue.
- No afirmar que los escenarios representan causas económicas reales; representan similitudes en variables observadas.
