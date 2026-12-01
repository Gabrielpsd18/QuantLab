# Bloque 3 — Especialistas y orquestador

**Expositores 3 y 4 · Duración conjunta orientativa: 5–6 minutos**

## Propósito del bloque

Mostrar cómo se diferencian estilo y especialista, qué hace el orquestador y cuál es el estado real de la implementación. Esta es la sección técnica principal; mantener el vocabulario claro y presentar por separado el flujo V3 y el replay neuronal experimental.

## Parte A — Expositor 3: especialistas y estilos

### Idea visible

**Estilo = cuánto dura el análisis.**  
**Especialista/técnica = qué tipo de comportamiento intenta reconocer.**

| Estilo | Escala que lo representa |
|---|---|
| Táctico | 1 hora |
| Swing corto | 4 horas |
| Posicional | 1 día |
| Swing 3D | 3 días |
| Swing 7D | vela semanal UTC |

Los cinco grupos de especialistas son **Trend, Reversal, Breakout, Volatility y Momentum**. Cada uno aporta una perspectiva diferente. Ejemplos sencillos: Trend observa persistencia direccional; Reversal busca señales de agotamiento/rebote; Breakout observa salida de rangos; Volatility caracteriza expansión o compresión; Momentum observa aceleración. Son familias de reglas/modelos, no personas expertas ni estrategias infalibles.

Un mismo activo puede tener análisis de varios estilos y especialistas a la vez. El orquestador debe comparar las candidatas con la evidencia disponible, considerar costos y límites de riesgo, o abstenerse. La salida de un especialista no equivale por sí sola a una orden.

### Diagrama: propuesta y evaluación de un especialista

```mermaid
flowchart LR
    A["Activo + vela cerrada"] --> B["Estilo elegido<br/>1h / 4h / 1d / 3d / 7d"]
    B --> C["Escenario y contexto"]
    C --> D["Especialista<br/>Trend / Reversal / Breakout<br/>Volatility / Momentum"]
    D --> E["Candidata<br/>dirección, horizonte,<br/>estimación y riesgo"]
    E --> F["Evaluación temporal<br/>con costos y benchmark"]
    F --> G{"¿Evidencia suficiente<br/>y pasa los filtros?"}
    G -->|No| H["Abstención / diagnóstico"]
    G -->|Sí, solo en evaluación| I["Candidata simulada<br/>no orden real"]
```

### Qué explicar y qué omitir

- Explicar con **un solo ejemplo** cómo el estilo de 4h y el especialista Breakout responden preguntas diferentes.
- No enumerar todos los indicadores técnicos ni parámetros. Para eso está **Guía de técnicas**.
- Aclarar que los 3D/7D existen en modelos y en la interfaz, pero sus pruebas integradas no los han autorizado para despliegue.

## Parte B — Expositor 4: el orquestador neuronal

### Qué hace la rama experimental

El `TemporalWalkForwardOrchestrator` genera estados en cinco horizontes y consulta una memoria causal de episodios cerrados. Una red con atención sobre el conjunto de candidatas estima pesos de asignación, acompañados por salidas auxiliares de acierto y retorno neto. La política puede dejar una parte alta del saldo en efectivo; después se aplican los límites de exposición de la simulación.

El aprendizaje walk-forward avanza por ventanas cronológicas: entrena con el historial anterior y simula el siguiente tramo. Esta secuencia reduce el uso accidental de información futura dentro de la simulación, pero no elimina todos los sesgos posibles ni convierte la evaluación en prueba prospectiva.

### Diagrama: selección neuronal en el replay

```mermaid
flowchart TB
    A["Estado multihorizonte<br/>del mercado"] --> C["Representación de candidatas"]
    B["Memoria causal<br/>casos con salida anterior<br/>a la fecha simulada"] --> C
    C --> D["Atención entre candidatas<br/>estilo + especialista + activo"]
    D --> E["Salidas auxiliares<br/>estimación de acierto<br/>y retorno neto"]
    D --> F["Pesos de asignación<br/>incluida la opción efectivo"]
    E --> G["Controles de la cartera<br/>exposición y disponibilidad"]
    F --> G
    G --> H["Replay histórico<br/>operaciones, balance,<br/>costos y drawdown"]
```

### Separación imprescindible: política V3 y rama neuronal

Presentar dos tarjetas distintas:

1. **Integración V3:** los ensayos de orquestación no demostraron superioridad económica en CPCV; las políticas se abstuvieron en las oportunidades del ensayo. La decisión documentada conserva el nivel base y no aprueba los expertos para despliegue. El dictamen E10 descartó la edición evaluada para despliegue por criterios incumplidos y falta de evidencia de ventaja neta.
2. **Replay del orquestador temporal neuronal:** rama de investigación walk-forward separada. Su curva de billetera sirve para diagnóstico; no está conectada a órdenes reales, no sustituye el dictamen V3 y no demuestra que la red generalice.

### Resultados que pueden mostrarse, con advertencia

Si se necesita una cifra para explicar la billetera experimental, mostrarla como **resultado de una simulación diagnóstica, no como rentabilidad alcanzada**:

| Indicador del replay temporal | Valor reportado |
|---|---:|
| Ventana simulada | 2024-01-01 a 2026-11-20 |
| Capital inicial de simulación | 10.000 USDT |
| Patrimonio final simulado | 29.514,14 USDT |
| Operaciones | 5.888 |
| Acierto de operaciones | 42,9 % |
| Caída máxima reportada | −26,4 % |
| Peso medio de abstención en efectivo | 92,7 % |

Poner junto a la tabla, en el mismo recuadro y sin letra pequeña:

> **Simulación histórica experimental. No es dinero invertido ni una promesa de rendimiento. La estrategia no está aprobada para operar.**

El número de operaciones, el porcentaje de acierto o una curva ascendente, por sí solos, no establecen que exista una ventaja fiable. El drawdown y la proporción de efectivo son parte esencial de la lectura.

## Guía visual compartida

- Expositor 3 usa una matriz sencilla: filas = especialistas; columnas = estilos. Resaltar una celda como ejemplo, no declarar que sea la mejor.
- Expositor 4 muestra la red como un **selector de candidatas** y un flujo a efectivo/cartera; evitar el cerebro robótico genérico.
- Poner “entrenamiento”, “simulación” y “despliegue” en tres carriles distintos.
- Los resultados experimentales deben ir en ámbar con el aviso dentro de la misma tarjeta.
- No representar porcentajes de similitud como distribución de capital ni como probabilidad de ganar.

## Guion oral

**Expositor 3:**

> “El estilo establece el horizonte y el especialista, la perspectiva de mercado. Por ejemplo, 4h indica la escala de análisis, mientras que Breakout busca una posible salida de un rango. Varios pueden estudiar el mismo activo; el resultado es una candidata que todavía debe pasar evaluación y controles.”

**Expositor 4:**

> “La rama neuronal experimental compara varias candidatas y casos históricos cuyo resultado ya se conocía en el punto de la simulación. Aprende una distribución de asignación que también puede dejar efectivo. La curva mostrada corresponde a un replay histórico. El ensayo integrado V3, por separado, no aprobó el despliegue. Por eso no debemos confundir una red entrenada ni una simulación favorable con una estrategia validada para dinero real.”

**Transición al bloque 4:** “Con esa distinción entre investigación y despliegue, cerramos con los límites, las decisiones responsables y cómo recorrer la app.”

