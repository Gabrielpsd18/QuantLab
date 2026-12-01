# Módulo 04 — Scenario Discovery Engine

**Función:** descubrir grupos recurrentes de estructuras en el espacio latente y construir una **biblioteca de escenarios**. Es el **núcleo conceptual** del proyecto.

## Qué es un escenario (formal)

Un escenario $S_k$ es un conjunto de ventanas con embeddings cercanos, caracterizado por:
- su **representación** (centroide/distribución en el espacio latente),
- sus **estadísticas estructurales** (tendencia, volatilidad, compresión…),
- su **distribución empírica de resultados posteriores** por horizonte.

Se guardan **por separado** la estructura (qué es) y la evolución (qué suele pasar después). Así se pueden descubrir escenarios nuevos sin rediseñar el sistema predictivo.

## Algoritmos

| Técnica | Rol |
|---|---|
| **HDBSCAN** | Descubre grupos sin fijar el número; marca atípicos como ruido |
| **Gaussian Mixture Models** | Probabilidad de pertenencia a cada escenario (asignación blanda) |
| **HMM** (opcional) | Transiciones entre estados de mercado en el tiempo |

Reducir dimensionalidad (UMAP/PCA) antes de clusterizar, probando con y sin reducción.

## Nombres de escenarios

No se asignan de antemano. Se **interpretan después** inspeccionando estadísticas medias, ejemplos y resultados (p. ej. "consolidación de baja volatilidad", "caída acelerada"). Los patrones técnicos clásicos (triángulos, doble techo) solo se usan para **contrastar** si el clustering los recupera.

## Registro de escenario

```yaml
scenario_id: 00482
nombre_interpretado: compresión de volatilidad
embedding_centroide: [...]
duracion_media: 22 velas
activos_donde_aparece: {SOL: 31, ADA: 18, BTC: 12, ...}
frecuencia_historica: 0.8%
resultados_posteriores:
  7d:   {n: .., media: .., mediana: .., p10: .., p90: .., prob_pos: ..}
  14d:  {...}
  30d:  {...}
  90d:  {...}   # exploratorio
estabilidad_entre_versiones: 0.87
compatibilidad_expertos:   # ver matriz de competencia (módulo 06)
  7d:  {trend: desconocido, reversal: factible, breakout: factible, volatility: factible, momentum: desconocido}
```

## Recuperación de casos (retrieval)

Para una ventana nueva:
1. Calcular $z_t$.
2. Buscar los *k* vecinos más cercanos en la biblioteca.
3. Ver activos, fechas y resultados posteriores.
4. Combinar esa evidencia con las predicciones de los modelos.

Los vecinos futuros, de particiones no entrenables, del mismo periodo temporal o muy solapados deben excluirse para no contar el mismo evento varias veces.

La implementación de retrieval solo permite consultar casos de `train` anteriores a la fecha de consulta y aplica embargo por activo. No sustituye el diario de episodios del módulo 14.

## Bibliotecas por escala y por pliegue (v2)

- Una **biblioteca de escenarios por escala** de ventana (30, 60 y 120 velas).
- La biblioteca (encoder, clustering, estadísticas de resultados) se ajusta **solo con datos de entrenamiento del pliegue** (módulo 13) y se guarda versionada con él; no se reutiliza en otro pliegue.
- Las estadísticas de resultados posteriores solo incluyen episodios **cuyo horizonte terminó antes del corte** (purga).
- Las monedas reservadas no contribuyen a la biblioteca.

## Matriz de compatibilidad escenario–experto

Los expertos (módulo 05) **no usan los escenarios como entrada**. El Scenario Engine aporta lo que permite medir **dónde funciona cada experto**:

1. Para cada escenario, se toman los eventos que disparó cada experto dentro de él.
2. Se compara su desempeño con el mismo experto fuera del escenario y con la línea base incondicional.
3. El resultado alimenta la **matriz de competencia** del orquestador (módulo 06), con número de episodios independientes, intervalos de confianza, contracción jerárquica y corrección por comparaciones múltiples.

Así el sistema descubre qué técnicas son **factibles** en cada escenario, cuáles no y para cuáles aún **no hay datos suficientes**.

## Detección fuera de distribución (OOD)

Si la ventana no encaja en ningún escenario (ruido HDBSCAN, baja densidad, alto error de reconstrucción), el sistema responde **"estructura desconocida"** en lugar de forzar una predicción.

## Estabilidad y versiones

- Al reentrenar, comparar agrupaciones entre versiones (Adjusted Rand Index, solapamiento de centroides) y mantener *mapeo* de IDs.
- Evaluar con bootstrap y distintas semillas.

## Criterio de validez de un escenario (obligatorio)

Un escenario solo es "útil" si, **en datos fuera de muestra**:
- tiene suficientes observaciones independientes (umbral mínimo, p. ej. ≥ 30 episodios no solapados),
- su distribución de resultados difiere de la incondicional (test estadístico, corrigiendo por comparaciones múltiples),
- persiste en varios activos y periodos.

> Descubrir un cluster no es descubrir una oportunidad de trading.

## Estado de implementación

El script acepta escala, pliegue y fechas globales; ajusta PCA/clustering/OOD con train y guarda los artefactos en una ruta por pliegue/escala. Los perfiles estructurales y resultados de train excluyen outcomes cuyo horizonte cruza el corte; la referencia OOS de 14 d se limita a validation/activos reservados dentro de su periodo y corrige p-valores por FDR entre escenarios. Las estadísticas siguen usando forward-return a cierre y son descriptivas; no reemplazan los resultados en R del replay de expertos. Ejecutar cada pliegue genera una biblioteca independiente; los catálogos existentes son históricos.
