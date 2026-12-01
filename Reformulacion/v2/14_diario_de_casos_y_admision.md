# Módulo 14 — Diario de casos y admisión de monedas (NUEVO en v2)

## A. Diario de casos (casos reales indexados)

**Idea:** los expertos aprenden "como personas" con **casos reales**: cada episodio resuelto (módulo 12) se archiva como un caso indexado, y de ahí se aprende y se consulta.

### A.1 Esquema de un caso

```yaml
caso_id: ep_000231
activo: SOL/USDT
fecha_decision: 2023-04-12
horizonte: 14
experto: breakout
tecnica: triangulo_simetrico
estructura: {...}              # líneas, pivotes, compresión
embedding_ventana: [...]       # z_t, para búsqueda por similitud
escenario_id: 00482
plan: {...}                    # plan condicional emitido
revisiones: [{fecha: ..., cambio: ..., motivo: ...}]
resultado: {R: +2.1, MAE_R: -0.4, MFE_R: +2.8, dias: 9, cierre: objetivo}
operado: true                  # false = contrafactual
motivo_fallo: null             # taxonomía en A.2
```

### A.2 Taxonomía de errores (para aprender de los fallos)

`falsa_ruptura` · `cambio_de_regimen` · `stop_demasiado_corto` · `entrada_tardia` · `tendencia_fuerte_vs_reversion` · `volumen_insuficiente` · `evento_extremo` · `sin_fallo`.

### A.3 Usos

1. **Currículo de entrenamiento:** empezar con casos claros (estructura nítida, resultado definido) y añadir los ambiguos progresivamente.
2. **Recuperación de casos al decidir (retrieval):** al formular un plan, el experto consulta los *k* casos más parecidos (por embedding y técnica) como contexto.
3. **Análisis de errores:** frecuencia de cada motivo de fallo por experto, escenario y horizonte.
4. **Material del orquestador:** el diario alimenta la matriz de competencia (módulo 06).

### A.4 Reglas anti-fuga

- Solo se recuperan casos **cuyo replay terminó antes de la fecha de decisión** actual.
- Solo casos de periodos permitidos del pliegue (entrenamiento); los de validación/test no se consultan.
- Los casos de **monedas reservadas** nunca entran al diario de entrenamiento.
- Se excluyen vecinos de la misma moneda y mismas fechas casi solapadas.

---

## B. Admisión de monedas (el usuario elige las suyas)

Como el usuario decide en qué criptomonedas trabajar, **la generalización a monedas nuevas es un requisito del producto**, no solo una prueba deseable. Antes de operar sobre una moneda nueva se realiza una **revisión de admisión**:

| Criterio | Pregunta | Ejemplo de umbral inicial (a calibrar) |
|---|---|---|
| Historial | ¿Hay datos suficientes para ventana y análisis? | ≥ 540 días tras la ventana más larga (120) |
| Calidad de datos | ¿Sin huecos ni anomalías? | Informe de calidad del módulo 01 limpio |
| Liquidez | ¿Volumen mínimo estable? | Volumen mediano en USDT por encima de un mínimo; sin días de volumen 0 recurrentes |
| Similitud con el universo | ¿Sus estructuras se parecen a las vistas en entrenamiento? | Distribución de embeddings y features dentro del soporte del entrenamiento (puntaje OOD) |
| Comportamiento atípico | ¿Manipulación o spikes extremos? | Frecuencia de saltos y mechas fuera de rango histórico |

**Resultado de la admisión:**

- `admitida` — el sistema funciona con normalidad.
- `admitida con advertencia` — se muestra la predicción con mayor incertidumbre y bandera visible.
- `no admitida` — el sistema se abstiene (datos insuficientes o moneda demasiado distinta).

El módulo 08 mide cómo cambia el rendimiento entre monedas vistas y reservadas; esa diferencia define qué tan estrictos deben ser los umbrales de admisión.

### Monitoreo continuo
Tras la admisión, se vigila la deriva (cambios en liquidez, volatilidad o en la similitud con el universo) y se reevalúa periódicamente.

## Estado de implementación

`src/case_journal/journal.py` persiste episodios en SQLite con plan, revisiones, resultado en R, estado operado/contrafactual y taxonomía de fallos. El retrieval requiere `fold_id`, vector de consulta, fecha de consulta y límite de entrenamiento; solo busca casos `train` cuyo replay terminó antes de la consulta, excluye monedas reservadas y vecinos cercanos del mismo activo. `scripts/index_v2_cases.py` indexa los casos junto con embeddings generados por el mismo pliegue y escala; no acepta como sustituto silencioso los embeddings históricos globales.

`src/validation/admission.py` combina el reporte de calidad/historial/liquidez del Data Engine con soporte OOD calibrado exclusivamente desde embeddings train, y emite `admitida`, `admitida_con_advertencia` o `no_admitida`. `scripts/review_asset_admission.py` requiere un umbral de liquidez explícito y evidencia de embeddings; sin ella no se concede admisión normal. El umbral OOD inicial usa el percentil 95 de distancias leave-one-out de train multiplicado por 1.3, con umbrales de advertencia/rechazo configurables.

El retrieval no modifica por sí mismo la probabilidad del experto y el monitoreo de deriva emite una alerta de reevaluación; la integración con la interfaz/flujo de producción sigue pendiente.
