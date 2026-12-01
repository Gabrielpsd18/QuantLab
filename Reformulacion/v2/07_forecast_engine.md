# Módulo 07 — Probabilistic Forecast Engine

**Función:** producir la salida del sistema: **distribuciones de resultados** por horizonte, no una etiqueta única.

## Horizontes (v2)

| Horizonte | Ventana de entrada | Qué estudia | Fiabilidad esperada |
|---|---|---|---|
| **7 días** | 30 velas | Impulsos, rebotes, rupturas rápidas | Mayor |
| **14 días** | 60 velas | Continuación de rupturas y consolidaciones | Media |
| **30 días** | 60 velas | Tendencia (encaja con Donchian 20 y medias 20/50) | Media-baja |
| **90 días** (exploratorio) | 120 velas | Régimen y tendencia estructural | **Baja** (≈ 24 episodios independientes por moneda) |

Los sistemas comparten representación pero generan **predicciones independientes**; pueden "discrepar" sin contradicción (rebote de corto plazo dentro de tendencia bajista larga).

**Por qué no 5/10/100 (v1):** 5 y 10 días están demasiado cerca (etiquetas casi redundantes) y no respetan la semana cripto de 7 días; 100 días da muy pocos episodios independientes.

**Confirmación con datos:** antes de congelar los horizontes se prueba una rejilla (3, 5, 7, 10, 14, 21, 30, 45, 60, 90 d) con un modelo simple y se conservan los que muestren ventaja fuera de muestra y no sean casi duplicados entre sí. Es probable que **magnitud/volatilidad** sea más predecible que la dirección, por lo que cada horizonte entrega también una estimación de magnitud.

**Resultado exploratorio actual:** la rejilla se ejecutó sobre el dataset consolidado con purga temporal y selección basada solo en validación. Se retuvieron 5/7/10/14d; de los horizontes configurados 7/14/30/90d, únicamente 7d y 14d pasaron el criterio direccional, con una ventaja pequeña. 30d y 90d no se confirmaron, y la predicción de magnitud no superó el baseline en ningún horizonte. Los targets configurados no se modifican automáticamente; 30d y 90d deben seguir tratándose como no confirmados hasta nueva evidencia. El detalle está en `reports/baseline/horizon_grid_3_90_report.md`. No es evidencia de rentabilidad ni incluye costos de ejecución.

**Escalado por volatilidad:** los umbrales de "lateral" y los rangos se expresan como múltiplos de $\sigma\sqrt{h}$ y no como porcentajes fijos, porque +5 % no significa lo mismo a 7 que a 30 días.

## Salidas por horizonte

1. P(retorno positivo)
2. P(retorno negativo)
3. P(movimiento lateral) — con umbral dependiente de volatilidad y costos
4. Distribución de retornos
5. Cuantiles (P10, P25, P50, P75, P90)
6. Incertidumbre de la estimación (distinguir *aleatoria* —ruido del mercado— de *epistémica* —falta de datos/escenario raro)
7. Rangos de precio = precio actual × (1 + cuantil)
8. Escenarios análogos históricos (casos del diario) y banderas OOD
9. **Magnitud esperada** (rango / volatilidad realizada) y plan condicional del experto dominante

## Entrada desde el orquestador

El Forecast Engine recibe del orquestador (módulo 06) la combinación ponderada de expertos, el estado de **concordancia o conflicto**, los **escenarios condicionales** y la bandera de **abstención**.

- Con conflicto entre expertos, la salida es una **mezcla de escenarios condicionales** (distribución más ancha o multimodal), no un promedio que oculte la discrepancia.
- Con abstención, se informa "sin ventaja identificable" junto con la distribución incondicional de referencia.

## Técnicas

- **Regresión cuantílica** (pérdida pinball) para P10–P90.
- Clasificación multiclase (+ / − / lateral) con *log loss*.
- Redes de densidad de mezcla (mixture density) o distribuciones paramétricas (p. ej. Student-t) como alternativa.
- Incertidumbre epistémica: ensambles, MC-dropout o conformal prediction (intervalos con cobertura garantizada).
- **Calibración posterior:** isotónica o Platt/temperature scaling, ajustada en validación.
- Garantizar cuantiles **no cruzados** (P10 ≤ P25 ≤ …).

## Ejemplo de formato (valores ficticios)

```
BTC/USDT · escenario: consolidación con volatilidad decreciente · OOD: no
Horizonte 7d:  P(+)=0.52 · P(−)=0.38 · P(lateral)=0.10
               P10=-6.0%  P25=-2.5%  P50=+0.8%  P75=+3.5%  P90=+7.0%
Expertos: Breakout 0.40 · Volatility 0.30 · Momentum 0.20 ...
Escenarios similares: 43 episodios en 11 activos
```

## Regla de oro

Los percentiles son **cuantiles de una distribución predictiva**, no objetivos garantizados. Si el sistema no está calibrado, las probabilidades no se muestran como válidas.

## Primer incremento ejecutable (investigación)

`src/forecasting/forecast_engine.py` implementa un gateway tipado para estimaciones ya producidas por un proveedor; **no entrena un modelo ni fabrica cuantiles**. Acepta los horizontes 7/14/30/90 días y las ventanas 30/60/60/120, valida cuantiles ordenados y probabilidades de clase que suman 1, y transforma cuantiles de retorno en rangos de precio.

Una salida solo se expone como calibrada con al menos 30 observaciones y 6 bloques temporales, con fechas de entrenamiento y calibración anteriores a la decisión. El motor se abstiene para escenarios OOD, conflicto o abstención del orquestador, y puede adjuntar una distribución incondicional de referencia si el proveedor la entrega calibrada. Los conflictos conservan sus distribuciones condicionales por separado; el gateway no promedia cuantiles ni oculta la discrepancia. Las solicitudes o estimaciones que usen 2025 se rechazan para preservar el test final.

En conflicto, el gateway presenta una mezcla solo si el proveedor ya la entrega como distribución `mixture` calibrada; conserva además cada salida condicional. Si no existe esa mezcla, se abstiene sin promediar cuantiles.

### Proveedor baseline y evaluación OOF

`src/forecasting/baseline_provider.py` añade un proveedor agrupado de regresión cuantílica HistGradientBoosting para P10–P90 y clasificación logística multiclase con temperature scaling. Los cuantiles se ajustan con residuos de un bloque cronológico de calibración de 365 días; el clasificador calibra con el mismo bloque sin entrenar allí. Se usan features causales existentes y targets de retorno logarítmico con fin de horizonte explícito. Se descartan filas con features no finitas y observaciones imputadas en el punto de decisión o en el cierre objetivo.

El evaluador `scripts/evaluate_v2_forecast_baseline.py` ejecuta 7/14d en F1–F4, separa calibración de train con purga de horizonte, excluye los cinco activos de `config/reserved_assets_v2.json` de train/calibración y reporta su validación por separado. Filtra fechas 2025 antes de construir targets y rechaza cualquier fila de ese año. Los resultados reproducibles están en `reports/evaluation/v2_forecast_baseline.md` y `.csv`.

**Resultado exploratorio:** el pinball P50 no mejora frente a la distribución incondicional en ninguno de los 16 cortes fold/horizonte/partición. Brier mejora en 9/16, log loss en 7/16, y el error de calibración multiclase mejora solo en 1/16. Por tanto, la señal no es consistente y la calibración por clase no es fiable fuera del bloque de ajuste. Los folds F1–F4 ya fueron consultados; no son confirmatorios y no deben usarse para afinar repetidamente. El test final 2025 sigue intacto.

El proveedor devuelve estimaciones de investigación para permitir el análisis, pero esto no constituye validación de rendimiento ni habilitación operativa. No proporciona todavía estimación de incertidumbre ni análogos históricos y no está conectado al orquestador. Las pruebas están en `tests/test_v2_forecast_engine.py` y `tests/test_v2_forecast_baseline.py`.
