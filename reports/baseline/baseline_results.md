# Resultados de los modelos de referencia — Fase 2

## División de datos (cronológica)

Las ventanas se purgan para que el objetivo a 7 días no atraviese los cortes entre train, validación y prueba.

| Conjunto | Filas | Rango de fechas |
|-------|------|------------|
| Entrenamiento | 33,170 | 2018-01-01 — 2022-10-12 |
| Validación    | 16,256 | 2022-10-20 — 2024-05-18 |
| Prueba        | 15,965 | 2024-05-26 — 2025-12-24 |

**Objetivo:** `fwd_class_7d` (3 clases: DOWN -1 / LATERAL 0 / UP +1)

**Distribución de clases del entrenamiento:**

- Clase -1: 16.9%
- Clase 0: 65.2%
- Clase 1: 17.9%

**Características utilizadas (10):** `log_return`, `rsi_14`, `macd_histogram`, `atr_relative`, `volume_relative_20`, `dist_to_sma_20`, `bollinger_pctb`, `roc_10`, `ctx_volatility_90d`, `ctx_corr_btc_60d`

## Resultados del conjunto de validación

| Modelo | Exactitud | Log Loss |
|-------|----------|----------|
| Unconditional | 0.6535 | 0.8846 |
| Logistic | 0.6536 | 0.8748 |
| Gbm | 0.6133 | 0.8917 |

### Unconditional — Informe de clasificación (validación)

```
                 precision     recall   f1-score    support
             -1     0.0000     0.0000     0.0000       2528
              0     0.6535     1.0000     0.7904      10623
              1     0.0000     0.0000     0.0000       3105
       accuracy     0.6535
      macro avg     0.2178     0.3333     0.2635      16256
   weighted avg     0.4270     0.6535     0.5165      16256
```

### Logistic — Informe de clasificación (validación)

```
                 precision     recall   f1-score    support
             -1     0.0000     0.0000     0.0000       2528
              0     0.6536     1.0000     0.7905      10623
              1     1.0000     0.0006     0.0013       3105
       accuracy     0.6536
      macro avg     0.5512     0.3335     0.2639      16256
   weighted avg     0.6181     0.6536     0.5168      16256
```

### Gbm — Informe de clasificación (validación)

```
                 precision     recall   f1-score    support
             -1     0.2128     0.0158     0.0295       2528
              0     0.6744     0.8761     0.7622      10623
              1     0.2743     0.2003     0.2315       3105
       accuracy     0.6133
      macro avg     0.3871     0.3641     0.3410      16256
   weighted avg     0.5262     0.6133     0.5469      16256
```

## Resultados del conjunto de prueba

| Modelo | Exactitud | Log Loss |
|-------|----------|----------|
| Unconditional | 0.6465 | 0.8958 |
| Logistic | 0.6452 | 0.8868 |
| Gbm | 0.6247 | 0.8988 |

### Unconditional — Informe de clasificación (prueba)

```
                 precision     recall   f1-score    support
             -1     0.0000     0.0000     0.0000       3109
              0     0.6465     1.0000     0.7853      10321
              1     0.0000     0.0000     0.0000       2535
       accuracy     0.6465
      macro avg     0.2155     0.3333     0.2618      15965
   weighted avg     0.4179     0.6465     0.5077      15965
```

### Logistic — Informe de clasificación (prueba)

```
                 precision     recall   f1-score    support
             -1     0.0000     0.0000     0.0000       3109
              0     0.6470     0.9970     0.7848      10321
              1     0.1774     0.0043     0.0085       2535
       accuracy     0.6452
      macro avg     0.2748     0.3338     0.2644      15965
   weighted avg     0.4465     0.6452     0.5087      15965
```

### Gbm — Informe de clasificación (prueba)

```
                 precision     recall   f1-score    support
             -1     0.3137     0.0103     0.0199       3109
              0     0.6534     0.9413     0.7713      10321
              1     0.2284     0.0895     0.1286       2535
       accuracy     0.6247
      macro avg     0.3985     0.3470     0.3066      15965
   weighted avg     0.5197     0.6247     0.5230      15965
```

## Resumen de confiabilidad / calibración

Para cada modelo y clase, se compara la probabilidad predicha con la frecuencia observada en distintos intervalos de probabilidad. Un modelo bien calibrado presenta valores predichos ≈ observados en cada intervalo.

*(Los datos detallados de confiabilidad se guardaron junto con los resultados.)*
