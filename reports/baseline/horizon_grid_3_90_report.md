# Evaluación de rejilla de horizontes (3–90 días)

Se evaluó la rejilla v2 con una regresión logística para dirección y Ridge para magnitud absoluta del retorno. El conjunto de prueba se reporta como comprobación final; la selección y eliminación de horizontes redundantes usan solo validación.

- Train termina: 2022-10-19 (ventanas que cruzan el corte se purgan).
- Validación termina: 2024-05-25 (ventanas que cruzan el corte se purgan).
- Test termina: 2025-12-31; sin ajuste ni selección con sus resultados.
- Features (escalador ajustado solo en train): log_return, rsi_14, macd_histogram, atr_relative, volume_relative_20, dist_to_sma_20, bollinger_pctb, roc_10, ctx_volatility_90d, ctx_corr_btc_60d.
- Dirección: balanced accuracy y log loss comparados con baseline incondicional de frecuencia de clases de train.
- Magnitud: MAE del valor absoluto del retorno logarítmico comparado con la mediana de magnitud de train.
- Umbral operativo de redundancia: |correlación de retornos en validación| ≥ 0.95. Es una regla de trabajo, no un umbral calibrado.

## Resultado de la rejilla

| Horizonte | N train/val/test | BA val (base) | LogLoss val (base) | Skill magnitud val | BA test (base) | LogLoss test (base) | Skill magnitud test | Ventaja val | Conservado | Redundante con |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|
| 3d | 33,286/16,376/16,077 | 0.333 (0.333) | 0.938 (0.946) | -0.077 | 0.333 (0.333) | 0.971 (0.980) | -0.040 | no | no | — |
| 5d | 33,228/16,316/16,021 | 0.333 (0.333) | 0.897 (0.908) | -0.114 | 0.333 (0.333) | 0.907 (0.917) | -0.057 | sí | sí | — |
| 7d | 33,170/16,256/15,965 | 0.334 (0.333) | 0.875 (0.885) | -0.129 | 0.334 (0.333) | 0.887 (0.896) | -0.067 | sí | sí | — |
| 10d | 33,083/16,166/15,881 | 0.334 (0.333) | 0.870 (0.878) | -0.130 | 0.335 (0.333) | 0.865 (0.879) | -0.077 | sí | sí | — |
| 14d | 32,967/16,046/15,769 | 0.335 (0.333) | 0.865 (0.871) | -0.156 | 0.336 (0.333) | 0.865 (0.864) | -0.094 | sí | sí | — |
| 21d | 32,764/15,836/15,573 | 0.348 (0.333) | 0.898 (0.883) | -0.166 | 0.332 (0.333) | 0.866 (0.836) | -0.116 | no | no | — |
| 30d | 32,503/15,566/15,321 | 0.350 (0.333) | 0.916 (0.885) | -0.158 | 0.344 (0.333) | 0.862 (0.822) | -0.118 | no | no | — |
| 45d | 32,068/15,121/14,901 | 0.352 (0.333) | 0.933 (0.875) | -0.169 | 0.342 (0.333) | 0.873 (0.827) | -0.122 | no | no | — |
| 60d | 31,633/14,686/14,481 | 0.345 (0.333) | 0.921 (0.852) | -0.245 | 0.354 (0.333) | 0.891 (0.868) | -0.126 | no | no | — |
| 90d | 30,763/13,816/13,641 | 0.341 (0.333) | 0.885 (0.829) | -0.268 | 0.350 (0.333) | 0.906 (0.901) | -0.127 | no | no | — |

## Correlación entre retornos de validación

| Horizonte | 3d | 5d | 7d | 10d | 14d | 21d | 30d | 45d | 60d | 90d |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 3d | 1.000 | 0.778 | 0.676 | 0.569 | 0.465 | 0.386 | 0.336 | 0.259 | 0.212 | 0.184 |
| 5d | 0.778 | 1.000 | 0.851 | 0.727 | 0.606 | 0.497 | 0.430 | 0.341 | 0.278 | 0.238 |
| 7d | 0.676 | 0.851 | 1.000 | 0.851 | 0.721 | 0.588 | 0.501 | 0.406 | 0.337 | 0.282 |
| 10d | 0.569 | 0.727 | 0.851 | 1.000 | 0.859 | 0.700 | 0.599 | 0.488 | 0.412 | 0.338 |
| 14d | 0.465 | 0.606 | 0.721 | 0.859 | 1.000 | 0.832 | 0.718 | 0.590 | 0.494 | 0.399 |
| 21d | 0.386 | 0.497 | 0.588 | 0.700 | 0.832 | 1.000 | 0.872 | 0.730 | 0.611 | 0.480 |
| 30d | 0.336 | 0.430 | 0.501 | 0.599 | 0.718 | 0.872 | 1.000 | 0.844 | 0.716 | 0.538 |
| 45d | 0.259 | 0.341 | 0.406 | 0.488 | 0.590 | 0.730 | 0.844 | 1.000 | 0.873 | 0.650 |
| 60d | 0.212 | 0.278 | 0.337 | 0.412 | 0.494 | 0.611 | 0.716 | 0.873 | 1.000 | 0.774 |
| 90d | 0.184 | 0.238 | 0.282 | 0.338 | 0.399 | 0.480 | 0.538 | 0.650 | 0.774 | 1.000 |

- Horizontes conservados según validación: **5d, 7d, 10d, 14d**.
- De los horizontes actuales 7/14/30/90, conservados: **7d, 14d**.

La rejilla no cambia automáticamente la configuración de targets del proyecto. Si no conserva un horizonte actual, debe tratarse como no confirmado y revisarse antes de congelar el diseño. Las métricas son exploratorias, no evidencia de rentabilidad ni un backtest con costos.

Métricas guardadas en `horizon_grid_3_90.csv`; correlaciones en `horizon_grid_3_90_validation_return_correlations.csv`.