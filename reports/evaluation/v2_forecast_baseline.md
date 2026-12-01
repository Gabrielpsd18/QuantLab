# Evaluación exploratoria del proveedor probabilístico V2

Se evaluó un proveedor pooled de regresión cuantílica (P10–P90) y clasificación logística multiclase. Los cuantiles se ajustan mediante residuos de un bloque cronológico de calibración; las probabilidades se calibran con temperature scaling. El baseline es la distribución incondicional del bloque de entrenamiento. Los activos reservados se excluyen de train/calibración y se reportan aparte.

**No es una evaluación confirmatoria ni evidencia de rentabilidad.** Los folds F1–F4 ya fueron consultados anteriormente. El test final 2025 no se incluyó: los datos se filtran antes de construir targets y la evaluación rechaza filas de 2025 o posteriores.

- Horizontes: 7d, 14d.
- Folds: F1, F2, F3, F4.
- Calibración: últimos 365 días de train, con purga por fin del target.
- Activos reservados para evaluación: AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT.
- Features: log_return, rsi_14, macd_histogram, atr_relative, volume_relative_20, dist_to_sma_20, bollinger_pctb, roc_10, ctx_volatility_90d, ctx_corr_btc_60d.
- Métricas: cobertura y pinball por cuantil; error medio de cobertura; Brier, log loss y error de calibración multiclase.

## Resumen comparativo

- **reserved_validation:** pinball P50 mejor en 0/8; Brier en 4/8; log loss en 3/8; error de calibración de clases en 1/8.
- **validation:** pinball P50 mejor en 0/8; Brier en 5/8; log loss en 4/8; error de calibración de clases en 0/8.

No se observa una mejora consistente frente al baseline incondicional. No se deben ajustar hiperparámetros contra estos folds ya consultados ni conectar este proveedor al flujo operativo.

## Resultados por fold y horizonte

| Fold | Partición | H | N train/cal/val | Bloques cal. | Cobertura P10/P50/P90 | Pinball P50 (base) | Brier (base) | Log loss (base) | Error cal. clases (base) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | validation | 7d | 5,554/5,908/8,349 | 13 | 0.141/0.507/0.846 | 0.0737 (0.0727) | 0.5043 (0.5170) | 0.8761 (0.8988) | 0.0451 (0.0422) |
| F1 | reserved_validation | 7d | 5,554/5,908/1,779 | 13 | 0.154/0.516/0.838 | 0.0762 (0.0754) | 0.5150 (0.5310) | 0.8945 (0.9204) | 0.0601 (0.0493) |
| F2 | validation | 7d | 11,560/8,349/8,530 | 13 | 0.101/0.658/0.974 | 0.0531 (0.0499) | 0.5141 (0.5025) | 0.8884 (0.8742) | 0.0789 (0.0422) |
| F2 | reserved_validation | 7d | 11,560/8,349/1,790 | 13 | 0.139/0.708/0.970 | 0.0610 (0.0536) | 0.5254 (0.5148) | 0.9040 (0.8916) | 0.0660 (0.0420) |
| F3 | validation | 7d | 20,056/8,530/8,304 | 13 | 0.044/0.448/0.908 | 0.0367 (0.0349) | 0.5065 (0.5071) | 0.8747 (0.8753) | 0.0537 (0.0073) |
| F3 | reserved_validation | 7d | 20,056/8,530/1,790 | 13 | 0.042/0.453/0.898 | 0.0388 (0.0363) | 0.5065 (0.5132) | 0.8712 (0.8834) | 0.0380 (0.0076) |
| F4 | validation | 7d | 28,754/8,304/8,253 | 13 | 0.109/0.480/0.865 | 0.0468 (0.0464) | 0.5291 (0.5343) | 0.9140 (0.9150) | 0.0431 (0.0152) |
| F4 | reserved_validation | 7d | 28,754/8,304/1,795 | 13 | 0.150/0.493/0.843 | 0.0469 (0.0465) | 0.5522 (0.5504) | 0.9498 (0.9372) | 0.0700 (0.0263) |
| F1 | validation | 14d | 5,456/5,761/8,181 | 13 | 0.136/0.536/0.821 | 0.1119 (0.1096) | 0.4981 (0.5127) | 0.8802 (0.8931) | 0.0593 (0.0504) |
| F1 | reserved_validation | 14d | 5,456/5,761/1,744 | 13 | 0.163/0.552/0.808 | 0.1184 (0.1141) | 0.5294 (0.5417) | 0.9370 (0.9335) | 0.0798 (0.0570) |
| F2 | validation | 14d | 11,413/8,181/8,355 | 13 | 0.101/0.687/0.989 | 0.0812 (0.0740) | 0.5302 (0.5190) | 0.9134 (0.9049) | 0.1001 (0.0712) |
| F2 | reserved_validation | 14d | 11,413/8,181/1,755 | 13 | 0.138/0.732/0.978 | 0.0970 (0.0823) | 0.5580 (0.5654) | 0.9540 (0.9717) | 0.0907 (0.0973) |
| F3 | validation | 14d | 19,888/8,355/8,136 | 12 | 0.034/0.460/0.913 | 0.0564 (0.0508) | 0.5097 (0.4963) | 0.8779 (0.8596) | 0.0825 (0.0062) |
| F3 | reserved_validation | 14d | 19,888/8,355/1,755 | 12 | 0.031/0.425/0.888 | 0.0596 (0.0546) | 0.5002 (0.4983) | 0.8631 (0.8613) | 0.0707 (0.0022) |
| F4 | validation | 14d | 28,579/8,136/8,092 | 12 | 0.101/0.456/0.858 | 0.0699 (0.0677) | 0.5170 (0.5224) | 0.9021 (0.8985) | 0.0542 (0.0198) |
| F4 | reserved_validation | 14d | 28,579/8,136/1,760 | 12 | 0.116/0.448/0.822 | 0.0690 (0.0669) | 0.5514 (0.5442) | 0.9605 (0.9286) | 0.0865 (0.0306) |

Las métricas de calibración se calculan en los bloques de validación posteriores a la calibración; no son las métricas de ajuste del bloque usado para calibrar. Las observaciones de distintos activos comparten fechas y no son independientes; los resultados se interpretan como exploratorios.

Las métricas completas por cuantil están en `v2_forecast_baseline.csv`.