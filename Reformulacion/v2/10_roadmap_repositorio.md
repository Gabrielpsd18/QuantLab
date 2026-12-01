# Módulo 10 — Hoja de ruta y estructura del repositorio

## Hoja de ruta

Las **etapas** son hitos de implementación; no son los números de módulo. En particular, el módulo 05 contiene los especialistas, el 06 es el orquestador y los módulos 12–14 aportan infraestructura transversal.

| Etapa | Entregable | Estado actual | Criterio para avanzar |
|---|---|---|---|
| 1 | Crypto Dataset v1.0 (módulo 01) | **Implementada y ejecutada en V1.** | Datos limpios, validados y versionados |
| 2 | Feature Engine, línea base y rejilla de horizontes (módulo 02) | **Implementada y ejecutada en V1;** confirmación de horizontes parcial. | Features sin look-ahead; baseline medido; horizontes confirmados con nueva evidencia |
| 2b | Episodios, división y diario/admisión (módulos 12–14) | **Replay real y diarios F1–F4 generados:** 788.736 filas; 1.571.392 registros de casos entre los cuatro diarios. | Revisar cobertura (5,0 % sin vector) y validar antes de activar el candidato de 5,46 M USDT del [análisis de liquidez](../../reports/data_quality/coin_admission/liquidity_threshold_analysis.md) |
| 3 | Representación CNN/TCN y autoencoder (módulo 03) | **Reentrenada en F1–F4 y W=30/60/120; embeddings/checkpoints generados.** Una de 12 pruebas de fuga quedó en advertencia moderada. | Revisar advertencias y validar estabilidad de representación sin consultar el test final |
| 4 | Scenario Discovery Engine y biblioteca (módulo 04) | **Generados los 12 catálogos y reportes por fold/escala:** 5 con estabilidad alta, 4 moderada y 3 baja. | Revisar estabilidad y evidencia OOS; no todos los catálogos son evidencia suficiente |
| 5 | Especialistas V2 (módulo 05) | **OOF ejecutado y documentado** ([revisión de resultados](../../reports/experts/specialist_walk_forward_v2_review.md)): 80 modelos y 507.590 predicciones; 8 combinaciones no produjeron operaciones evaluables y 4 modelos no obtuvieron calibrador. Los playbooks aún usan planes fijos. | Validar la interpretación por fold y definir el tratamiento de modelos sin calibrador; no interpretar los resultados como aprobación de rendimiento |
| 6 | Orquestador (módulo 06) | **Primer incremento A/C implementado y evaluado en F3/F4; ninguna celda factible, por lo que la regla se abstiene.** | Revisar evidencia sin relajar criterios; decidir si continuar con gating B e integración; superar baselines simples y demostrar estabilidad fuera de muestra |
| 7 | Forecast Engine probabilístico (módulo 07) | **Contrato y baseline probabilístico implementados;** evaluación exploratoria F1–F4 para 7/14d, excluyendo activos reservados de train/calibración y dejando 2025 intacto. Los resultados no muestran mejora consistente frente a baselines incondicionales. | No integrar ni ajustar en los mismos folds consultados. Formular una hipótesis nueva y definir validación temporal independiente; después volver a medir cobertura/calibración e incertidumbre |
| 8 | Evaluación integral (módulo 08) | **Comparador, atribución y ablaciones de salidas por operación y cartera implementados:** OOF F3/F4, horizontes 7/14, bootstrap por bloques y desgloses. | Revisar los informes exploratorios sin seleccionar subgrupos post hoc; formular y validar cualquier hipótesis en datos no consultados |
| 9 | Riesgo y backtesting (módulo 09) | **Backtest de cartera mínimo y comparación pareada de salidas a nivel de cartera implementados.** | Añadir mark-to-market intratrade, riesgo por correlación y sensibilidad a costos (el experimento actual solo observa 14 bps) |
| 10 | Dashboard de investigación (módulo 10) | **Interfaz Streamlit mínima** para comparar políticas, atribución y ambas ablaciones de salida; resultados `not_confirmed`. | Integrar distribuciones probabilísticas, planes, trazas de expertos y monitoreo solo tras validar evidencia |

El módulo 11 es transversal: el encoder CNN/TCN y autoencoder del módulo 03 existen; aprendizaje contrastivo, especialistas neuronales V3, gating neuronal y modelos recurrentes/Transformer siguen siendo trabajo posterior y experimental.

### Estado de la etapa 2

El pipeline de features, la línea base purgada y la rejilla OOS están implementados y ejecutados. La validación retuvo 5/7/10/14 días; dentro de los horizontes configurados 7/14/30/90, la ventaja de 7/14 fue pequeña y 30/90 no se confirmaron. La predicción de magnitud no superó su baseline. La etapa está implementada, pero la confirmación de los cuatro horizontes sigue parcial; consultar `reports/baseline/horizon_grid_3_90_report.md` antes de congelarlos.

Esto describe resultados del flujo V1. El replay, los artefactos de representación/escenarios, los modelos OOF y los diarios por fold V2 ya se generaron. Aún falta revisar la evidencia y resolver los criterios de admisión; los artefactos históricos no son evidencia de validación V2.

**Realismo de plazos:** en ~3 semanas se puede lograr un **prototipo funcional** (etapas 1–4 y parte de la 5 en 7/14 días). La validación seria de la arquitectura completa requiere experimentación adicional. El horizonte de 90 días conviene tratarlo como línea de investigación aparte.

**Principio:** no entrenar todo junto. Encoder → escenarios y, **en paralelo e independientes de ellos**, los expertos → orquestador (que conecta ambos mundos). Las etapas 6 pueden avanzar a la vez que las 3–5. Cada incorporación debe demostrar que mejora algo.

## Estructura del repositorio

```
QuantLab-ML/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   ├── scenarios/
│   └── episodes/
├── src/
│   ├── data_engine/        (collectors/, validators/, processors/)
│   ├── feature_engine/     (price_, trend_, volatility_, volume_features.py, levels.py)
│   ├── representation_engine/  (cnn_encoder.py, temporal_autoencoder.py, embeddings.py)
│   ├── scenario_engine/    (clustering.py, scenario_registry.py, scenario_analysis.py, ood.py)
│   ├── experts/            (trend_, reversal_, breakout_, volatility_, momentum_expert.py)
│   │   ├── techniques/     (un módulo por técnica: sma_ema.py, macd.py, adx.py, donchian.py, rsi.py, bollinger.py, divergence.py, atr.py, squeeze.py, roc.py, relative_strength.py, obv.py)
│   │   └── technique_registry/  (*.yaml: fórmula, parámetros por defecto, rangos, rol, invalidación)
│   ├── meta_model/         (competence.py, arbitration.py; gating neuronal pendiente)
│   ├── forecasting/        (probabilistic_model.py, calibration.py, forecast_engine.py)
│   ├── simulator/          (episode_engine.py, replay.py, execution.py, journal.py)
│   ├── validation/         (splits.py, walk_forward.py, reserved_assets.py, admission.py)
│   ├── backtesting/
│   ├── evaluation/
│   └── visualization/
├── notebooks/
├── experiments/            (config + resultados de cada experimento, con semilla)
├── reports/
├── tests/
├── requirements.txt
└── README.md
```

## Buenas prácticas

- Configuración por archivos YAML; semillas fijas y registradas.
- Registro de experimentos (MLflow o carpeta `experiments/`).
- Tests para: ausencia de look-ahead, alineación temporal, reproducibilidad.
- Cada módulo con su informe de validación antes de integrarse.

## Stack sugerido

Python · pandas/numpy · PyTorch · scikit-learn · hdbscan · umap-learn · hmmlearn · LightGBM · Plotly · Streamlit · ccxt (descarga de datos).
