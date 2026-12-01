# Módulo 10 — Hoja de ruta y estructura del repositorio

## Hoja de ruta

| Etapa | Entregable | Criterio para avanzar |
|---|---|---|
| 1 | Crypto Dataset v1.0 | Datos limpios, validados y versionados |
| 2 | Feature Engine + **línea base simple** | Features sin look-ahead; baseline medido |
| 3 | CNN / Autoencoder | Embeddings estables; vecinos coherentes; sin fuga de identidad de activo |
| 4 | Scenario Discovery Engine | Clusters estables entre semillas y activos |
| 5 | Biblioteca de escenarios | Escenarios con diferencia estadística fuera de muestra |
| 6 | Modelos especialistas: primero **módulos de técnica** (cada uno vs su regla fija), luego integrador del experto y playbooks V1 → V2 → V3, independientes de escenarios | Cada experto supera su línea base, está calibrado y generaliza a activos no vistos |
| 7 | Orquestador (matriz de competencia + gating + arbitraje) | Supera al promedio simple, al mejor experto y a la matriz sola; celdas `factible` estables fuera de muestra |
| 8 | Forecast Engine probabilístico | Calibración aceptable (ECE) por horizonte |
| 9 | Backtesting y calibración | Resultado positivo tras costos, por régimen |
| 10 | Dashboard de investigación | Visualización completa |

**Realismo de plazos:** en ~3 semanas se puede lograr un **prototipo funcional** (etapas 1–4 y parte de la 5). La validación seria de la arquitectura completa requiere experimentación adicional. El horizonte de 90 días conviene tratarlo como exploratorio por su menor cantidad de episodios independientes.

**Principio:** no entrenar todo junto. Encoder → escenarios y, **en paralelo e independientes de ellos**, los expertos → orquestador (que conecta ambos mundos). Las etapas 6 pueden avanzar a la vez que las 3–5. Cada incorporación debe demostrar que mejora algo.

## Estructura del repositorio

```
QuantLab-ML/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── scenarios/
├── src/
│   ├── data_engine/        (collectors/, validators/, processors/)
│   ├── feature_engine/     (price_, trend_, volatility_, volume_features.py, levels.py)
│   ├── representation_engine/  (cnn_encoder.py, temporal_autoencoder.py, embeddings.py)
│   ├── scenario_engine/    (clustering.py, scenario_registry.py, scenario_analysis.py, ood.py)
│   ├── experts/            (trend_, reversal_, breakout_, volatility_, momentum_expert.py)
│   │   ├── techniques/     (un módulo por técnica: sma_ema.py, macd.py, adx.py, donchian.py, rsi.py, bollinger.py, divergence.py, atr.py, squeeze.py, roc.py, relative_strength.py, obv.py)
│   │   └── technique_registry/  (*.yaml: fórmula, parámetros por defecto, rangos, rol, invalidación)
│   ├── meta_model/         (gating_network.py)
│   ├── forecasting/        (probabilistic_model.py, calibration.py, forecast_engine.py)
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
