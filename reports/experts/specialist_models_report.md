# QuantLab ML — Informe de Modelos Especialistas (Fase 5: Mixture of Experts)

> **Informe histórico:** fue generado antes de la migración V2 y no debe tomarse como resultado de la ejecución actual. La columna V3 corresponde a Gradient Boosting, no a una red neuronal temporal; el holdout de este informe también difiere del manifiesto aprobado para la siguiente ejecución. El código actual calibra V2 en validación, pero este informe todavía no se ha regenerado.

> Evaluación empírica de 5 escuelas especializadas de trading, comparación tripartita (V1 Reglas Fijas vs V2 Meta-labeling ML vs V3 Red No Lineal) y verificación de generalización a activos no vistos.

## 1. Metodología y separación de responsabilidades

- **Principio rector:** Los expertos se entrenan **sin conocimiento de los clusters o escenarios**. Dominan estrictamente su técnica (playbook) y variables de confirmación.
- **Contrato de salida unificado:** Cada experto genera `estado`, `aplicabilidad`, `direccion`, `p_exito` (calibrado), `cuantiles_retorno` ($P_{10}, P_{50}, P_{90}$), `invalidacion` y `traza_reglas`.
- **Evaluación fuera de muestra:** Partición temporal OOS (2024-05 a 2025-12) y Reserva multiactivo (*Holdout*: SOL, AVAX, NEAR, SHIB nunca vistos en entrenamiento).

---

## 2. Comparación de versiones por experto (OOS y Activos no vistos)

| Horizonte | Experto | Versión | Eventos Test | Hit Rate Test | Ret. Medio Test | PF Test | Hit Rate Holdout | Ret. Medio Holdout | PF Holdout | Comparación descriptiva |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 7d (1 semana) | **Trend** | V1 | 7374 | 18.2% | +0.69% | 1.17 | 18.5% | +2.05% | 1.41 | Referencia V1 |
| 7d (1 semana) | **Trend** | V2 | 7374 | 46.4% | -0.11% | 0.98 | 48.2% | +0.98% | 1.18 | Mixto o sin mejora en ambas |
| 7d (1 semana) | **Trend** | V3 | 7374 | 46.4% | -0.11% | 0.98 | 48.2% | +0.98% | 1.18 | Mixto o sin mejora en ambas |
| 7d (1 semana) | **Reversal** | V1 | 6132 | 17.2% | +0.10% | 1.02 | 14.6% | -1.70% | 0.76 | Referencia V1 |
| 7d (1 semana) | **Reversal** | V2 | 6132 | 48.9% | +0.85% | 1.20 | 49.8% | +1.50% | 1.28 | Mejora en hit rate y PF |
| 7d (1 semana) | **Reversal** | V3 | 1 | 0.0% | +0.73% | 2.50 | 23.5% | -7.40% | 0.33 | Mixto o sin mejora en ambas |
| 7d (1 semana) | **Breakout** | V1 | 9176 | 35.6% | +7.91% | 36.16 | 37.6% | +11.17% | 45.38 | Referencia V1 |
| 7d (1 semana) | **Breakout** | V2 | 1194 | 52.8% | +6.72% | 249.49 | 53.3% | +7.77% | 5506.25 | Mejora en hit rate y PF |
| 7d (1 semana) | **Breakout** | V3 | 1264 | 52.9% | +6.71% | 258.41 | 54.0% | +8.16% | 521.07 | Mejora en hit rate y PF |
| 7d (1 semana) | **Volatility** | V1 | 11477 | 21.8% | +1.67% | 1.49 | 23.2% | +3.03% | 1.74 | Referencia V1 |
| 7d (1 semana) | **Volatility** | V2 | 399 | 44.6% | +2.70% | 2.80 | 56.1% | +11.70% | 9.32 | Mejora en hit rate y PF |
| 7d (1 semana) | **Volatility** | V3 | 476 | 39.9% | +2.10% | 2.30 | 54.4% | +11.19% | 7.51 | Mejora en hit rate y PF |
| 7d (1 semana) | **Momentum** | V1 | 9989 | 17.6% | +0.11% | 1.03 | 20.3% | +1.26% | 1.24 | Referencia V1 |
| 7d (1 semana) | **Momentum** | V2 | 9989 | 45.0% | -0.31% | 0.93 | 47.9% | +0.85% | 1.16 | Mixto o sin mejora en ambas |
| 7d (1 semana) | **Momentum** | V3 | 27 | 51.8% | +1.32% | 1.47 | 0.0% | +5.59% | 2.50 | Mejora en hit rate y PF |
| 14d (2 semanas) | **Trend** | V1 | 7249 | 18.2% | +1.74% | 1.31 | 19.3% | +3.96% | 1.58 | Referencia V1 |
| 14d (2 semanas) | **Trend** | V2 | 7249 | 43.9% | -0.87% | 0.87 | 46.2% | +1.45% | 1.18 | Mixto o sin mejora en ambas |
| 14d (2 semanas) | **Trend** | V3 | 7249 | 43.9% | -0.87% | 0.87 | 46.2% | +1.45% | 1.18 | Mixto o sin mejora en ambas |
| 14d (2 semanas) | **Reversal** | V1 | 6045 | 14.6% | -0.73% | 0.90 | 13.6% | -3.50% | 0.68 | Referencia V1 |
| 14d (2 semanas) | **Reversal** | V2 | 6045 | 46.7% | +0.43% | 1.07 | 49.1% | +2.37% | 1.30 | Mejora en hit rate y PF |
| 14d (2 semanas) | **Reversal** | V3 | 2 | 0.0% | -1.31% | 0.56 | 0.0% | +0.93% | 2.50 | Mixto o sin mejora en ambas |
| 14d (2 semanas) | **Breakout** | V1 | 9060 | 35.5% | +11.55% | 37.79 | 39.3% | +16.57% | 45.45 | Referencia V1 |
| 14d (2 semanas) | **Breakout** | V2 | 562 | 56.4% | +8.97% | 44.02 | 52.3% | +9.83% | 2.50 | Mejora en hit rate y PF |
| 14d (2 semanas) | **Breakout** | V3 | 1011 | 49.5% | +9.53% | 89.56 | 58.2% | +12.25% | 2.50 | Mejora en hit rate y PF |
| 14d (2 semanas) | **Volatility** | V1 | 11330 | 20.8% | +2.49% | 1.51 | 23.1% | +5.12% | 1.89 | Referencia V1 |
| 14d (2 semanas) | **Volatility** | V2 | 447 | 39.6% | +3.21% | 3.11 | 87.1% | +22.65% | 2.50 | Mejora en hit rate y PF |
| 14d (2 semanas) | **Volatility** | V3 | 490 | 39.2% | +3.56% | 3.39 | 80.7% | +18.95% | 16.75 | Mejora en hit rate y PF |
| 14d (2 semanas) | **Momentum** | V1 | 9875 | 17.5% | +0.47% | 1.08 | 20.1% | +2.01% | 1.26 | Referencia V1 |
| 14d (2 semanas) | **Momentum** | V2 | 53 | 30.2% | +2.49% | 2.50 | 0.0% | -4.35% | 0.00 | Mejora en hit rate y PF |
| 14d (2 semanas) | **Momentum** | V3 | 137 | 38.7% | +3.01% | 2.83 | 0.0% | -3.48% | 0.00 | Mejora en hit rate y PF |
| 30d (1 mes) | **Trend** | V1 | 7004 | 15.2% | +3.46% | 1.51 | 18.5% | +5.21% | 1.48 | Referencia V1 |
| 30d (1 mes) | **Trend** | V2 | 7004 | 38.4% | -3.27% | 0.68 | 42.5% | +1.41% | 1.11 | Mixto o sin mejora en ambas |
| 30d (1 mes) | **Trend** | V3 | 7004 | 38.4% | -3.27% | 0.68 | 0.0% | -23.79% | 0.00 | Mixto o sin mejora en ambas |
| 30d (1 mes) | **Reversal** | V1 | 5904 | 11.4% | -1.85% | 0.82 | 14.9% | -6.12% | 0.65 | Referencia V1 |
| 30d (1 mes) | **Reversal** | V2 | 5904 | 41.1% | -1.42% | 0.86 | 100.0% | +52.36% | 2.50 | Mejora en hit rate y PF |
| 30d (1 mes) | **Reversal** | V3 | 5904 | 41.1% | -1.42% | 0.86 | 0.0% | -12.42% | 0.00 | Mejora en hit rate y PF |
| 30d (1 mes) | **Breakout** | V1 | 8748 | 33.3% | +17.55% | 44.61 | 37.6% | +25.58% | 38.65 | Referencia V1 |
| 30d (1 mes) | **Breakout** | V2 | 2609 | 43.9% | +18.32% | 101.60 | 66.8% | +27.08% | 39.79 | Mejora en hit rate y PF |
| 30d (1 mes) | **Breakout** | V3 | 2962 | 44.0% | +18.88% | 116.07 | 64.3% | +26.26% | 47.80 | Mejora en hit rate y PF |
| 30d (1 mes) | **Volatility** | V1 | 10983 | 19.7% | +4.32% | 1.64 | 23.4% | +8.33% | 1.94 | Referencia V1 |
| 30d (1 mes) | **Volatility** | V2 | 745 | 37.0% | +9.87% | 4.68 | 83.9% | +27.01% | 10.70 | Mejora en hit rate y PF |
| 30d (1 mes) | **Volatility** | V3 | 862 | 38.4% | +9.48% | 3.75 | 81.7% | +24.31% | 11.00 | Mejora en hit rate y PF |
| 30d (1 mes) | **Momentum** | V1 | 9578 | 15.3% | +0.73% | 1.08 | 20.0% | +4.53% | 1.39 | Referencia V1 |
| 30d (1 mes) | **Momentum** | V2 | 48 | 47.9% | +6.77% | 3.74 | 45.7% | +2.87% | 1.23 | Mejora en hit rate y PF |
| 30d (1 mes) | **Momentum** | V3 | 194 | 39.7% | +6.23% | 4.99 | 42.9% | -5.18% | 0.52 | Mejora en hit rate y PF |
| 90d (3 meses) | **Trend** | V1 | 5893 | 11.0% | -7.19% | 0.63 | 18.1% | -0.60% | 0.98 | Referencia V1 |
| 90d (3 meses) | **Trend** | V2 | 5893 | 43.8% | -3.82% | 0.78 | 72.7% | +175.90% | 2.50 | Mejora en hit rate y PF |
| 90d (3 meses) | **Trend** | V3 | 5893 | 43.8% | -3.82% | 0.78 | 77.4% | +172.31% | 656.09 | Mejora en hit rate y PF |
| 90d (3 meses) | **Reversal** | V1 | 5146 | 16.7% | +0.96% | 1.06 | 17.5% | -2.89% | 0.90 | Referencia V1 |
| 90d (3 meses) | **Reversal** | V2 | 5146 | 40.9% | -6.99% | 0.65 | 30.8% | -61.89% | 0.29 | Mixto o sin mejora en ambas |
| 90d (3 meses) | **Reversal** | V3 | 5146 | 40.9% | -6.99% | 0.65 | 28.6% | -32.56% | 0.42 | Mixto o sin mejora en ambas |
| 90d (3 meses) | **Breakout** | V1 | 8081 | 40.3% | +34.63% | 39.34 | 39.4% | +50.15% | 34.52 | Referencia V1 |
| 90d (3 meses) | **Breakout** | V2 | 635 | 57.2% | +23.71% | 39.73 | 76.5% | +92.50% | 2.50 | Mejora en hit rate y PF |
| 90d (3 meses) | **Breakout** | V3 | 707 | 55.3% | +24.90% | 45.97 | 75.7% | +90.94% | 190.25 | Mejora en hit rate y PF |
| 90d (3 meses) | **Volatility** | V1 | 9662 | 23.4% | +5.82% | 1.38 | 23.4% | +9.49% | 1.50 | Referencia V1 |
| 90d (3 meses) | **Volatility** | V2 | 582 | 56.4% | +16.45% | 4.75 | 76.2% | +45.49% | 2.52 | Mejora en hit rate y PF |
| 90d (3 meses) | **Volatility** | V3 | 616 | 55.4% | +15.65% | 4.49 | 76.8% | +44.44% | 2.50 | Mejora en hit rate y PF |
| 90d (3 meses) | **Momentum** | V1 | 8540 | 18.1% | +1.09% | 1.06 | 20.2% | +0.82% | 1.03 | Referencia V1 |
| 90d (3 meses) | **Momentum** | V2 | 168 | 39.3% | +12.19% | 4.03 | 50.0% | -21.20% | 0.32 | Mejora en hit rate y PF |
| 90d (3 meses) | **Momentum** | V3 | 186 | 41.9% | +13.09% | 4.53 | 39.3% | -42.65% | 0.15 | Mejora en hit rate y PF |

---

## 3. Matrices de redundancia y correlación por horizonte (V2)

Las correlaciones se calculan sobre la misma muestra OOS para facilitar la comparación entre horizontes.

### Horizonte 7d (1 semana)

| Experto | Trend | Reversal | Breakout | Volatility | Momentum |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Trend** | +1.000 | +0.318 | +0.087 | +0.272 | +0.035 |
| **Reversal** | +0.318 | +1.000 | +0.274 | +0.304 | +0.308 |
| **Breakout** | +0.087 | +0.274 | +1.000 | +0.205 | +0.197 |
| **Volatility** | +0.272 | +0.304 | +0.205 | +1.000 | +0.056 |
| **Momentum** | +0.035 | +0.308 | +0.197 | +0.056 | +1.000 |

### Horizonte 14d (2 semanas)

| Experto | Trend | Reversal | Breakout | Volatility | Momentum |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Trend** | +1.000 | +0.277 | +0.051 | +0.221 | -0.031 |
| **Reversal** | +0.277 | +1.000 | +0.181 | +0.268 | +0.211 |
| **Breakout** | +0.051 | +0.181 | +1.000 | +0.332 | +0.208 |
| **Volatility** | +0.221 | +0.268 | +0.332 | +1.000 | +0.136 |
| **Momentum** | -0.031 | +0.211 | +0.208 | +0.136 | +1.000 |

### Horizonte 30d (1 mes)

| Experto | Trend | Reversal | Breakout | Volatility | Momentum |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Trend** | +1.000 | +0.246 | +0.014 | +0.182 | +0.063 |
| **Reversal** | +0.246 | +1.000 | +0.179 | +0.245 | +0.302 |
| **Breakout** | +0.014 | +0.179 | +1.000 | +0.351 | +0.285 |
| **Volatility** | +0.182 | +0.245 | +0.351 | +1.000 | +0.164 |
| **Momentum** | +0.063 | +0.302 | +0.285 | +0.164 | +1.000 |

### Horizonte 90d (3 meses)

| Experto | Trend | Reversal | Breakout | Volatility | Momentum |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Trend** | +1.000 | +0.250 | -0.200 | +0.138 | -0.010 |
| **Reversal** | +0.250 | +1.000 | -0.023 | +0.147 | +0.213 |
| **Breakout** | -0.200 | -0.023 | +1.000 | +0.117 | +0.210 |
| **Volatility** | +0.138 | +0.147 | +0.117 | +1.000 | +0.126 |
| **Momentum** | -0.010 | +0.213 | +0.210 | +0.126 | +1.000 |


> [!TIP]
> Las correlaciones describen redundancia entre las salidas, pero no demuestran por sí solas complementariedad ni valor predictivo incremental; deben validarse antes de entrenar la Red de Compuertas (Módulo 06).

---

## 4. Conclusiones y Selección de Modelos

1. Los resultados son descriptivos por horizonte; V2/V3 no se consideran superiores salvo que mejoren conjuntamente las métricas indicadas frente a V1 en el periodo correspondiente.
2. El horizonte de 90 días tiene menos episodios independientes y mayor solapamiento potencial; interpretar sus métricas con cautela.
3. Estas métricas no incluyen costos de transacción ni constituyen un backtest de cartera. Los modelos requieren validación/calibración adicional antes de integrarse en el orquestador.

---
*Informe generado automáticamente por el motor de Modelos Especialistas en 951.9 segundos.*