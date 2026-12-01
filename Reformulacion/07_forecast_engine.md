# Módulo 07 — Probabilistic Forecast Engine

**Función:** producir la salida del sistema: **distribuciones de resultados** por horizonte, no una etiqueta única.

## Horizontes

| Horizonte | Qué estudia | Fiabilidad esperada |
|---|---|---|
| 7 días (1 semana) | Impulsos, rupturas, retrocesos | Corto plazo |
| 14 días (2 semanas) | Consolidaciones y momentum | Corto/medio plazo |
| 30 días (1 mes) | Tendencias y swings | Medio plazo |
| 90 días (3 meses) | Régimen y tendencia estructural | **Exploratoria** (menos episodios independientes) |

Los cuatro sistemas comparten representación pero generan **predicciones independientes**. Pueden discrepar sin contradicción: un rebote semanal puede ocurrir dentro de una tendencia bajista trimestral.

## Salidas por horizonte

1. P(retorno positivo)
2. P(retorno negativo)
3. P(movimiento lateral) — con umbral dependiente de volatilidad y costos
4. Distribución de retornos
5. Cuantiles (P10, P25, P50, P75, P90)
6. Incertidumbre de la estimación (distinguir *aleatoria* —ruido del mercado— de *epistémica* —falta de datos/escenario raro)
7. Rangos de precio = precio actual × (1 + cuantil)
8. Escenarios análogos históricos y banderas OOD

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
Horizonte 7d (1 semana): P(+)=0.52 · P(−)=0.38 · P(lateral)=0.10
               P10=-6.0%  P25=-2.5%  P50=+0.8%  P75=+3.5%  P90=+7.0%
Expertos: Breakout 0.40 · Volatility 0.30 · Momentum 0.20 ...
Escenarios similares: 43 episodios en 11 activos
```

## Regla de oro

Los percentiles son **cuantiles de una distribución predictiva**, no objetivos garantizados. Si el sistema no está calibrado, las probabilidades no se muestran como válidas.
