# Módulo 02 — Feature Engine

**Función:** transformar OHLCV en características matemáticas **independientes del precio nominal**, para que BTC y DOGE sean comparables.

## Familias de características

| Familia | Variables |
|---|---|
| Precio | Retornos, rangos, gaps, cambios porcentuales |
| Tendencia | SMA, EMA, pendiente, estructura de máximos y mínimos |
| Momentum | RSI, MACD, ROC |
| Volatilidad | ATR, desviación estándar, ancho de Bollinger |
| Volumen | Volumen relativo, OBV, cambios de volumen |
| Estructura | Distancia a extremos, compresión de rango, amplitud, duración |

## Variables requeridas por las técnicas de los expertos

Para que cada experto pueda interpretar sus técnicas en contexto (ver módulo 05), el Feature Engine debe cubrir, además de lo anterior:

| Experto | Variables técnicas |
|---|---|
| Trend | SMA, EMA, MACD, **ADX** (fuerza de tendencia) |
| Reversal | RSI, Bollinger %B, **divergencias RSI/MACD–precio**, distancia a la media |
| Breakout | Distancia a S/R, **Donchian Channels** (máx./mín. de N periodos), volumen relativo, **retesteos** de niveles |
| Volatility | ATR relativo, **Bollinger Squeeze** (ancho/percentil), **Keltner Channels**, razón de expansión |
| Momentum | ROC, RSI, MACD, **fuerza relativa** (frente a BTC/mercado) |

Todas normalizadas (relativas al precio, z-scores o percentiles) y calculadas **sin look-ahead**. Las divergencias se detectan sobre pivotes confirmados con retraso.

## Especificación de cada técnica

Las fórmulas exactas, parámetros estándar, rangos de búsqueda y features resultantes de **cada técnica** (SMA/EMA, MACD, ADX/DMI, Donchian, zonas S/R, RSI, Bollinger, divergencias, z-score, ATR, squeeze, Keltner, ROC, fuerza relativa, OBV/volumen relativo) están en `modulos/05b_catalogo_tecnicas_trading.md`. Reglas de implementación:

- **Una sola convención de suavizado** documentada: RSI, ATR y ADX usan el suavizado de Wilder (RMA, α = 1/N); sustituirlo por EMA/SMA cambia los valores.
- Periodos en **días calendario** (cripto 24/7).
- Pivotes y divergencias solo con **pivotes confirmados** (retraso de *k* velas respetado) y con filtros de distancia mínima entre pivotes y diferencia mínima del oscilador.
- Variables de **percentil propio** (ATR%, BandWidth, RVOL, RSI) en vez de umbrales absolutos, para comparar activos.
- Variables de **contexto compartidas** por los módulos de técnica: ADX y su pendiente, percentil de ATR%, percentil de BandWidth, distancia a zona S/R, RVOL, posición frente a la media larga.
- Cada parámetro se declara en el `technique_registry` con valor por defecto y rango de búsqueda.

## Normalización (clave)

$$ r_t = \frac{P_t}{P_{t-1}} - 1 \qquad d_{SMA} = \frac{P_t - SMA_{20}}{SMA_{20}} \qquad ATR_{rel} = \frac{ATR_{14}}{P_t} $$

- Preferir **retornos logarítmicos**, distancias relativas y z-scores sobre ventanas móviles.
- Volumen relativo = volumen / media móvil del volumen.
- Ajustar *scalers* **solo con datos de train**.

## Niveles de soporte/resistencia (para modelo y visualización)

- Detectar extremos locales (pivotes) con ventana configurable.
- Agrupar pivotes cercanos en **zonas** (no líneas exactas), con fuerza = número de toques y recencia.
- Variables resultantes: distancia relativa a la zona de soporte/resistencia más cercana, fuerza, número de toques.
- Estas zonas sirven como **feature** y como **ayuda visual** (módulo 09).

## Contexto del activo (se entrega al meta-modelo)

- Capitalización/liquidez relativa, volatilidad histórica, correlación móvil con BTC, antigüedad del activo.

## Reglas

- **Sin look-ahead:** cada variable en `t` usa solo información ≤ `t`. Los pivotes se confirman con retraso (hay que esperar velas posteriores) y ese retraso debe respetarse.
- Tratar NaN iniciales de las ventanas móviles de forma explícita.
- Una función por variable, con tests unitarios.

## Historial mínimo (warm-up) (v2)

Con ventanas de hasta 120 velas y medias de hasta 200 días, cada moneda necesita ≈ 320 días de historial antes de producir su primer vector válido. Las primeras filas se marcan como no utilizables (NaN explícitos) y no entran a entrenamiento ni a evaluación.

## Entregable

`data/features/` con una tabla (activo, fecha, variables) + documentación de cada variable.

## Estado de implementación y evaluación

- `src/feature_engine/technique_registry.json` declara 22 técnicas con parámetros por defecto, rangos de búsqueda, roles e invalidaciones; el pipeline valida y consume ese registro.
- El pipeline genera divergencias RSI/MACD/OBV sobre pivotes confirmados, eventos de ruptura y retesteo, fuerza relativa frente a BTC, rankings de liquidez transversales por fecha y percentiles móviles. Los canales Donchian usan únicamente velas completadas.
- La consolidación actual contiene 68,991 filas y 128 columnas, incluidos los datos originales y los targets 7/14/30/90d.
- La rejilla 3/5/7/10/14/21/30/45/60/90d se evaluó con cortes temporales purgados. El informe está en `reports/baseline/horizon_grid_3_90_report.md`.
- La validación retuvo 5/7/10/14d; de los horizontes configurados actualmente, solo 7d y 14d mostraron una ventaja direccional pequeña. 30d y 90d no se retuvieron, y la predicción de magnitud no superó el baseline para ningún horizonte. Por ello, no se considera confirmada toda la configuración actual ni se cambian automáticamente sus targets.
- Las métricas de prueba se reportan como comprobación final y no se usan para seleccionar horizontes. Estos resultados son exploratorios y no demuestran rentabilidad tras costos.
