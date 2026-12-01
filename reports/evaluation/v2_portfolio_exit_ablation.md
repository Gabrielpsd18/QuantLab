# Ablación de gestión de salida V2 a nivel de cartera

## Diseño

Se comparan dos replays del ensemble con las mismas señales accionables y
direcciones: el plan de salida original y mantener cada posición hasta el
horizonte fijo. Ambos se restringen al mismo universo de señales con resultado
original resuelto, salida compatible con la entrada/fold y ventana de precios
completa y válida. Conservan dirección y costos registrados; cada variante
vuelve a simular entradas, cierres, tamaño nocional (10.0%
del equity), límite de exposición
(100.0%), solapamiento y capacidad; la asignación se
recalcula con el equity propio de cada variante.

El delta de retorno total es horizonte fijo menos plan actual y es un resultado
observado, no tiene intervalo. El intervalo informado corresponde al exceso
diario medio anualizado bootstrap pareado por bloques de 30 días (1000
réplicas). Ambos usan calendario común. Retorno y drawdown provienen de equity
realizada al cierre de operaciones; no es una medición mark-to-market
intratrade.

## Resultados

El horizonte fijo tiene mayor retorno total en 5 de
8 celdas; el límite inferior del intervalo pareado del
exceso diario queda por encima de cero en 0. Son resultados
exploratorios sobre folds y particiones ya consultados.

| Fold | Partición | Horizonte (d) | Señales elegibles | Universo común | Excluidas del universo común | Operaciones plan actual | Operaciones horizonte fijo | Solapamiento actual | Solapamiento fijo | Capacidad actual | Capacidad fija | Retorno plan actual (%) | Retorno horizonte fijo (%) | Delta retorno total (pp) | CAGR plan actual (%) | CAGR horizonte fijo (%) | Exceso diario anualizado (%) | IC 95% inferior | IC 95% superior | Drawdown actual (%) | Drawdown fijo (%) | Exposición media actual (%) | Exposición media fija (%) | Exposición máxima actual (%) | Exposición máxima fija (%) | Bloques bootstrap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F3 | reserved_validation | 7 | 1248 | 1240 | 8 | 305 | 233 | 935 | 1007 | 0 | 0 | 45.33 | 43.82 | -1.51 | 45.48 | 43.96 | -0.48 | -35.53 | 42.97 | -10.14 | -13.02 | 44.08 | 44.58 | 50.80 | 51.15 | 13 |
| F3 | validation | 7 | 5532 | 5506 | 26 | 1356 | 992 | 4092 | 4200 | 58 | 314 | 44.35 | 46.13 | 1.77 | 44.50 | 46.28 | 3.43 | -46.26 | 51.96 | -22.41 | -29.24 | 97.75 | 97.68 | 100.00 | 100.00 | 13 |
| F4 | reserved_validation | 7 | 1122 | 1122 | 0 | 290 | 225 | 832 | 897 | 0 | 0 | 15.62 | 19.92 | 4.31 | 15.62 | 19.92 | 3.47 | -32.77 | 44.02 | -13.60 | -18.04 | 41.98 | 43.02 | 50.74 | 52.15 | 13 |
| F4 | validation | 7 | 5316 | 5315 | 1 | 1362 | 1016 | 3898 | 4127 | 55 | 172 | 78.43 | 108.02 | 29.59 | 78.43 | 108.02 | 15.69 | -47.97 | 86.18 | -24.90 | -32.40 | 96.90 | 96.63 | 100.00 | 100.00 | 13 |
| F3 | reserved_validation | 14 | 1170 | 1142 | 28 | 220 | 120 | 922 | 1022 | 0 | 0 | 31.67 | 16.63 | -15.04 | 31.77 | 16.68 | -12.43 | -36.81 | 10.35 | -12.70 | -11.57 | 44.09 | 45.90 | 51.02 | 53.42 | 13 |
| F3 | validation | 14 | 5262 | 5182 | 80 | 967 | 461 | 4155 | 3978 | 60 | 743 | 55.10 | 18.63 | -36.47 | 55.29 | 18.69 | -26.80 | -77.08 | 18.45 | -22.04 | -16.36 | 96.79 | 96.23 | 100.00 | 100.00 | 13 |
| F4 | reserved_validation | 14 | 1067 | 1067 | 0 | 213 | 117 | 854 | 950 | 0 | 0 | 8.09 | 32.25 | 24.16 | 8.09 | 32.25 | 20.17 | -26.98 | 86.00 | -21.27 | -21.23 | 43.48 | 44.70 | 52.00 | 52.08 | 13 |
| F4 | validation | 14 | 5089 | 5078 | 11 | 1010 | 488 | 4022 | 4132 | 46 | 458 | 34.98 | 113.28 | 78.29 | 34.98 | 113.28 | 45.30 | -20.74 | 128.77 | -27.04 | -17.79 | 96.18 | 96.19 | 100.00 | 100.00 | 13 |

## Límites y decisión

El universo común excluye señales sin salida original resuelta, con una salida
incompatible con la entrada/fold o sin ventana fija completa, sin gaps imputados
y con precios válidos. La tabla informa cuántas señales quedaron fuera. Dentro
del universo común, las variantes pueden abrir distinta cantidad de operaciones
porque una posición más larga cambia solapamiento y capacidad; esa es parte del
efecto evaluado. El P&L no realizado no se marca diariamente, y una caída del
equity realizado puede elevar la exposición de posiciones abiertas por encima
del límite de entrada.

F3/F4 y `validation`/`reserved_validation` ya fueron consultados. Esto no es
evidencia confirmatoria, no habilita gating B ni integración operativa. El test
final 2025 no se consultó.
