# Ablación de gestión de salida V2

## Diseño

Se toman las operaciones **realmente abiertas y cerradas** por `ml_equal_weight`.
Para cada una se conserva activo, fecha de entrada, dirección de los expertos y
nocional asignado; el contrafactual cierra en el horizonte fijo (7/14 días), con
el mismo costo y precio diario de cierre. La fórmula corta replica el simulador:
`entry / exit - 1`; la larga usa `exit / entry - 1`. Las señales mixtas promedian
los resultados direccionales de sus expertos.

El delta es **horizonte fijo menos plan actual**: positivo favorece mantener hasta
el horizonte; negativo favorece el plan actual en esa operación. El intervalo
95 % de las filas por celda y dirección remuestrea bloques de 30 días de fechas
de decisión, 1000 réplicas, solo cuando hay al menos 30 operaciones
emparejadas y 6 bloques temporales. Los cortes por activo/escenario son
descriptivos y no llevan intervalos confirmatorios.

## Resultados por celda

El horizonte fijo tiene un delta medio positivo en 8 de
8 celdas; el intervalo por bloques queda completamente por encima
de cero en 2. Estos intervalos son exploratorios y no
modifican el estado `not_confirmed`.

| Fold | Partición | Horizonte (d) | Operaciones | Emparejadas | Cobertura (%) | Retorno medio plan actual (%) | Retorno medio horizonte fijo (%) | Fijo - actual (%) | IC 95% inferior | IC 95% superior | Casos donde fijo supera plan (%) | Delta P&L (% equity inicial) | Drawdown realizado actual (%) | Arrastre costos actual (%) | Omitidas por solapamiento | Omitidas por capacidad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F3 | reserved_validation | 7 | 309 | 305 | 98.71 | 1.30 | 2.20 | 0.90 | -0.13 | 2.11 | 59.34 | 35.51 | -10.14 | 4.96 | 939.00 | 0.00 |
| F3 | validation | 7 | 1369 | 1356 | 99.05 | 0.55 | 1.37 | 0.82 | 0.10 | 1.54 | 55.24 | 82.64 | -22.41 | 11.06 | 4105.00 | 58.00 |
| F4 | reserved_validation | 7 | 290 | 290 | 100.00 | 0.63 | 1.03 | 0.39 | -1.30 | 2.25 | 54.83 | 11.65 | -13.60 | 4.03 | 832.00 | 0.00 |
| F4 | validation | 7 | 1362 | 1362 | 100.00 | 0.99 | 3.25 | 2.26 | -0.53 | 5.71 | 52.13 | 136.00 | -24.90 | 10.92 | 3899.00 | 55.00 |
| F3 | reserved_validation | 14 | 229 | 220 | 96.07 | 1.36 | 3.16 | 1.80 | -0.72 | 4.19 | 55.00 | 46.87 | -12.70 | 3.51 | 941.00 | 0.00 |
| F3 | validation | 14 | 991 | 967 | 97.58 | 1.06 | 2.78 | 1.72 | 0.26 | 3.22 | 57.60 | 85.52 | -22.04 | 8.25 | 4209.00 | 62.00 |
| F4 | reserved_validation | 14 | 213 | 213 | 100.00 | 0.56 | 2.31 | 1.75 | -2.00 | 5.80 | 53.99 | 36.44 | -21.27 | 2.89 | 854.00 | 0.00 |
| F4 | validation | 14 | 1013 | 1010 | 99.70 | 0.92 | 6.88 | 5.96 | -1.20 | 16.06 | 53.96 | 299.16 | -27.04 | 7.15 | 4030.00 | 46.00 |

## Resultados por dirección

| Fold | Partición | Horizonte (d) | Dirección | Operaciones | Emparejadas | Fijo - actual (%) | IC 95% inferior | IC 95% superior | Casos donde fijo supera plan (%) |
|---|---|---|---|---|---|---|---|---|---|
| F3 | reserved_validation | 7 | corto | 131 | 131 | -0.35 | -1.46 | 0.50 | 61.07 |
| F3 | reserved_validation | 7 | corto\|largo | 20 | 20 | 2.58 | — | — | 60.00 |
| F3 | reserved_validation | 7 | largo | 158 | 154 | 1.75 | 0.09 | 3.17 | 57.79 |
| F3 | validation | 7 | corto | 533 | 531 | 0.27 | -0.54 | 0.94 | 53.30 |
| F3 | validation | 7 | corto\|largo | 106 | 105 | 1.23 | 0.01 | 2.82 | 56.19 |
| F3 | validation | 7 | largo | 730 | 720 | 1.18 | -0.08 | 2.19 | 56.53 |
| F4 | reserved_validation | 7 | corto | 135 | 135 | -1.51 | -2.93 | -0.26 | 50.37 |
| F4 | reserved_validation | 7 | corto\|largo | 22 | 22 | 0.41 | — | — | 50.00 |
| F4 | reserved_validation | 7 | largo | 133 | 133 | 2.32 | -0.62 | 5.29 | 60.15 |
| F4 | validation | 7 | corto | 606 | 606 | -1.25 | -2.33 | -0.37 | 47.85 |
| F4 | validation | 7 | corto\|largo | 82 | 82 | 0.65 | -0.19 | 1.43 | 47.56 |
| F4 | validation | 7 | largo | 674 | 674 | 5.62 | -0.07 | 11.15 | 56.53 |
| F3 | reserved_validation | 14 | corto | 86 | 85 | -2.53 | -5.45 | -0.30 | 45.88 |
| F3 | reserved_validation | 14 | corto\|largo | 13 | 13 | 6.02 | — | — | 92.31 |
| F3 | reserved_validation | 14 | largo | 130 | 122 | 4.36 | 0.08 | 7.68 | 57.38 |
| F3 | validation | 14 | corto | 377 | 373 | -0.98 | -2.90 | 0.45 | 53.89 |
| F3 | validation | 14 | corto\|largo | 61 | 60 | 3.72 | 0.23 | 7.25 | 56.67 |
| F3 | validation | 14 | largo | 553 | 534 | 3.38 | 0.58 | 5.19 | 60.30 |
| F4 | reserved_validation | 14 | corto | 92 | 92 | -1.37 | -4.34 | 1.76 | 42.39 |
| F4 | reserved_validation | 14 | corto\|largo | 5 | 5 | 4.50 | — | — | 60.00 |
| F4 | reserved_validation | 14 | largo | 116 | 116 | 4.11 | -3.38 | 9.83 | 62.93 |
| F4 | validation | 14 | corto | 428 | 426 | -1.25 | -4.05 | 0.87 | 47.65 |
| F4 | validation | 14 | corto\|largo | 31 | 31 | 4.16 | 0.44 | 7.93 | 70.97 |
| F4 | validation | 14 | largo | 554 | 553 | 11.62 | -2.01 | 27.88 | 57.87 |

## Contexto por activo y escenario

Se muestran los dos activos y escenarios con más operaciones emparejadas por
celda; el CSV contiene el desglose completo. No se deben seleccionar activos o
escenarios retrospectivamente a partir de estos resultados.

| Desglose | Fold | Partición | Horizonte (d) | Activo/escenario | Operaciones | Emparejadas | Fijo - actual (%) | Delta P&L (%) |
|---|---|---|---|---|---|---|---|---|
| asset | F3 | reserved_validation | 7 | NEARUSDT | 65 | 64 | 1.66 | 13.66 |
| asset | F3 | reserved_validation | 7 | NEOUSDT | 62 | 62 | 0.88 | 7.50 |
| asset | F3 | reserved_validation | 14 | AVAXUSDT | 47 | 46 | 6.01 | 32.30 |
| asset | F3 | reserved_validation | 14 | ETCUSDT | 47 | 44 | -0.58 | -2.04 |
| asset | F3 | validation | 7 | BCHUSDT | 67 | 65 | 1.53 | 8.52 |
| asset | F3 | validation | 7 | FILUSDT | 64 | 63 | 1.01 | 4.76 |
| asset | F3 | validation | 14 | UNIUSDT | 48 | 47 | 0.27 | 1.33 |
| asset | F3 | validation | 14 | ADAUSDT | 45 | 45 | 1.51 | 6.55 |
| asset | F4 | reserved_validation | 7 | ETCUSDT | 60 | 60 | -0.27 | -1.46 |
| asset | F4 | reserved_validation | 7 | NEARUSDT | 60 | 60 | 2.69 | 16.40 |
| asset | F4 | reserved_validation | 14 | NEOUSDT | 46 | 46 | 1.25 | 5.41 |
| asset | F4 | reserved_validation | 14 | NEARUSDT | 44 | 44 | 3.49 | 15.49 |
| asset | F4 | validation | 7 | SHIBUSDT | 64 | 64 | 14.98 | 34.53 |
| asset | F4 | validation | 7 | XLMUSDT | 63 | 63 | 12.24 | 45.42 |
| asset | F4 | validation | 14 | LTCUSDT | 55 | 55 | 0.85 | 2.60 |
| asset | F4 | validation | 14 | SHIBUSDT | 49 | 49 | 15.17 | 33.19 |
| regime | F3 | reserved_validation | 7 | scenario_1 | 147 | 147 | 0.29 | 4.79 |
| regime | F3 | reserved_validation | 7 | scenario_0 | 60 | 58 | 2.58 | 19.21 |
| regime | F3 | reserved_validation | 14 | scenario_1 | 118 | 118 | 1.17 | 15.98 |
| regime | F3 | reserved_validation | 14 | scenario_0 | 45 | 38 | 1.73 | 8.88 |
| regime | F3 | validation | 7 | scenario_1 | 605 | 599 | 0.33 | 16.09 |
| regime | F3 | validation | 7 | scenario_2 | 274 | 272 | 0.69 | 14.35 |
| regime | F3 | validation | 14 | scenario_1 | 512 | 506 | 1.14 | 16.63 |
| regime | F3 | validation | 14 | scenario_0 | 209 | 192 | 1.99 | 34.19 |
| regime | F4 | reserved_validation | 7 | scenario_5 | 95 | 95 | -0.46 | -4.35 |
| regime | F4 | reserved_validation | 7 | scenario_4 | 73 | 73 | 3.35 | 24.73 |
| regime | F4 | reserved_validation | 14 | scenario_3 | 103 | 103 | 3.26 | 33.28 |
| regime | F4 | reserved_validation | 14 | scenario_5 | 38 | 38 | 2.61 | 9.47 |
| regime | F4 | validation | 7 | scenario_5 | 472 | 472 | 4.04 | 87.74 |
| regime | F4 | validation | 7 | scenario_4 | 296 | 296 | 0.80 | 11.49 |
| regime | F4 | validation | 14 | scenario_3 | 494 | 493 | 11.15 | 266.25 |
| regime | F4 | validation | 14 | scenario_4 | 206 | 204 | 2.24 | 25.25 |

## Límites y decisión

Este es un **contrafactual por operación**, no una segunda curva de cartera: no
recalcula la exposición, el solapamiento ni las entradas que se habrían perdido
al prolongar operaciones. Por ello, el delta de P&L atribuido no es un retorno
compuesto ni una prueba de superioridad de cartera. Los costos son iguales en
ambos lados y se cancelan en el delta; la sensibilidad a costos sigue pendiente.
El drawdown reportado corresponde al plan actual solamente.

La evaluación utiliza F3/F4 y particiones ya consultadas, es exploratoria y no
autoriza cambios de umbral, gating B ni integración operativa. El estado
`not_confirmed` sigue vigente; el test final 2025 no se consultó.
