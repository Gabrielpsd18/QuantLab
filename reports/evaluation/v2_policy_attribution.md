# Diagnóstico de atribución V2

## Alcance e interpretación

Este diagnóstico descompone las operaciones simuladas por activo, escenario,
costos y motivo de omisión. Para cada operación cerrada compara además el retorno
neto de la política con un largo rolling en el **mismo activo, fecha de decisión,
horizonte y nocional realmente asignado**. Es una comparación descriptiva
emparejada a nivel de operación; no sustituye el bootstrap pareado por calendario
del informe principal ni constituye evidencia confirmatoria. En señales cortas,
el largo emparejado es una contrafactual direccional (mantener largo en la misma
entrada), no un baseline simétrico de estrategia corta.

Los aportes de P&L son aditivos como fracción del equity inicial y no equivalen al
retorno compuesto de la cartera. Solo se incluyen candidatos resueltos que
entraron y cerraron dentro del periodo evaluado; las omisiones por solapamiento o
capacidad se cuentan, pero no se les atribuye P&L. Las operaciones no resueltas
siguen excluidas y se reportan en el comparador principal. El test final 2025 no
se consultó.

## Política, costos y capacidad

| Fold | Partición | Horizonte (d) | Política | Operaciones cerradas | Omitidas por solapamiento | Omitidas por capacidad | P&L bruto atribuido (% equity inicial) | Arrastre de costos (% equity inicial) | P&L neto atribuido (% equity inicial) | Exceso vs largo emparejado (% equity inicial) | Cobertura del emparejamiento (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F3 | reserved_validation | 7 | buy_and_hold | 259 | 1527 | 0 | 74.74 | 4.41 | 70.33 | 0.00 | 100.00 |
| F3 | reserved_validation | 7 | ml_equal_weight | 309 | 939 | 0 | 46.58 | 4.96 | 41.62 | -55.62 | 98.71 |
| F3 | reserved_validation | 7 | playbook_rules | 313 | 953 | 0 | 52.08 | 5.17 | 46.91 | -56.87 | 98.72 |
| F3 | validation | 7 | buy_and_hold | 1184 | 6939 | 42 | 96.35 | 9.42 | 86.93 | 0.00 | 100.00 |
| F3 | validation | 7 | ml_equal_weight | 1369 | 4105 | 58 | 48.98 | 11.06 | 37.92 | -125.95 | 99.05 |
| F3 | validation | 7 | playbook_rules | 1381 | 4174 | 56 | 59.13 | 11.61 | 47.53 | -126.46 | 99.06 |
| F4 | reserved_validation | 7 | buy_and_hold | 257 | 1492 | 0 | 28.04 | 4.04 | 24.00 | 0.00 | 100.00 |
| F4 | reserved_validation | 7 | ml_equal_weight | 290 | 832 | 0 | 19.64 | 4.03 | 15.62 | -44.16 | 100.00 |
| F4 | reserved_validation | 7 | playbook_rules | 298 | 911 | 0 | 22.53 | 4.26 | 18.27 | -40.40 | 100.00 |
| F4 | validation | 7 | buy_and_hold | 1186 | 6935 | 33 | 70.92 | 7.81 | 63.11 | 0.00 | 100.00 |
| F4 | validation | 7 | ml_equal_weight | 1362 | 3899 | 55 | 89.35 | 10.92 | 78.43 | -181.82 | 100.00 |
| F4 | validation | 7 | playbook_rules | 1408 | 4195 | 52 | 71.61 | 11.22 | 60.40 | -187.45 | 100.00 |
| F3 | reserved_validation | 14 | buy_and_hold | 129 | 1622 | 0 | 66.54 | 2.23 | 64.31 | 0.00 | 100.00 |
| F3 | reserved_validation | 14 | ml_equal_weight | 229 | 941 | 0 | 39.48 | 3.51 | 35.97 | -120.41 | 96.07 |
| F3 | reserved_validation | 14 | playbook_rules | 232 | 1027 | 0 | 50.48 | 3.68 | 46.80 | -110.43 | 96.55 |
| F3 | validation | 14 | buy_and_hold | 592 | 7357 | 52 | 101.48 | 4.74 | 96.74 | 0.00 | 100.00 |
| F3 | validation | 14 | ml_equal_weight | 991 | 4209 | 62 | 61.96 | 8.25 | 53.71 | -210.14 | 97.58 |
| F3 | validation | 14 | playbook_rules | 1013 | 4500 | 42 | 46.31 | 7.81 | 38.51 | -192.69 | 97.53 |
| F4 | reserved_validation | 14 | buy_and_hold | 128 | 1586 | 0 | 25.25 | 1.99 | 23.25 | 0.00 | 100.00 |
| F4 | reserved_validation | 14 | ml_equal_weight | 213 | 854 | 0 | 10.98 | 2.89 | 8.09 | -65.93 | 100.00 |
| F4 | reserved_validation | 14 | playbook_rules | 211 | 969 | 0 | 9.55 | 2.95 | 6.60 | -65.44 | 100.00 |
| F4 | validation | 14 | buy_and_hold | 593 | 7347 | 46 | 72.24 | 3.99 | 68.25 | 0.00 | 100.00 |
| F4 | validation | 14 | ml_equal_weight | 1013 | 4030 | 46 | 36.85 | 7.15 | 29.70 | -341.76 | 99.70 |
| F4 | validation | 14 | playbook_rules | 1040 | 4442 | 58 | 18.28 | 6.94 | 11.34 | -363.98 | 99.33 |

## Concentración por activo

El principal activo y la cuota de los cinco activos con mayor P&L positivo por
celda permiten identificar concentración; una cuota alta no valida una política.
En `reserved_validation`, la cuota top 5 alcanza 100 % porque el universo reservado
contiene alrededor de cinco activos; no debe interpretarse por sí sola como una
concentración anómala.

| Fold | Partición | Horizonte (d) | Activo con mayor aporte positivo | Cuota del P&L positivo (%) | Cuota top 5 activos (%) | P&L neto atribuido del activo (%) |
|---|---|---|---|---|---|---|
| F3 | reserved_validation | 7 | NEARUSDT | 28.64 | 100.00 | 18.58 |
| F3 | reserved_validation | 14 | AVAXUSDT | 28.79 | 100.00 | 19.01 |
| F3 | validation | 7 | SOLUSDT | 7.76 | 28.89 | 11.51 |
| F3 | validation | 14 | SOLUSDT | 7.18 | 28.73 | 8.81 |
| F4 | reserved_validation | 7 | NEOUSDT | 23.60 | 100.00 | 7.84 |
| F4 | reserved_validation | 14 | NEARUSDT | 30.15 | 100.00 | 6.28 |
| F4 | validation | 7 | LUNCUSDT | 7.35 | 30.26 | 10.51 |
| F4 | validation | 14 | DOGEUSDT | 6.51 | 29.16 | 7.21 |

## Desglose por escenario

Se muestra el escenario con más operaciones cerradas en cada celda. El CSV
contiene el desglose de todos los escenarios y agrupa las observaciones OOD.

| Fold | Partición | Horizonte (d) | Régimen con más operaciones | Operaciones | P&L neto atribuido (%) | Exceso vs largo emparejado (%) |
|---|---|---|---|---|---|---|
| F3 | reserved_validation | 7 | scenario_1 | 147 | 24.12 | -3.21 |
| F3 | reserved_validation | 14 | scenario_1 | 118 | 20.24 | -20.70 |
| F3 | validation | 7 | scenario_1 | 605 | 9.47 | -13.00 |
| F3 | validation | 14 | scenario_1 | 512 | 38.62 | -33.43 |
| F4 | reserved_validation | 7 | scenario_5 | 95 | 3.67 | -27.46 |
| F4 | reserved_validation | 14 | scenario_3 | 103 | 14.21 | -69.93 |
| F4 | validation | 7 | scenario_5 | 472 | 26.52 | -99.15 |
| F4 | validation | 14 | scenario_3 | 494 | 47.48 | -359.34 |

## Aporte por dirección

Cuando un ensemble incluyó expertos con direcciones distintas en una misma
oportunidad, `direction_mix` las conserva como una etiqueta mixta. Esto ayuda a
distinguir selección de dirección de gestión/salida; no se usa para seleccionar
una nueva política.

| Fold | Partición | Horizonte (d) | Dirección de señales | Operaciones | P&L neto atribuido (%) | Exceso vs largo emparejado (%) |
|---|---|---|---|---|---|---|
| F3 | reserved_validation | 7 | corto | 131 | 2.80 | -5.92 |
| F3 | reserved_validation | 7 | corto\|largo | 20 | 0.70 | -16.12 |
| F3 | reserved_validation | 7 | largo | 158 | 38.12 | -33.58 |
| F3 | reserved_validation | 14 | corto | 86 | 2.10 | -33.15 |
| F3 | reserved_validation | 14 | corto\|largo | 13 | -4.13 | -26.04 |
| F3 | reserved_validation | 14 | largo | 130 | 38.00 | -61.22 |
| F3 | validation | 7 | corto | 533 | -1.16 | -22.87 |
| F3 | validation | 7 | corto\|largo | 106 | 2.11 | -37.08 |
| F3 | validation | 7 | largo | 730 | 36.96 | -66.01 |
| F3 | validation | 14 | corto | 377 | -1.05 | -72.84 |
| F3 | validation | 14 | corto\|largo | 61 | 2.72 | -35.14 |
| F3 | validation | 14 | largo | 553 | 52.03 | -102.16 |
| F4 | reserved_validation | 7 | corto | 135 | 16.60 | -0.42 |
| F4 | reserved_validation | 7 | corto\|largo | 22 | 3.05 | -12.43 |
| F4 | reserved_validation | 7 | largo | 133 | -4.04 | -31.31 |
| F4 | reserved_validation | 14 | corto | 92 | 4.26 | -17.55 |
| F4 | reserved_validation | 14 | corto\|largo | 5 | 0.94 | -2.02 |
| F4 | reserved_validation | 14 | largo | 116 | 2.89 | -46.36 |
| F4 | validation | 7 | corto | 606 | 48.52 | 20.18 |
| F4 | validation | 7 | corto\|largo | 82 | 8.03 | -19.90 |
| F4 | validation | 7 | largo | 674 | 21.89 | -182.10 |
| F4 | validation | 14 | corto | 428 | 22.17 | -11.48 |
| F4 | validation | 14 | corto\|largo | 31 | 1.64 | -17.27 |
| F4 | validation | 14 | largo | 554 | 5.89 | -313.01 |

## Decisión

El desglose es exploratorio porque usa los mismos folds y activos reservados que
la evaluación anterior. No se optimizaron umbrales, no se seleccionaron
subgrupos como política y no se cambió ningún modelo. Cualquier hipótesis
derivada debe fijarse antes de probarse en una partición realmente no consultada.
En las ocho celdas del ensemble, el P&L atribuido a las operaciones cerradas quedó por debajo del largo emparejado. La tabla de dirección permite distinguir exposición direccional
de gestión de salida, pero no identifica causalidad ni tiene intervalos de
confianza por subgrupo. El costo observado es uniforme: 14.00 bps por operación; estos datos no permiten medir sensibilidad a distintos costos. El estado `not_confirmed` y los criterios
previos de promoción permanecen vigentes.
