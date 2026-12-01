# Análisis exploratorio del umbral de liquidez

Fecha: 2026-11-16

## Alcance y método

Se estimó, para cada activo, la mediana de `quote_volume` de sus últimos 90 registros diarios hasta el cierre de entrenamiento de cada fold: F1 (2020-12-31), F2 (2021-12-31), F3 (2022-12-31) y F4 (2023-12-31). Los datos proceden de `data/processed/crypto/*_processed.csv`. En los archivos con datos disponibles se usó `quote_volume` reportado; no se usó el proxy `close × volume`. Se excluyó el periodo final 2025.

La distribución de entrenamiento excluye los cinco activos reservados del manifiesto. Este análisis describe niveles históricos de volumen; no demuestra que un umbral mejore el rendimiento o la seguridad de admisión.

## Distribución por fold

| Fold | Corte | Activos no reservados con 90 observaciones | P10 de mediana de volumen de no reservados (USDT) | Mediana de no reservados (USDT) | Activos reservados disponibles | Mediana de reservados (USDT) |
|---|---|---:|---:|---:|---:|---:|
| F1 | 2020-12-31 | 23 | 1.638.954 | 19.891.819 | 5 | 8.430.889 |
| F2 | 2021-12-31 | 24 | 33.375.744 | 128.297.187 | 5 | 85.597.719 |
| F3 | 2022-12-31 | 25 | 2.797.447 | 21.440.501 | 5 | 19.609.924 |
| F4 | 2023-12-31 | 25 | 8.129.470 | 27.445.403 | 5 | 36.134.135 |

El P10 del grupo no reservado varía aproximadamente 20 veces entre folds (1,64 M–33,38 M USDT). Por tanto, los datos no respaldan todavía un umbral fijo y estable.

## Candidato exploratorio

La mediana de los cuatro P10 por fold es **5.463.459 USDT** (aproximadamente **5,46 M USDT**) de volumen cotizado mediano en una ventana de 90 observaciones. Es un punto de partida descriptivo, no un valor calibrado ni aplicado.

Al probarlo retrospectivamente contra estas distribuciones:

| Fold | No reservados que superarían el candidato | Reservados que superarían el candidato |
|---|---:|---:|
| F1 | 17/23 | 4/5 |
| F2 | 23/24 | 5/5 |
| F3 | 20/25 | 4/5 |
| F4 | 23/25 | 5/5 |
| **Total de observaciones activo-fold** | **83/97** | **18/20** |

El resultado varía por régimen: el mismo corte acepta entre 17 y 23 de los activos no reservados disponibles por fold. Además, solo hay cinco activos reservados y cuatro snapshots anuales; esto es insuficiente para inferir por sí solo la calidad de admisión.

## Recomendación

**No activar aún el candidato de 5,46 M USDT.** Antes, el módulo 08 debe comprobar si la calidad/rendimiento de los activos cambia con liquidez y comparar vistos frente a reservados, por fold y con costos. Después se puede aprobar un umbral fijo o una regla adaptativa. Hasta entonces, mantener el umbral sin configurar evita presentar una regla de distribución como validada; la admisión normal sigue bloqueada por diseño.

