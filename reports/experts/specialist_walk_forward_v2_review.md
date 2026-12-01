# Revisión descriptiva de resultados OOF V2

Fecha de revisión: 2026-11-16

## Alcance

Fuentes: `specialist_walk_forward_v2.csv` y `v2_specialist_oof.csv`. El walk-forward incluye F1–F4, los cinco expertos y los horizontes 7/14/30/90 días. Las predicciones corresponden solo a `validation` y `reserved_validation` de 2021–2024. No se ejecutó el test final de 2025.

Se entrenaron 80 modelos (4 folds × 5 expertos × 4 horizontes) y se escribieron 507.590 filas de predicción. Las métricas se calculan sobre episodios operados; por eso los conteos de filas OOF no son el número de resultados evaluables.

## Resumen por partición

Las medias y medianas de R siguientes son promedios **no ponderados** entre combinaciones fold/experto/horizonte con resultado evaluable. No representan el retorno de una cartera.

| Partición | Combinaciones evaluables | Episodios operados | Media de `mean_R` por combinación | Mediana de `mean_R` | Combinaciones con `mean_R` > 0 | Mediana de profit factor R | Mediana de Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 76/80 | 29.807 | 0,1072 | 0,1298 | 60/76 | 1,2555 | 0,2474 |
| Reserved validation | 76/80 | 6.550 | 0,1221 | 0,1638 | 52/76 | 1,3996 | 0,2512 |

El Brier se informa como resumen descriptivo y no se compara aquí con una línea base de prevalencia. No debe interpretarse por sí solo como calibración suficiente.

## Variación por fold

También son promedios no ponderados de las combinaciones evaluables de cada fold.

| Partición | Fold | Combinaciones evaluables | Episodios operados | Media de `mean_R` por combinación | Combinaciones con `mean_R` > 0 |
|---|---|---:|---:|---:|---:|
| Validation | F1 (2021) | 18/20 | 6.541 | 0,0892 | 14/18 |
| Validation | F2 (2022) | 20/20 | 6.836 | 0,1108 | 16/20 |
| Validation | F3 (2023) | 18/20 | 7.570 | 0,1266 | 13/18 |
| Validation | F4 (2024) | 20/20 | 8.860 | 0,1022 | 17/20 |
| Reserved validation | F1 (2021) | 18/20 | 1.503 | 0,2463 | 14/18 |
| Reserved validation | F2 (2022) | 20/20 | 1.429 | 0,1208 | 16/20 |
| Reserved validation | F3 (2023) | 18/20 | 1.709 | 0,1329 | 12/18 |
| Reserved validation | F4 (2024) | 20/20 | 1.909 | 0,0020 | 10/20 |

El resultado de activos reservados en F4 queda prácticamente en cero en este resumen; no debe ocultarse tras promediar folds.

## Calibración y grupos sin operaciones

Cuatro combinaciones modelo/fold no obtuvieron calibrador con el conjunto cronológico disponible. En validation y reserved validation esas mismas combinaciones no produjeron episodios operados evaluables:

- F1 — `TrendExpert`, 14 días
- F1 — `TrendExpert`, 90 días
- F3 — `TrendExpert`, 90 días
- F3 — `VolatilityExpert`, 90 días

En total, 8 de las 160 filas de métricas no tienen episodios operados. No se redujo el mínimo de calibración ni se fabricaron resultados para esas celdas.

## Intervalos por bootstrap de bloques

La columna `mean_R_ci` contiene intervalos por bloques de 30 días. Recuento de las 80 combinaciones por partición:

| Partición | Límite inferior > 0 | Intervalo cruza 0 | Límite superior < 0 | Sin intervalo |
|---|---:|---:|---:|---:|
| Validation | 5 | 71 | 0 | 4 |
| Reserved validation | 18 | 55 | 2 | 5 |

Son intervalos por combinación sin corrección por las múltiples comparaciones realizadas. No son una prueba global de ventaja; las celdas favorables requieren validación confirmatoria y control de selección.

## Lectura y próximos pasos

- Los resúmenes no ponderados son positivos en validation y reserved validation, pero hay variación entre folds, celdas sin calibración/operaciones y gran cantidad de intervalos que cruzan cero.
- No seleccionar expertos, horizontes ni umbrales a partir de estos resultados sin una regla de selección predefinida y una evaluación independiente.
- Revisar por qué las cuatro combinaciones no se calibraron y documentar una política explícita para modelos sin calibrador y para expertos que no operan; no rebajar silenciosamente los mínimos.
- Mantener el test final 2025 sin ejecutar hasta confirmación explícita.

