# Módulo 06 V2 — resultados del primer incremento A/C

## Alcance

Este incremento implementa la matriz interpretable de competencia (capa A) y una
función conservadora de arbitraje/abstención (capa C). No incluye el gating
neuronal (capa B), una integración con el Forecast Engine ni una simulación de
cartera. La salida de evaluación es descriptiva y no representa rendimiento
operable del sistema completo.

La matriz usa exclusivamente predicciones OOF `validation` de folds anteriores
al fold objetivo, escenarios de la partición `train` de ese fold y activos no
reservados. Se conservan episodios operados, resueltos e independientes
(resultados no solapados). La admisión de una celda requiere al menos 30
episodios independientes en la celda y en ambos conjuntos de comparación, al
menos seis bloques temporales de 30 días para cada estimación/comparación,
intervalo bootstrap de la celda con límite inferior positivo y ventaja frente
a los dos baselines con corrección FDR (q ≤ 0,05). El constructor valida los
cortes temporales y rechaza fechas OOF del test final 2025.

## Resultados reproducidos

La ejecución de `python scripts\build_v2_meta_model.py --overwrite` regeneró
las matrices y el resumen sin cambiar los conteos previamente observados:

| Fold objetivo | Folds OOF de entrenamiento | Celdas | No factibles | Desconocidas | Factibles |
|---|---|---:|---:|---:|---:|
| F3 | F1–F2 | 118 | 83 | 35 | 0 |
| F4 | F1–F3 | 120 | 97 | 23 | 0 |

La evaluación de F3/F4 incluye las particiones `validation` y
`reserved_validation` del fold objetivo. En ninguna aparece una predicción
asociada a una celda factible. En las filas de resultados operados e
independientes, los casos se clasifican como no factibles, desconocidos, OOD o
sin escenario; no hay una población de decisiones admisibles con la cual medir
el rendimiento del arbitraje.

Por tanto, con las matrices actuales, la regla C debe abstenerse: no hay
evidencia para seleccionar expertos. Esto es un resultado conservador, no una
razón para reducir los mínimos o relajar los criterios estadísticos. La
abstención de C está probada con casos sintéticos, pero no se presenta como una
simulación completa de decisiones de cartera.

## Cobertura de unión OOF–escenarios

| Fold objetivo | OOF train | Escenario train | Sin escenario train | OOF evaluación | Escenario evaluación | Sin escenario evaluación |
|---|---:|---:|---:|---:|---:|---:|
| F3 | 194.696 | 189.303 | 5.393 | 139.816 | 139.010 | 806 |
| F4 | 309.146 | 302.947 | 6.199 | 131.362 | 131.362 | 0 |

Los registros sin escenario no se asignan a una celda de competencia. La tabla
de detalle por partición y estado está en
[`meta_model_v2_competence.csv`](./meta_model_v2_competence.csv); las matrices
por celda están en `experiments/meta_model/v2_competence/`.

## Estado y siguientes criterios

- **A:** incremento inicial implementado; los resultados actuales no acreditan
  celdas factibles.
- **C:** regla fail-closed probada para OOD, escenarios ausentes, falta de
  celda factible, falta de calibración, probabilidad bajo equilibrio y
  conflictos de dirección; aún no está integrada a un sistema de pronóstico.
- **B:** gating neuronal pendiente.
- No se ha ejecutado ni consumido el test final 2025.

Antes de considerar el módulo operativo se requiere revisar los datos y la
potencia estadística de las celdas sin cambiar umbrales de forma oportunista,
completar B si procede, integrar A/C con salidas de expertos y Forecast Engine,
y evaluar el sistema completo mediante un protocolo de cartera y baselines
predefinidos.
