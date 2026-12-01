# Módulo 13 — División de datos y protocolo de validación (NUEVO en v2)

Este documento sustituye la propuesta "60/20/20 por moneda" de v1. Define **cómo se divide** el historial, cómo se evita la fuga de información cuando existe replay de episodios y cómo se simula el uso real.

---

## 1. El problema que comparten las dos opciones evaluadas

| Opción | Debilidad |
|---|---|
| **A. Dividir por monedas** (unas para entrenar, otras para test) | Las monedas **comparten el mismo calendario**: si A entrena en 2022 y B se prueba en 2022, ambas vivieron la misma caída del mercado y el test queda optimista. Además, aunque los escenarios estén normalizados, las monedas del entrenamiento y del test siguen siendo parecidas entre sí |
| **B. Dividir por tiempo dentro de cada moneda** (p. ej. 80/20) | Con cortes distintos por moneda, el test de una cae en fechas que otra ya usó para entrenar. Además da un solo 20 % final (un solo régimen) y pierde datos por los márgenes del replay |

**Decisión v2:** combinar ambas ideas de forma ortogonal: **cortes por fechas globales** (iguales para todas las monedas) **+ monedas reservadas** que nunca se entrenan.

---

## 2. Protocolo

### 2.1 Cortes por fechas globales y walk-forward

Las mismas fechas de corte para todo el universo. Entrenamiento **expansivo** y varios pliegues, para evaluar en regímenes distintos y no en un único 20 %:

| Pliegue | Entrenamiento | Validación |
|---|---|---|
| F1 | 2018 → 2020 | 2021 |
| F2 | 2018 → 2021 | 2022 |
| F3 | 2018 → 2022 | 2023 |
| F4 | 2018 → 2023 | 2024 |
| **Test final** | 2018 → 2024 | **2025** (se usa **una sola vez**, al final) |

(Fechas tentativas; cada moneda entra desde su fecha de listado. Hay que verificar que los periodos de validación cubran regímenes distintos — alcista, bajista, lateral — con la propia serie de BTC antes de fijarlos.)

### 2.2 Monedas reservadas

- Unas **5 de 25**, elegidas **al azar estratificado** (capitalización y antigüedad) **antes de ver cualquier resultado**.
- **Nunca** entran al entrenamiento de ningún componente (encoder, clustering, expertos, orquestador).
- Sirven para medir generalización a monedas nuevas, requisito del producto porque el usuario elegirá sus propias monedas (módulo 14).

### 2.3 Matriz de pruebas

| | Periodo de entrenamiento | Periodo futuro |
|---|---|---|
| **Monedas vistas** | Ajuste del modelo | **Prueba temporal** |
| **Monedas reservadas** | **Prueba de monedas nuevas** | **Prueba más limpia** (monedas nuevas y futuro) |

La caída de rendimiento entre las celdas indica cuánto depende el sistema de la moneda y cuánto del periodo.

---

## 3. El margen del replay = purga

Un episodio de entrenamiento solo es válido si **todo su replay termina antes del corte**. Por tanto:

- Se **eliminan** del entrenamiento los episodios cuya ventana de resultado cruza el corte.
- Margen necesario = horizonte máximo + espera máxima del plan. Con horizonte 90 d, ≈ 90 días; con 30 d, ≈ 30 días.
- Costo relativo: con 3 años de entrenamiento (≈ 1 100 días) y margen de 90 días se pierde ≈ 8 %; con 6 años (≈ 2 200 días), ≈ 4 %. Con 30 d es ≈ 1–3 %.
- Se añade un **embargo** pequeño entre entrenamiento y validación para limitar autocorrelación residual.
- Los episodios de **validación/test sí pueden mirar atrás** al periodo de entrenamiento (es información pasada y disponible en la vida real).
- **El motor de escenarios** (encoder, clustering, biblioteca) se ajusta **solo con datos de entrenamiento** del pliegue.

---

## 4. Calendario anidado: expertos → orquestador

El orquestador no puede entrenarse con salidas de expertos que ya vieron esos datos (serían demasiado buenas). Esquema anidado (fechas tentativas):

| Etapa | Periodo | Qué se hace |
|---|---|---|
| 1 | 2018–2019 | Entrenamiento inicial de expertos |
| 2 | 2020–2022 | Cada año, los expertos se reentrenan solo con años anteriores; sus **salidas fuera de muestra (OOF)** forman el material del orquestador |
| 3 | 2023 | Validación del orquestador: umbrales de abstención, tamaño, ajustes |
| 4 | 2024 | Prueba intermedia del sistema completo |
| 5 | 2025 | **Test final** (una sola vez) + monedas reservadas |

Contrapartida: el orquestador entrena con menos años (3 en este esquema). Si resultara insuficiente, se acorta la etapa 1 o se usan bloques de 6 meses.

---

## 5. Modo prueba vs modo uso real

| Modo | Qué se evalúa |
|---|---|
| **Prueba** | **Todos** los episodios del periodo de test, ya resueltos (se conoce lo que pasó después) |
| **Uso real** | Solo el **último episodio abierto**, sin etiqueta: el sistema emite su plan y marcadores y los días siguientes irán llegando |

Para simular el uso real se reserva un **ensayo en vivo**: el último tramo (p. ej. los últimos 90 días del test final) se corre **día a día**, viendo solo datos hasta ese día, actualizando y decidiendo como lo haría en producción. Es la prueba más cercana a la práctica y solo se ejecuta cuando el diseño ya está congelado.

---

## 6. Estadística con calendario compartido

- Las monedas se mueven en bloque: las 25 monedas **no son 25 muestras independientes**. Los intervalos de confianza se calculan con **bootstrap por bloques de fecha** (remuestreando semanas/meses para todas las monedas a la vez).
- Se reporta el **tamaño de muestra efectivo** (episodios independientes por horizonte y por pliegue).
- Resultados siempre **por pliegue y por régimen**, no solo el promedio.

Episodios independientes aproximados por moneda (no solapados): 7 d ≈ 310, 14 d ≈ 155, 30 d ≈ 73, 90 d ≈ 24 sobre ~2 200 velas; en un año de test: 7 d ≈ 52, 14 d ≈ 26, 30 d ≈ 12, 90 d ≈ 4. El horizonte de 90 d queda como **línea exploratoria**.

---

## 7. Controles contra la contaminación

1. **Tests automáticos de look-ahead:** ninguna feature, pivote ni estructura usa datos posteriores a *t* (pivotes con su retraso de confirmación).
2. **Prueba de etiquetas barajadas** y de series sintéticas: no debe aparecer ventaja.
3. **Prueba de desplazamiento temporal** de las etiquetas: el rendimiento debe caer al romper la alineación.
4. Los **scalers, clusters y encoders** se guardan con su pliegue y no se reutilizan en otro.
5. Las **monedas reservadas** se registran en un archivo versionado antes de empezar y se verifica que no aparezcan en ningún entrenamiento.
6. El **test final** se ejecuta una sola vez; cualquier cambio posterior invalida ese test y exige uno nuevo.

---

## 8. Resumen de decisiones

- Fechas globales + walk-forward + monedas reservadas (no 80/20 por moneda, no solo por monedas).
- Purga igual al margen del replay; embargo pequeño.
- Calendario anidado para entrenar el orquestador con salidas fuera de muestra.
- Ensayo en vivo final como simulación del uso real.
- Estadística por bloques de fecha, por pliegue y por régimen.

## Estado de implementación

`src/validation/splits.py` fija folds globales expansivos F1–F4 (validación 2021–2024), aparta los activos del manifiesto V2, purga episodios por su fecha real de resolución y aplica un embargo configurable de 7 días. También separa un bloque cronológico de calibración, pondera episodios solapados por exposición inversa y calcula intervalos bootstrap remuestreando bloques de calendario compartidos.

`scripts/train_specialist_models_v2.py` genera predicciones OOF de los expertos V2 a partir de resultados del replay; el test final 2025 queda fuera de la ejecución predeterminada. Su uso requiere `--final-test`, `--confirm-final-test` y `--model-id`; `FinalTestGuard` persiste el consumo una sola vez. Las fechas son la primera versión operativa del protocolo y deben congelarse antes de revisar resultados OOF; si se cambian después de consultar el test final, se requiere otro periodo final.

El protocolo todavía no crea el orquestador del módulo 06 ni prueba un ensayo en vivo. El entrenamiento de representación y escenarios admite ahora rutas/artifactos por pliegue, pero cada pliegue debe entrenarse por separado antes de generar sus embeddings y bibliotecas.
