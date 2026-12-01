# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 60 velas diarias
- **Horizontes asociados:** 14d, 30d
- **Historial mínimo requerido:** 260 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 15,272
- **Ventanas de validación:** 8,564
- **Ventanas de prueba temporal:** 24,768
- **Ventanas de activos no vistos (reserva):** 10,893

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 15,272 | 0.15759 |
| **Validación temporal** | 8,564 | 0.16367 |
| **Prueba temporal (OOS)** | 24,768 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 10,893 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 23
- **Precisión de azar teórico:** 4.35%
- **Exactitud del clasificador en train temporal:** 8.93%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2022-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **DOGEUSDT** | 2020-10-25 | 0.9254 | 0.0746 |
| **DOGEUSDT** | 2020-10-26 | 0.9250 | 0.0750 |
| **DOGEUSDT** | 2020-10-24 | 0.9247 | 0.0753 |
| **DOGEUSDT** | 2020-10-27 | 0.9229 | 0.0771 |
| **DOGEUSDT** | 2020-10-23 | 0.9202 | 0.0798 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*