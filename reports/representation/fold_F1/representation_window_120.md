# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 120 velas diarias
- **Horizontes asociados:** 90d
- **Historial mínimo requerido:** 320 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 7,422
- **Ventanas de validación:** 6,470
- **Ventanas de prueba temporal:** 33,212
- **Ventanas de activos no vistos (reserva):** 10,593

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 7,422 | 0.19132 |
| **Validación temporal** | 6,470 | 0.41530 |
| **Prueba temporal (OOS)** | 33,212 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 10,593 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 16
- **Precisión de azar teórico:** 6.25%
- **Exactitud del clasificador en train temporal:** 25.10%
- **Diagnóstico de fuga:** **MODERATE (WARNING)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2021-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **POLYGON_USDT** | 2020-09-26 | 0.8364 | 0.1636 |
| **POLYGON_USDT** | 2020-09-27 | 0.8320 | 0.1680 |
| **POLYGON_USDT** | 2020-09-25 | 0.8305 | 0.1695 |
| **POLYGON_USDT** | 2020-09-24 | 0.8272 | 0.1728 |
| **POLYGON_USDT** | 2020-09-28 | 0.8270 | 0.1730 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*