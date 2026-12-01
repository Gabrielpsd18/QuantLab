# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 60 velas diarias
- **Horizontes asociados:** 14d, 30d
- **Historial mínimo requerido:** 260 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 32,118
- **Ventanas de validación:** 8,376
- **Ventanas de prueba temporal:** 8,110
- **Ventanas de activos no vistos (reserva):** 10,893

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 32,118 | 0.13364 |
| **Validación temporal** | 8,376 | 0.13994 |
| **Prueba temporal (OOS)** | 8,110 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 10,893 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 25
- **Precisión de azar teórico:** 4.00%
- **Exactitud del clasificador en train temporal:** 7.67%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2024-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **XRPUSDT** | 2020-12-23 | 0.8790 | 0.1210 |
| **XRPUSDT** | 2020-12-24 | 0.8639 | 0.1361 |
| **XRPUSDT** | 2020-12-22 | 0.8572 | 0.1428 |
| **BCHUSDT** | 2023-08-01 | 0.8561 | 0.1439 |
| **XRPUSDT** | 2020-12-25 | 0.8533 | 0.1467 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*