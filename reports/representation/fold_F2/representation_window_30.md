# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 30 velas diarias
- **Horizontes asociados:** 7d
- **Historial mínimo requerido:** 230 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 15,970
- **Ventanas de validación:** 8,586
- **Ventanas de prueba temporal:** 24,798
- **Ventanas de activos no vistos (reserva):** 11,043

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 15,970 | 0.13346 |
| **Validación temporal** | 8,586 | 0.13112 |
| **Prueba temporal (OOS)** | 24,798 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 11,043 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 24
- **Precisión de azar teórico:** 4.17%
- **Exactitud del clasificador en train temporal:** 9.83%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2022-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **DOGEUSDT** | 2020-10-15 | 0.9404 | 0.0596 |
| **DOGEUSDT** | 2020-10-16 | 0.9368 | 0.0632 |
| **DOGEUSDT** | 2020-10-17 | 0.9341 | 0.0659 |
| **DOGEUSDT** | 2020-10-14 | 0.9319 | 0.0681 |
| **DOGEUSDT** | 2020-10-18 | 0.9299 | 0.0701 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*