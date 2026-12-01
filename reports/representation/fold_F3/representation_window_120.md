# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 120 velas diarias
- **Horizontes asociados:** 90d
- **Historial mínimo requerido:** 320 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 22,396
- **Ventanas de validación:** 8,222
- **Ventanas de prueba temporal:** 16,486
- **Ventanas de activos no vistos (reserva):** 10,593

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 22,396 | 0.17563 |
| **Validación temporal** | 8,222 | 0.19637 |
| **Prueba temporal (OOS)** | 16,486 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 10,593 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 24
- **Precisión de azar teórico:** 4.17%
- **Exactitud del clasificador en train temporal:** 14.70%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2023-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **XRPUSDT** | 2020-10-29 | 0.8302 | 0.1698 |
| **XRPUSDT** | 2020-10-31 | 0.8250 | 0.1750 |
| **XRPUSDT** | 2020-10-28 | 0.8229 | 0.1771 |
| **XRPUSDT** | 2020-10-30 | 0.8208 | 0.1792 |
| **XRPUSDT** | 2020-10-27 | 0.8207 | 0.1793 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*