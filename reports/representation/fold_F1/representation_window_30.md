# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 30 velas diarias
- **Horizontes asociados:** 7d
- **Historial mínimo requerido:** 230 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 8,903
- **Ventanas de validación:** 7,067
- **Ventanas de prueba temporal:** 33,384
- **Ventanas de activos no vistos (reserva):** 11,043

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 8,903 | 0.13858 |
| **Validación temporal** | 7,067 | 0.20920 |
| **Prueba temporal (OOS)** | 33,384 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 11,043 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 17
- **Precisión de azar teórico:** 5.88%
- **Exactitud del clasificador en train temporal:** 15.09%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2021-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **LTCUSDT** | 2019-08-10 | 0.9476 | 0.0524 |
| **BNBUSDT** | 2018-09-09 | 0.9439 | 0.0561 |
| **LTCUSDT** | 2019-08-09 | 0.9402 | 0.0598 |
| **LTCUSDT** | 2019-08-11 | 0.9394 | 0.0606 |
| **BNBUSDT** | 2018-09-08 | 0.9355 | 0.0645 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*