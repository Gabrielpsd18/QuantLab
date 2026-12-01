# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 60 velas diarias
- **Horizontes asociados:** 14d, 30d
- **Historial mínimo requerido:** 260 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 23,836
- **Ventanas de validación:** 8,282
- **Ventanas de prueba temporal:** 16,486
- **Ventanas de activos no vistos (reserva):** 10,893

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 23,836 | 0.14665 |
| **Validación temporal** | 8,282 | 0.14103 |
| **Prueba temporal (OOS)** | 16,486 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 10,893 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 24
- **Precisión de azar teórico:** 4.17%
- **Exactitud del clasificador en train temporal:** 14.00%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2023-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **DOGEUSDT** | 2020-06-26 | 0.9180 | 0.0820 |
| **DOGEUSDT** | 2020-06-25 | 0.9124 | 0.0876 |
| **DOGEUSDT** | 2020-06-27 | 0.9115 | 0.0885 |
| **DOGEUSDT** | 2020-06-28 | 0.9111 | 0.0889 |
| **DOGEUSDT** | 2020-06-24 | 0.9084 | 0.0916 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*