# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 120 velas diarias
- **Horizontes asociados:** 90d
- **Historial mínimo requerido:** 320 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 13,892
- **Ventanas de validación:** 8,504
- **Ventanas de prueba temporal:** 24,708
- **Ventanas de activos no vistos (reserva):** 10,593

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 13,892 | 0.18946 |
| **Validación temporal** | 8,504 | 0.24204 |
| **Prueba temporal (OOS)** | 24,708 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 10,593 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 23
- **Precisión de azar teórico:** 4.35%
- **Exactitud del clasificador en train temporal:** 10.65%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2022-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **BCHUSDT** | 2020-12-19 | 0.8270 | 0.1730 |
| **BCHUSDT** | 2020-12-18 | 0.8230 | 0.1770 |
| **EOSUSDT** | 2020-10-08 | 0.8197 | 0.1803 |
| **EOSUSDT** | 2020-10-06 | 0.8185 | 0.1815 |
| **BCHUSDT** | 2020-12-16 | 0.8181 | 0.1819 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*