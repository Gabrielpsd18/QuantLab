# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 60 velas diarias
- **Horizontes asociados:** 14d, 30d
- **Historial mínimo requerido:** 260 días
- **Variables de entrada normalizadas:** 47
- **Dimensión de la representación latente ($z_t$):** 32
- **Activos reservados (manifiesto v2):** AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT
- **Ventanas de entrenamiento:** 8,393
- **Ventanas de validación:** 6,879
- **Ventanas de prueba temporal:** 33,332
- **Ventanas de activos no vistos (reserva):** 10,893

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de reconstrucción (pérdida) |
|---|---|---|
| **Entrenamiento** | 8,393 | 0.16279 |
| **Validación temporal** | 6,879 | 0.27405 |
| **Prueba temporal (OOS)** | 33,332 | Diferida para no consumir el test final |
| **Reserva (activos nunca vistos)** | 10,893 | Diferida para el protocolo de evaluación |

> [!NOTE]
> La validación determina el checkpoint. La reserva (AVAXUSDT, NEARUSDT, ETCUSDT, NEOUSDT, BTCUSDT) y la prueba temporal quedan diferidas para el protocolo de evaluación; sus pérdidas no se usan aquí para selección.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 17
- **Precisión de azar teórico:** 5.88%
- **Exactitud del clasificador en train temporal:** 18.94%
- **Diagnóstico de fuga:** **MINIMAL (PASSED)**

> [!TIP]
> La prueba de identidad es diagnóstica; su resultado no demuestra por sí solo generalización a monedas no observadas.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **XRPUSDT** (2021-12-31)

| Activo vecino | Fecha del escenario | Similitud coseno | Distancia |
|---|---|---|---|
| **XLMUSDT** | 2019-08-10 | 0.9310 | 0.0690 |
| **XLMUSDT** | 2019-08-11 | 0.9273 | 0.0727 |
| **XLMUSDT** | 2019-08-09 | 0.9245 | 0.0755 |
| **XLMUSDT** | 2019-08-12 | 0.9169 | 0.0831 |
| **XLMUSDT** | 2019-08-08 | 0.9168 | 0.0832 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*