# QuantLab ML — Informe del motor de representación del mercado (Fase 3)

> Evaluación de la compresión temporal (autoencoder CNN1D/TCN), generalización entre activos y prueba de fuga de identidad.

## 1. Parámetros del modelo y espacio latente

- **Longitud de la ventana temporal:** 60 velas diarias (sesiones)
- **Variables normalizadas de entrada:** 47
- **Dimensión del embedding latente ($z_t$):** 32
- **Ventanas de entrenamiento:** 25,603
- **Ventanas de validación:** 13,870
- **Ventanas de prueba temporal:** 13,674
- **Ventanas de reserva de activos no vistos:** 6,350

---

## 2. Métricas de reconstrucción (pérdida Smooth L1)

| Conjunto | Ventanas | Error de Reconstrucción (Loss) |
|---|---|---|
| **Entrenamiento** | 25,603 | 0.15341 |
| **Validación Temporal** | 13,870 | 0.15224 |
| **Prueba temporal (fuera de muestra)** | 13,674 | 0.17126 |
| **Reserva (activos nunca vistos)** | 6,350 | 0.16174 |

> [!NOTE]
> El error de reconstrucción similar entre el conjunto de validación y los activos de reserva (SOL, AVAX, NEAR, SHIB) es consistente con la generalización del autoencoder a activos no vistos.

---

## 3. Prueba de fuga de identidad del activo

- **Número de activos evaluados:** 26
- **Precisión de azar teórico:** 3.85%
- **Precisión del clasificador sobre $z_t$:** 11.35%
- **Diagnóstico de fuga:** **MÍNIMA (APROBADO)**

> [!TIP]
> El espacio latente $z_t$ captura la forma matemática de la estructura (tendencias, compresiones y volatilidad) sin memorizar qué activo la originó, lo que respalda la generalización entre activos.

---

## 4. Ejemplos de vecinos más cercanos en el espacio latente

Consulta de referencia: **BTCUSDT** (2025-09-22)

| Activo Vecino | Fecha del Escenario | Similitud Coseno | Distancia |
|---|---|---|---|
| **BTCUSDT** | 2025-09-23 | 0.9983 | 0.0017 |
| **BTCUSDT** | 2025-09-21 | 0.9966 | 0.0034 |
| **BTCUSDT** | 2025-09-20 | 0.9936 | 0.0064 |
| **BTCUSDT** | 2025-09-24 | 0.9924 | 0.0076 |
| **BTCUSDT** | 2025-09-19 | 0.9869 | 0.0131 |

---
*Informe generado automáticamente por el motor de representación de QuantLab ML.*