# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Ventanas analizadas:** 59,497 observaciones multiactivo (30 criptoactivos)
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.4896** (BAJA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +0.08%, Prob(Ret > 0) = 47.7%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -24.18
- **Umbral de distancia al centroide:** 5.9866
- **Total de ventanas fuera de distribución (OOD):** 1,933 (3.25% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.25% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | p-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Retroceso moderado y acumulación lateral | 18.3% | 156 | +5.86% | 61.3% | 0.0116 | **Aprobado (OOS)** |
| **01** | Tendencia alcista establecida y expansión de precio | 23.6% | 216 | -0.33% | 42.1% | 0.1531 | No significativo |
| **02** | Tendencia bajista acelerada / capitulación estructural | 5.0% | 56 | -5.06% | 38.3% | 0.0018 | **Aprobado (OOS)** |
| **03** | Compresión extrema de volatilidad y consolidación estrecha | 31.2% | 240 | +1.41% | 55.1% | 0.0051 | **Aprobado (OOS)** |
| **04** | Agotamiento alcista y divergencia correctiva | 14.2% | 169 | -6.80% | 33.4% | 0.0000 | **Aprobado (OOS)** |
| **05** | Régimen de alta volatilidad con dispersión amplia | 4.5% | 38 | -3.67% | 42.2% | 0.0650 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 25.5 velas
- **Episodios independientes totales:** 288 (separación mínima de 90 días)
- **Activos donde más frecuenta:** EOSUSDT (540), ETCUSDT (519), ADAUSDT (493), POLYGON_USDT (487), VETUSDT (477)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 286 | +2.08% | -0.03% | -11.01% | +16.56% | 49.7% |
| **14d (2 semanas)** | 282 | +5.86% | +3.88% | -15.80% | +31.75% | 61.3% |
| **30d (1 mes)** | 266 | +11.82% | +9.21% | -17.61% | +42.52% | 66.5% |
| **90d (3 meses)** | 262 | +13.38% | +12.44% | -39.56% | +69.28% | 62.2% |

### Escenario 01: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 19.9 velas
- **Episodios independientes totales:** 383 (separación mínima de 90 días)
- **Activos donde más frecuenta:** TRXUSDT (904), BNBUSDT (677), NEOUSDT (671), ETCUSDT (670), BTCUSDT (666)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 381 | -0.91% | -0.22% | -15.62% | +15.83% | 48.8% |
| **14d (2 semanas)** | 380 | -0.33% | -2.34% | -19.00% | +21.63% | 42.1% |
| **30d (1 mes)** | 380 | -6.23% | -8.55% | -37.52% | +32.03% | 36.1% |
| **90d (3 meses)** | 374 | -12.21% | -15.79% | -70.09% | +42.68% | 32.1% |

### Escenario 02: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 14.9 velas
- **Episodios independientes totales:** 149 (separación mínima de 90 días)
- **Activos donde más frecuenta:** FTTUSDT (154), VETUSDT (152), LINKUSDT (147), ALGOUSDT (143), ADAUSDT (138)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 149 | -1.04% | -1.48% | -16.25% | +16.07% | 45.0% |
| **14d (2 semanas)** | 149 | -5.06% | -6.05% | -25.59% | +14.99% | 38.3% |
| **30d (1 mes)** | 149 | -5.95% | -7.31% | -35.67% | +27.43% | 36.9% |
| **90d (3 meses)** | 138 | +8.46% | +0.90% | -35.35% | +54.83% | 50.0% |

### Escenario 03: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 25.2 velas
- **Episodios independientes totales:** 376 (separación mínima de 90 días)
- **Activos donde más frecuenta:** BTCUSDT (993), BNBUSDT (919), XRPUSDT (880), LTCUSDT (833), NEOUSDT (780)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 374 | +1.19% | +0.93% | -11.14% | +13.06% | 53.2% |
| **14d (2 semanas)** | 372 | +1.41% | +1.76% | -18.36% | +21.00% | 55.1% |
| **30d (1 mes)** | 370 | +3.54% | +0.62% | -27.59% | +41.17% | 51.4% |
| **90d (3 meses)** | 354 | +3.88% | -3.29% | -47.95% | +61.74% | 47.7% |

### Escenario 04: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 18.2 velas
- **Episodios independientes totales:** 311 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ETHUSDT (449), NEOUSDT (436), VETUSDT (426), LTCUSDT (425), ADAUSDT (404)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 311 | -3.14% | -2.81% | -19.71% | +11.48% | 40.5% |
| **14d (2 semanas)** | 311 | -6.80% | -6.62% | -33.47% | +15.88% | 33.4% |
| **30d (1 mes)** | 310 | -6.75% | -5.96% | -42.62% | +21.77% | 36.5% |
| **90d (3 meses)** | 308 | -7.14% | -16.05% | -65.65% | +54.00% | 38.6% |

### Escenario 05: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 13.5 velas
- **Episodios independientes totales:** 102 (separación mínima de 90 días)
- **Activos donde más frecuenta:** SOLUSDT (169), ADAUSDT (160), POLYGON_USDT (156), ALGOUSDT (144), BNBUSDT (137)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 102 | -2.54% | -2.21% | -21.13% | +17.21% | 39.2% |
| **14d (2 semanas)** | 102 | -3.67% | -2.60% | -26.27% | +21.99% | 42.2% |
| **30d (1 mes)** | 102 | -3.89% | -0.22% | -37.31% | +27.19% | 49.0% |
| **90d (3 meses)** | 101 | -10.11% | -13.32% | -66.40% | +47.76% | 32.7% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2025-11-02** (Escenario: *Compresión extrema de volatilidad y consolidación estrecha*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **TRXUSDT** | 2024-08-18 | 0.9196 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +14.13% |
| #2 | **XRPUSDT** | 2025-11-01 | 0.9138 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | -11.32% |
| #3 | **TRXUSDT** | 2025-11-03 | 0.9099 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +3.66% |
| #4 | **TRXUSDT** | 2023-08-18 | 0.9071 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +4.17% |
| #5 | **BTCUSDT** | 2022-11-30 | 0.8994 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +3.66% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 64.3 segundos.*