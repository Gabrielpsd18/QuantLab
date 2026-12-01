# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 30 velas
- **Ventanas analizadas:** 60,397 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.8116** (ALTA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +1.96%, Prob(Ret > 0) = 51.2%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -22.58
- **Umbral de distancia al centroide:** 5.4425
- **Total de ventanas fuera de distribución (OOD):** 2,277 (3.64% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.64% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Tendencia alcista establecida y expansión de precio | 14.8% | 68 | -0.42% | 45.8% | 0.9475 | No significativo |
| **01** | Retroceso moderado y acumulación lateral | 28.0% | 77 | -3.45% | 42.0% | 0.4160 | No significativo |
| **02** | Tendencia alcista establecida y expansión de precio | 18.5% | 78 | -1.73% | 42.9% | 0.5131 | No significativo |
| **03** | Régimen de alta volatilidad con dispersión amplia | 9.3% | 13 | -3.47% | 39.2% | 1.0000 | No significativo |
| **04** | Tendencia bajista acelerada / capitulación estructural | 13.2% | 37 | -7.79% | 31.6% | 0.0104 | **Aprobado (OOS)** |
| **05** | Retroceso moderado y acumulación lateral | 12.2% | 58 | +1.53% | 52.3% | 0.0086 | **Aprobado (OOS)** |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 14.1 velas
- **Episodios independientes totales:** 143 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (347), BNBUSDT (311), ETHUSDT (308), TRXUSDT (241), VETUSDT (236)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 143 | +0.29% | -1.37% | -15.76% | +19.07% | 45.5% |
| **14d (2 semanas)** | 142 | -0.42% | -1.88% | -24.84% | +31.97% | 45.8% |
| **30d (1 mes)** | 141 | -7.96% | -12.03% | -60.29% | +47.79% | 35.5% |
| **90d (3 meses)** | 134 | -8.53% | -22.56% | -79.29% | +75.33% | 36.6% |

### Escenario 01: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 15.3 velas
- **Episodios independientes totales:** 164 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (523), TRXUSDT (497), BNBUSDT (448), EOSUSDT (445), LTCUSDT (442)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 150 | -1.01% | -1.46% | -21.73% | +16.74% | 46.0% |
| **14d (2 semanas)** | 150 | -3.45% | -4.00% | -33.07% | +24.80% | 42.0% |
| **30d (1 mes)** | 150 | -0.03% | -0.34% | -44.17% | +38.48% | 49.3% |
| **90d (3 meses)** | 144 | -2.60% | -14.78% | -64.79% | +80.15% | 43.1% |

### Escenario 02: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 12.7 velas
- **Episodios independientes totales:** 176 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (300), EOSUSDT (290), TRXUSDT (286), XRPUSDT (285), BNBUSDT (272)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 176 | -2.54% | -0.87% | -21.47% | +15.62% | 47.2% |
| **14d (2 semanas)** | 175 | -1.73% | -3.25% | -26.12% | +25.21% | 42.9% |
| **30d (1 mes)** | 174 | -0.82% | -2.73% | -39.03% | +39.72% | 45.4% |
| **90d (3 meses)** | 159 | -10.36% | -15.75% | -87.10% | +70.14% | 39.6% |

### Escenario 03: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 10.3 velas
- **Episodios independientes totales:** 97 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (189), POLYGON_USDT (169), ADAUSDT (167), ATOMUSDT (150), ALGOUSDT (148)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 97 | -2.39% | -2.05% | -23.70% | +14.91% | 38.1% |
| **14d (2 semanas)** | 97 | -3.47% | -4.20% | -35.38% | +21.36% | 39.2% |
| **30d (1 mes)** | 97 | -4.08% | -10.72% | -49.50% | +38.86% | 41.2% |
| **90d (3 meses)** | 94 | -4.08% | -8.50% | -74.04% | +61.32% | 45.7% |

### Escenario 04: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 11.6 velas
- **Episodios independientes totales:** 133 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (204), LTCUSDT (174), XLMUSDT (170), XRPUSDT (161), LINKUSDT (155)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 133 | -5.09% | -5.09% | -17.71% | +7.34% | 28.6% |
| **14d (2 semanas)** | 133 | -7.79% | -8.57% | -29.24% | +15.29% | 31.6% |
| **30d (1 mes)** | 127 | -5.93% | -10.05% | -34.46% | +33.43% | 37.8% |
| **90d (3 meses)** | 119 | -0.82% | +1.05% | -58.15% | +60.86% | 51.3% |

### Escenario 05: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 8.8 velas
- **Episodios independientes totales:** 149 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (206), ETHUSDT (206), EOSUSDT (198), ADAUSDT (189), VETUSDT (185)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 149 | -0.05% | +1.38% | -17.15% | +16.29% | 56.4% |
| **14d (2 semanas)** | 149 | +1.53% | +1.41% | -18.90% | +24.89% | 52.3% |
| **30d (1 mes)** | 129 | +5.57% | +5.66% | -32.01% | +48.80% | 61.2% |
| **90d (3 meses)** | 127 | +13.69% | +7.92% | -47.09% | +71.93% | 54.3% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2023-12-31** (Escenario: *Tendencia alcista establecida y expansión de precio*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **BNBUSDT** | 2020-08-27 | 0.9332 | 0 (Tendencia alcista establecida y expansión de precio) | +6.03% |
| #2 | **DOGEUSDT** | 2020-05-26 | 0.9061 | 0 (Tendencia alcista establecida y expansión de precio) | +3.20% |
| #3 | **BCHUSDT** | 2020-11-19 | 0.8979 | 1 (Retroceso moderado y acumulación lateral) | +17.23% |
| #4 | **XRPUSDT** | 2020-08-28 | 0.8889 | 0 (Tendencia alcista establecida y expansión de precio) | -11.38% |
| #5 | **XLMUSDT** | 2020-08-12 | 0.8874 | 0 (Tendencia alcista establecida y expansión de precio) | -3.44% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 60.3 segundos.*