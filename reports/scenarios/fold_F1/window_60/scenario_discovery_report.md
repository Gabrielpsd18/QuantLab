# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 60 velas
- **Ventanas analizadas:** 59,497 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.7041** (ALTA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +4.60%, Prob(Ret > 0) = 54.1%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -24.03
- **Umbral de distancia al centroide:** 5.7670
- **Total de ventanas fuera de distribución (OOD):** 3,798 (10.46% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 10.46% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Agotamiento alcista y divergencia correctiva | 18.9% | 28 | +4.42% | 65.0% | 0.0003 | No significativo |
| **01** | Tendencia alcista establecida y expansión de precio | 30.4% | 59 | -12.29% | 25.9% | 0.1268 | No significativo |
| **02** | Tendencia alcista establecida y expansión de precio | 5.7% | 24 | +6.77% | 80.0% | 0.0193 | No significativo |
| **03** | Compresión extrema de volatilidad y consolidación estrecha | 18.5% | 26 | +8.40% | 50.0% | 0.0600 | No significativo |
| **04** | Régimen de alta volatilidad con dispersión amplia | 6.6% | 34 | +6.45% | 65.2% | 0.1268 | No significativo |
| **05** | Compresión extrema de volatilidad y consolidación estrecha | 15.9% | 45 | -1.89% | 56.2% | 0.0532 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 28.8 velas
- **Episodios independientes totales:** 40 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (245), EOSUSDT (187), ETHUSDT (186), XRPUSDT (178), XLMUSDT (166)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 40 | +2.48% | +1.97% | -9.08% | +16.30% | 62.5% |
| **14d (2 semanas)** | 40 | +4.42% | +4.65% | -15.15% | +20.52% | 65.0% |
| **30d (1 mes)** | 39 | +12.16% | +8.43% | -22.42% | +43.60% | 64.1% |
| **90d (3 meses)** | 32 | -3.76% | -16.60% | -47.91% | +60.59% | 31.2% |

### Escenario 01: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 26.1 velas
- **Episodios independientes totales:** 63 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (283), BNBUSDT (278), ADAUSDT (268), VETUSDT (233), EOSUSDT (220)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 55 | -3.81% | -4.94% | -20.21% | +23.10% | 41.8% |
| **14d (2 semanas)** | 54 | -12.29% | -11.32% | -42.38% | +20.75% | 25.9% |
| **30d (1 mes)** | 48 | -26.40% | -26.84% | -83.94% | +11.64% | 20.8% |
| **90d (3 meses)** | 47 | -11.89% | -15.61% | -61.99% | +31.47% | 38.3% |

### Escenario 02: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 22.8 velas
- **Episodios independientes totales:** 20 (separación mínima de 90 días)
- **Activos donde más frecuenta:** BNBUSDT (61), POLYGON_USDT (46), ADAUSDT (38), EOSUSDT (34), LTCUSDT (33)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 20 | +4.20% | +4.66% | -4.64% | +11.37% | 75.0% |
| **14d (2 semanas)** | 20 | +6.77% | +4.70% | -2.33% | +17.37% | 80.0% |
| **30d (1 mes)** | 20 | +15.02% | +12.19% | -3.27% | +41.34% | 80.0% |
| **90d (3 meses)** | 18 | +62.12% | +44.54% | +16.57% | +132.45% | 94.4% |

### Escenario 03: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 23.5 velas
- **Episodios independientes totales:** 46 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (204), TRXUSDT (199), ETHUSDT (179), ATOMUSDT (144), BNBUSDT (127)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 43 | +5.16% | +0.31% | -9.74% | +26.10% | 51.2% |
| **14d (2 semanas)** | 42 | +8.40% | +1.82% | -9.31% | +44.21% | 50.0% |
| **30d (1 mes)** | 42 | +12.59% | +14.28% | -15.15% | +47.95% | 64.3% |
| **90d (3 meses)** | 35 | +17.67% | +12.36% | -39.79% | +79.92% | 71.4% |

### Escenario 04: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 17.2 velas
- **Episodios independientes totales:** 23 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ALGOUSDT (59), ADAUSDT (52), BNBUSDT (48), ATOMUSDT (47), LINKUSDT (43)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 23 | +5.40% | +6.75% | -4.18% | +18.49% | 60.9% |
| **14d (2 semanas)** | 23 | +6.45% | +4.83% | -5.61% | +20.53% | 65.2% |
| **30d (1 mes)** | 23 | +22.56% | +22.04% | +1.03% | +39.44% | 91.3% |
| **90d (3 meses)** | 21 | +35.95% | +29.14% | -2.15% | +100.50% | 85.7% |

### Escenario 05: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 27.8 velas
- **Episodios independientes totales:** 32 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (159), BNBUSDT (154), ADAUSDT (138), TRXUSDT (101), XRPUSDT (99)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 32 | -2.03% | -1.89% | -15.05% | +10.25% | 46.9% |
| **14d (2 semanas)** | 32 | -1.89% | +0.81% | -17.96% | +13.30% | 56.2% |
| **30d (1 mes)** | 32 | +0.78% | +2.81% | -25.66% | +27.97% | 56.2% |
| **90d (3 meses)** | 20 | -5.47% | -12.71% | -37.16% | +45.82% | 35.0% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2021-12-31** (Escenario: *Compresión extrema de volatilidad y consolidación estrecha*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **LINKUSDT** | 2020-01-03 | 0.9246 | 0 (Agotamiento alcista y divergencia correctiva) | +40.35% |
| #2 | **LTCUSDT** | 2019-08-11 | 0.8991 | 5 (Compresión extrema de volatilidad y consolidación estrecha) | -22.10% |
| #3 | **XLMUSDT** | 2019-08-10 | 0.8908 | 5 (Compresión extrema de volatilidad y consolidación estrecha) | -4.72% |
| #4 | **XRPUSDT** | 2019-12-23 | 0.8874 | 0 (Agotamiento alcista y divergencia correctiva) | +16.31% |
| #5 | **XRPUSDT** | 2020-07-15 | 0.8867 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +20.99% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 30.1 segundos.*