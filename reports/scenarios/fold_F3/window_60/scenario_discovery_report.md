# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 60 velas
- **Ventanas analizadas:** 59,497 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.6230** (MODERADA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +1.96%, Prob(Ret > 0) = 51.2%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -23.70
- **Umbral de distancia al centroide:** 5.7196
- **Total de ventanas fuera de distribución (OOD):** 2,679 (3.75% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.75% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Régimen de alta volatilidad con dispersión amplia | 21.1% | 58 | -11.54% | 30.0% | 0.0025 | **Aprobado (OOS)** |
| **01** | Compresión extrema de volatilidad y consolidación estrecha | 29.0% | 63 | +0.59% | 48.9% | 0.2874 | No significativo |
| **02** | Tendencia bajista acelerada / capitulación estructural | 9.0% | 33 | -1.72% | 42.9% | 0.1654 | No significativo |
| **03** | Retroceso moderado y acumulación lateral | 16.1% | 47 | +5.31% | 60.0% | 0.0007 | **Aprobado (OOS)** |
| **04** | Tendencia bajista acelerada / capitulación estructural | 6.5% | 2 | -7.45% | 36.6% | 1.0000 | No significativo |
| **05** | Tendencia alcista establecida y expansión de precio | 14.2% | 56 | -0.81% | 47.0% | 0.6833 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 19.7 velas
- **Episodios independientes totales:** 130 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (430), BNBUSDT (371), ETHUSDT (360), VETUSDT (358), ADAUSDT (337)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 130 | -5.74% | -6.15% | -24.27% | +13.73% | 36.2% |
| **14d (2 semanas)** | 130 | -11.54% | -11.71% | -42.03% | +14.00% | 30.0% |
| **30d (1 mes)** | 129 | -11.03% | -11.69% | -57.05% | +31.49% | 34.9% |
| **90d (3 meses)** | 123 | -8.43% | -18.58% | -70.94% | +51.02% | 33.3% |

### Escenario 01: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 23.8 velas
- **Episodios independientes totales:** 137 (separación mínima de 90 días)
- **Activos donde más frecuenta:** TRXUSDT (618), XRPUSDT (530), BNBUSDT (499), ETHUSDT (453), XLMUSDT (431)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 137 | +0.72% | -0.29% | -16.32% | +19.89% | 48.2% |
| **14d (2 semanas)** | 133 | +0.59% | -0.56% | -24.58% | +27.75% | 48.9% |
| **30d (1 mes)** | 132 | +1.84% | -0.67% | -34.67% | +41.42% | 48.5% |
| **90d (3 meses)** | 117 | -5.32% | -17.70% | -69.08% | +96.02% | 35.9% |

### Escenario 02: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 12.5 velas
- **Episodios independientes totales:** 122 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XLMUSDT (141), VETUSDT (134), EOSUSDT (129), XRPUSDT (123), LTCUSDT (122)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 119 | -1.64% | -1.30% | -12.83% | +9.49% | 39.5% |
| **14d (2 semanas)** | 119 | -1.72% | -3.17% | -19.66% | +15.50% | 42.9% |
| **30d (1 mes)** | 119 | -6.78% | -11.30% | -37.82% | +29.18% | 37.0% |
| **90d (3 meses)** | 109 | +1.65% | +0.89% | -46.06% | +64.52% | 52.3% |

### Escenario 03: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 24.4 velas
- **Episodios independientes totales:** 119 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (272), LTCUSDT (259), ADAUSDT (253), XRPUSDT (236), EOSUSDT (236)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 110 | +1.38% | -0.07% | -15.71% | +17.68% | 50.0% |
| **14d (2 semanas)** | 110 | +5.31% | +2.60% | -13.36% | +26.52% | 60.0% |
| **30d (1 mes)** | 110 | +12.48% | +11.43% | -15.15% | +40.56% | 65.5% |
| **90d (3 meses)** | 107 | +10.07% | +2.43% | -47.30% | +77.98% | 51.4% |

### Escenario 04: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 14.4 velas
- **Episodios independientes totales:** 94 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (114), ALGOUSDT (109), ADAUSDT (90), LINKUSDT (89), POLYGON_USDT (87)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 94 | -6.53% | -4.66% | -26.98% | +11.97% | 36.2% |
| **14d (2 semanas)** | 93 | -7.45% | -8.51% | -30.18% | +16.65% | 36.6% |
| **30d (1 mes)** | 90 | -9.69% | -10.89% | -35.54% | +17.70% | 33.3% |
| **90d (3 meses)** | 90 | +7.77% | +8.38% | -58.27% | +66.98% | 56.7% |

### Escenario 05: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 19.8 velas
- **Episodios independientes totales:** 134 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (238), BNBUSDT (222), EOSUSDT (216), XLMUSDT (213), LINKUSDT (197)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 134 | -0.48% | -1.15% | -14.46% | +12.76% | 45.5% |
| **14d (2 semanas)** | 134 | -0.81% | -1.73% | -18.24% | +18.63% | 47.0% |
| **30d (1 mes)** | 134 | -6.85% | -7.59% | -49.63% | +33.38% | 40.3% |
| **90d (3 meses)** | 128 | +0.75% | -5.58% | -79.37% | +90.36% | 46.1% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2023-12-31** (Escenario: *Régimen de alta volatilidad con dispersión amplia*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **ETHUSDT** | 2019-06-09 | 0.8411 | 0 (Régimen de alta volatilidad con dispersión amplia) | +28.95% |
| #2 | **BNBUSDT** | 2019-04-12 | 0.8139 | 0 (Régimen de alta volatilidad con dispersión amplia) | +22.92% |
| #3 | **LTCUSDT** | 2019-04-28 | 0.8104 | 0 (Régimen de alta volatilidad con dispersión amplia) | +19.25% |
| #4 | **WTCUSDT** | 2022-10-24 | 0.7927 | 0 (Régimen de alta volatilidad con dispersión amplia) | -1.38% |
| #5 | **XRPUSDT** | 2020-08-28 | 0.7909 | 0 (Régimen de alta volatilidad con dispersión amplia) | -11.38% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 58.2 segundos.*