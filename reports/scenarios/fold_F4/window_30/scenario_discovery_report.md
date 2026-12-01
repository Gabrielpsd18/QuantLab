# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 30 velas
- **Ventanas analizadas:** 60,397 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.4081** (BAJA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +1.73%, Prob(Ret > 0) = 49.6%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -21.67
- **Umbral de distancia al centroide:** 5.1326
- **Total de ventanas fuera de distribución (OOD):** 2,215 (4.17% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 4.17% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Tendencia bajista acelerada / capitulación estructural | 8.0% | 18 | -4.90% | 37.8% | 0.0010 | No significativo |
| **01** | Agotamiento alcista y divergencia correctiva | 21.1% | 64 | +4.40% | 54.5% | 0.0341 | **Aprobado (OOS)** |
| **02** | Régimen de alta volatilidad con dispersión amplia | 6.4% | 24 | +0.94% | 41.8% | 0.0000 | No significativo |
| **03** | Tendencia bajista acelerada / capitulación estructural | 16.0% | 44 | +4.03% | 56.5% | 0.0000 | **Aprobado (OOS)** |
| **04** | Tendencia alcista establecida y expansión de precio | 21.0% | 58 | +1.44% | 48.8% | 0.0000 | **Aprobado (OOS)** |
| **05** | Compresión extrema de volatilidad y consolidación estrecha | 23.7% | 79 | -2.02% | 46.4% | 0.0000 | **Aprobado (OOS)** |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 13.8 velas
- **Episodios independientes totales:** 119 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (185), FILUSDT (148), SRMUSDT (142), ALGOUSDT (138), ATOMUSDT (133)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 119 | -5.73% | -6.15% | -20.25% | +10.17% | 30.3% |
| **14d (2 semanas)** | 119 | -4.90% | -5.40% | -27.71% | +15.11% | 37.8% |
| **30d (1 mes)** | 119 | -5.54% | -10.84% | -32.13% | +32.02% | 37.8% |
| **90d (3 meses)** | 118 | +4.54% | +4.53% | -52.15% | +56.91% | 53.4% |

### Escenario 01: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 12.2 velas
- **Episodios independientes totales:** 220 (separación mínima de 90 días)
- **Activos donde más frecuenta:** EOSUSDT (438), ADAUSDT (428), ALGOUSDT (386), LTCUSDT (380), ETHUSDT (358)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 220 | +2.85% | +0.46% | -13.45% | +16.44% | 52.3% |
| **14d (2 semanas)** | 220 | +4.40% | +1.67% | -15.69% | +23.58% | 54.5% |
| **30d (1 mes)** | 219 | +7.03% | +3.16% | -27.62% | +41.76% | 53.9% |
| **90d (3 meses)** | 207 | -1.88% | -7.39% | -68.02% | +72.26% | 42.0% |

### Escenario 02: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 9.5 velas
- **Episodios independientes totales:** 93 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (181), ADAUSDT (167), POLYGON_USDT (158), SOLUSDT (156), ATOMUSDT (134)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 91 | -1.02% | -1.21% | -22.22% | +16.21% | 47.3% |
| **14d (2 semanas)** | 91 | +0.94% | -2.40% | -25.20% | +30.74% | 41.8% |
| **30d (1 mes)** | 89 | -0.33% | -1.23% | -49.77% | +39.80% | 48.3% |
| **90d (3 meses)** | 89 | +1.96% | -3.96% | -69.27% | +65.83% | 44.9% |

### Escenario 03: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 14.4 velas
- **Episodios independientes totales:** 168 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ADAUSDT (359), EOSUSDT (343), LTCUSDT (340), XLMUSDT (333), XRPUSDT (321)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 168 | +2.05% | +1.29% | -8.62% | +13.60% | 55.4% |
| **14d (2 semanas)** | 168 | +4.03% | +2.28% | -11.94% | +24.27% | 56.5% |
| **30d (1 mes)** | 168 | +4.27% | +3.75% | -21.79% | +35.28% | 57.1% |
| **90d (3 meses)** | 165 | +6.69% | +6.16% | -41.67% | +50.72% | 53.9% |

### Escenario 04: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 18.9 velas
- **Episodios independientes totales:** 207 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ETHUSDT (532), LTCUSDT (509), BNBUSDT (484), LINKUSDT (438), TRXUSDT (414)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 205 | +2.29% | +0.29% | -12.17% | +19.39% | 51.2% |
| **14d (2 semanas)** | 205 | +1.44% | -0.38% | -20.42% | +29.57% | 48.8% |
| **30d (1 mes)** | 205 | -4.29% | -6.88% | -45.45% | +47.12% | 37.1% |
| **90d (3 meses)** | 184 | -6.15% | -12.82% | -77.64% | +52.99% | 37.5% |

### Escenario 05: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 14.7 velas
- **Episodios independientes totales:** 197 (separación mínima de 90 días)
- **Activos donde más frecuenta:** TRXUSDT (682), BNBUSDT (616), XRPUSDT (604), LTCUSDT (497), ETHUSDT (478)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 193 | -1.47% | -0.45% | -16.58% | +14.56% | 47.7% |
| **14d (2 semanas)** | 192 | -2.02% | -1.33% | -33.56% | +27.28% | 46.4% |
| **30d (1 mes)** | 185 | -3.35% | -4.43% | -45.68% | +37.90% | 43.8% |
| **90d (3 meses)** | 177 | -1.46% | -5.11% | -66.65% | +58.23% | 48.6% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2024-12-31** (Escenario: *Compresión extrema de volatilidad y consolidación estrecha*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **LTCUSDT** | 2023-03-05 | 0.9273 | 5 (Compresión extrema de volatilidad y consolidación estrecha) | -6.85% |
| #2 | **ATOMUSDT** | 2023-03-05 | 0.9217 | 5 (Compresión extrema de volatilidad y consolidación estrecha) | +2.36% |
| #3 | **ADAUSDT** | 2023-03-05 | 0.9193 | 5 (Compresión extrema de volatilidad y consolidación estrecha) | +2.29% |
| #4 | **EOSUSDT** | 2023-12-02 | 0.9150 | 4 (Tendencia alcista establecida y expansión de precio) | +13.96% |
| #5 | **BNBUSDT** | 2023-02-19 | 0.9104 | 4 (Tendencia alcista establecida y expansión de precio) | -7.60% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 85.6 segundos.*