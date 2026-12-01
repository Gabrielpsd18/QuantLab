# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 120 velas
- **Ventanas analizadas:** 57,697 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.8012** (ALTA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +2.02%, Prob(Ret > 0) = 51.5%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -26.36
- **Umbral de distancia al centroide:** 7.1055
- **Total de ventanas fuera de distribución (OOD):** 1,719 (3.00% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.00% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Régimen de alta volatilidad con dispersión amplia | 17.5% | 29 | -3.43% | 36.2% | 0.7221 | No significativo |
| **01** | Tendencia bajista acelerada / capitulación estructural | 14.6% | 54 | -1.11% | 42.6% | 0.3109 | No significativo |
| **02** | Agotamiento alcista y divergencia correctiva | 19.1% | 26 | +6.14% | 57.6% | 0.0732 | No significativo |
| **03** | Agotamiento alcista y divergencia correctiva | 10.0% | 3 | -3.63% | 38.7% | 1.0000 | No significativo |
| **04** | Agotamiento alcista y divergencia correctiva | 23.0% | 76 | -0.29% | 41.9% | 0.5973 | No significativo |
| **05** | Agotamiento alcista y divergencia correctiva | 11.8% | 6 | +4.59% | 62.0% | 1.0000 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 23.0 velas
- **Episodios independientes totales:** 95 (separación mínima de 90 días)
- **Activos donde más frecuenta:** BNBUSDT (304), VETUSDT (290), ADAUSDT (281), ATOMUSDT (254), XLMUSDT (242)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 94 | -1.08% | -1.09% | -14.33% | +14.33% | 43.6% |
| **14d (2 semanas)** | 94 | -3.43% | -5.07% | -27.71% | +14.99% | 36.2% |
| **30d (1 mes)** | 86 | -5.54% | -11.22% | -34.40% | +28.29% | 26.7% |
| **90d (3 meses)** | 73 | +3.53% | -5.52% | -52.38% | +70.30% | 42.5% |

### Escenario 01: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 20.5 velas
- **Episodios independientes totales:** 113 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (260), LTCUSDT (241), BNBUSDT (237), XLMUSDT (220), EOSUSDT (191)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 113 | +0.30% | -0.08% | -13.01% | +14.70% | 48.7% |
| **14d (2 semanas)** | 101 | -1.11% | -2.14% | -19.90% | +18.38% | 42.6% |
| **30d (1 mes)** | 95 | +2.20% | +2.14% | -24.38% | +26.24% | 57.9% |
| **90d (3 meses)** | 95 | +19.24% | +3.91% | -23.64% | +85.79% | 60.0% |

### Escenario 02: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 33.9 velas
- **Episodios independientes totales:** 93 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ADAUSDT (293), VETUSDT (285), EOSUSDT (263), LTCUSDT (245), ETHUSDT (234)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 92 | +3.05% | +3.76% | -9.87% | +15.69% | 60.9% |
| **14d (2 semanas)** | 92 | +6.14% | +5.08% | -16.86% | +30.31% | 57.6% |
| **30d (1 mes)** | 91 | +13.46% | +11.42% | -21.11% | +50.71% | 69.2% |
| **90d (3 meses)** | 91 | +11.97% | -2.44% | -65.73% | +113.18% | 48.4% |

### Escenario 03: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 29.9 velas
- **Episodios independientes totales:** 62 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (157), ATOMUSDT (138), ALGOUSDT (135), ADAUSDT (119), LTCUSDT (114)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 62 | -1.35% | -1.00% | -19.73% | +16.66% | 45.2% |
| **14d (2 semanas)** | 62 | -3.63% | -5.15% | -29.28% | +20.38% | 38.7% |
| **30d (1 mes)** | 62 | +7.71% | +0.91% | -19.13% | +56.52% | 51.6% |
| **90d (3 meses)** | 62 | -5.88% | -24.25% | -66.31% | +73.87% | 38.7% |

### Escenario 04: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 21.7 velas
- **Episodios independientes totales:** 97 (separación mínima de 90 días)
- **Activos donde más frecuenta:** TRXUSDT (539), XRPUSDT (494), LTCUSDT (474), EOSUSDT (447), ETHUSDT (437)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 94 | +0.89% | -0.51% | -17.59% | +17.64% | 45.7% |
| **14d (2 semanas)** | 93 | -0.29% | -2.89% | -27.82% | +32.33% | 41.9% |
| **30d (1 mes)** | 93 | -11.85% | -16.21% | -60.77% | +44.02% | 35.5% |
| **90d (3 meses)** | 82 | -7.62% | -13.34% | -84.53% | +82.82% | 39.0% |

### Escenario 05: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 26.4 velas
- **Episodios independientes totales:** 71 (separación mínima de 90 días)
- **Activos donde más frecuenta:** POLYGON_USDT (168), EOSUSDT (158), LINKUSDT (156), XLMUSDT (142), ATOMUSDT (132)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 71 | +1.56% | +0.58% | -13.06% | +15.95% | 54.9% |
| **14d (2 semanas)** | 71 | +4.59% | +4.93% | -14.02% | +25.05% | 62.0% |
| **30d (1 mes)** | 71 | +0.83% | -2.01% | -24.76% | +31.57% | 47.9% |
| **90d (3 meses)** | 57 | -32.19% | -31.67% | -83.68% | +37.37% | 26.3% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2023-12-31** (Escenario: *Agotamiento alcista y divergencia correctiva*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **XRPUSDT** | 2020-09-05 | 0.8315 | 4 (Agotamiento alcista y divergencia correctiva) | +5.63% |
| #2 | **ETHUSDT** | 2020-03-07 | 0.8160 | 4 (Agotamiento alcista y divergencia correctiva) | -58.12% |
| #3 | **LTCUSDT** | 2020-02-23 | 0.7609 | 4 (Agotamiento alcista y divergencia correctiva) | -44.42% |
| #4 | **BNBUSDT** | 2020-03-04 | 0.7407 | 4 (Agotamiento alcista y divergencia correctiva) | -65.27% |
| #5 | **XRPUSDT** | 2020-03-05 | 0.7279 | 4 (Agotamiento alcista y divergencia correctiva) | -37.33% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 48.3 segundos.*