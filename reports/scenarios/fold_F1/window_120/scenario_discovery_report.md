# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 120 velas
- **Ventanas analizadas:** 57,697 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.5029** (MODERADA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +4.63%, Prob(Ret > 0) = 54.2%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -25.68
- **Umbral de distancia al centroide:** 6.6723
- **Total de ventanas fuera de distribución (OOD):** 8,673 (24.83% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 24.83% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Agotamiento alcista y divergencia correctiva | 19.8% | 22 | +5.00% | 60.5% | 0.0008 | No significativo |
| **01** | Agotamiento alcista y divergencia correctiva | 8.2% | 3 | +9.79% | 71.4% | 1.0000 | No significativo |
| **02** | Tendencia alcista establecida y expansión de precio | 21.9% | 41 | -2.96% | 42.4% | 0.1086 | No significativo |
| **03** | Tendencia alcista establecida y expansión de precio | 8.1% | 7 | +9.94% | 68.4% | 1.0000 | No significativo |
| **04** | Retroceso moderado y acumulación lateral | 21.5% | 17 | +3.45% | 57.1% | 0.3270 | No significativo |
| **05** | Agotamiento alcista y divergencia correctiva | 16.5% | 33 | +0.66% | 57.9% | 0.1086 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 23.3 velas
- **Episodios independientes totales:** 42 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ETHUSDT (212), LTCUSDT (183), XRPUSDT (174), EOSUSDT (148), BNBUSDT (137)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 41 | +1.92% | -0.05% | -10.57% | +13.72% | 48.8% |
| **14d (2 semanas)** | 38 | +5.00% | +3.29% | -14.04% | +26.90% | 60.5% |
| **30d (1 mes)** | 32 | +19.09% | +19.74% | -6.73% | +45.49% | 75.0% |
| **90d (3 meses)** | 30 | +21.46% | +11.60% | -16.50% | +62.26% | 66.7% |

### Escenario 01: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 22.4 velas
- **Episodios independientes totales:** 21 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (77), LTCUSDT (73), EOSUSDT (71), ETHUSDT (68), XLMUSDT (55)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 21 | +4.57% | +5.17% | -6.71% | +17.68% | 71.4% |
| **14d (2 semanas)** | 21 | +9.79% | +8.86% | -14.25% | +33.15% | 71.4% |
| **30d (1 mes)** | 21 | +23.64% | +17.90% | -7.49% | +41.11% | 85.7% |
| **90d (3 meses)** | 12 | +58.30% | +41.20% | +1.45% | +120.67% | 91.7% |

### Escenario 02: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 37.8 velas
- **Episodios independientes totales:** 35 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (203), ETHUSDT (186), ADAUSDT (170), EOSUSDT (162), XRPUSDT (153)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 33 | -1.26% | -0.21% | -14.40% | +11.91% | 48.5% |
| **14d (2 semanas)** | 33 | -2.96% | -2.97% | -25.74% | +21.17% | 42.4% |
| **30d (1 mes)** | 33 | -21.32% | -19.03% | -83.28% | +35.21% | 33.3% |
| **90d (3 meses)** | 33 | -22.23% | -24.23% | -60.38% | +27.54% | 24.2% |

### Escenario 03: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 27.3 velas
- **Episodios independientes totales:** 19 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (60), XRPUSDT (53), BNBUSDT (50), ETHUSDT (49), VETUSDT (47)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 19 | +5.70% | +2.59% | -6.35% | +23.46% | 52.6% |
| **14d (2 semanas)** | 19 | +9.94% | +6.98% | -9.17% | +36.70% | 68.4% |
| **30d (1 mes)** | 19 | +12.89% | +7.02% | -2.17% | +51.07% | 73.7% |
| **90d (3 meses)** | 15 | +62.17% | +50.33% | +9.56% | +117.53% | 93.3% |

### Escenario 04: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 26.6 velas
- **Episodios independientes totales:** 35 (separación mínima de 90 días)
- **Activos donde más frecuenta:** BNBUSDT (245), TRXUSDT (227), ETHUSDT (139), ADAUSDT (137), VETUSDT (129)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 35 | +2.27% | +2.02% | -8.80% | +11.44% | 65.7% |
| **14d (2 semanas)** | 35 | +3.45% | +4.36% | -11.26% | +17.32% | 57.1% |
| **30d (1 mes)** | 34 | +4.33% | +8.58% | -26.11% | +27.44% | 58.8% |
| **90d (3 meses)** | 29 | +20.69% | +15.41% | -44.47% | +85.87% | 69.0% |

### Escenario 05: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 39.5 velas
- **Episodios independientes totales:** 19 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (178), ADAUSDT (160), TRXUSDT (102), LTCUSDT (98), XLMUSDT (97)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 19 | -1.83% | -2.38% | -11.92% | +7.12% | 36.8% |
| **14d (2 semanas)** | 19 | +0.66% | +1.62% | -15.86% | +19.54% | 57.9% |
| **30d (1 mes)** | 17 | -4.43% | -3.32% | -25.90% | +16.15% | 47.1% |
| **90d (3 meses)** | 9 | -13.18% | -11.72% | -40.08% | +5.03% | 11.1% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2021-12-31** (Escenario: *Retroceso moderado y acumulación lateral*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **XRPUSDT** | 2019-12-25 | 0.8089 | 0 (Agotamiento alcista y divergencia correctiva) | +9.59% |
| #2 | **LINKUSDT** | 2019-12-23 | 0.7831 | -1 (Estructura Desconocida (OOD)) | +3.92% |
| #3 | **XRPUSDT** | 2020-03-27 | 0.7728 | 4 (Retroceso moderado y acumulación lateral) | +8.27% |
| #4 | **XRPUSDT** | 2020-09-22 | 0.7562 | 4 (Retroceso moderado y acumulación lateral) | +5.20% |
| #5 | **XLMUSDT** | 2020-01-07 | 0.7491 | 0 (Agotamiento alcista y divergencia correctiva) | +26.05% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 28.2 segundos.*