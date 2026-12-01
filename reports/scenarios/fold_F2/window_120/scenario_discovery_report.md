# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 120 velas
- **Ventanas analizadas:** 57,697 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.6461** (MODERADA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = -5.98%, Prob(Ret > 0) = 38.1%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -25.94
- **Umbral de distancia al centroide:** 6.9141
- **Total de ventanas fuera de distribución (OOD):** 3,229 (7.17% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 7.17% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Tendencia alcista establecida y expansión de precio | 30.6% | 53 | +15.14% | 70.7% | 0.0650 | No significativo |
| **01** | Agotamiento alcista y divergencia correctiva | 16.7% | 55 | -0.21% | 54.5% | 0.0118 | **Aprobado (OOS)** |
| **02** | Tendencia alcista establecida y expansión de precio | 7.4% | 2 | +3.02% | 38.5% | 1.0000 | No significativo |
| **03** | Régimen de alta volatilidad con dispersión amplia | 17.1% | 19 | -3.83% | 39.0% | 0.0650 | No significativo |
| **04** | Agotamiento alcista y divergencia correctiva | 9.1% | 36 | +3.25% | 48.5% | 0.3461 | No significativo |
| **05** | Retroceso moderado y acumulación lateral | 15.0% | 64 | -5.59% | 45.8% | 0.7451 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 25.0 velas
- **Episodios independientes totales:** 75 (separación mínima de 90 días)
- **Activos donde más frecuenta:** EOSUSDT (463), XRPUSDT (390), LTCUSDT (377), ETHUSDT (365), TRXUSDT (360)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 75 | +7.33% | +1.57% | -8.08% | +33.99% | 53.3% |
| **14d (2 semanas)** | 75 | +15.14% | +9.68% | -16.05% | +65.52% | 70.7% |
| **30d (1 mes)** | 75 | +14.04% | +8.20% | -36.14% | +64.93% | 58.7% |
| **90d (3 meses)** | 53 | +28.21% | +15.63% | -50.96% | +107.95% | 54.7% |

### Escenario 01: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 31.4 velas
- **Episodios independientes totales:** 45 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (216), BNBUSDT (213), ADAUSDT (196), ETHUSDT (169), XLMUSDT (169)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 44 | +0.58% | +0.87% | -13.54% | +13.23% | 52.3% |
| **14d (2 semanas)** | 44 | -0.21% | +2.30% | -21.76% | +20.84% | 54.5% |
| **30d (1 mes)** | 44 | +17.74% | +9.74% | -8.75% | +54.38% | 79.5% |
| **90d (3 meses)** | 43 | +50.75% | +38.69% | -17.92% | +119.79% | 79.1% |

### Escenario 02: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 32.3 velas
- **Episodios independientes totales:** 26 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (117), ETHUSDT (97), XRPUSDT (92), EOSUSDT (82), LINKUSDT (80)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 26 | +2.83% | +0.60% | -8.31% | +15.50% | 53.8% |
| **14d (2 semanas)** | 26 | +3.02% | -3.20% | -11.55% | +23.38% | 38.5% |
| **30d (1 mes)** | 26 | +10.83% | +0.76% | -12.88% | +56.77% | 53.8% |
| **90d (3 meses)** | 26 | +73.39% | +58.82% | +17.88% | +142.57% | 96.2% |

### Escenario 03: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 19.8 velas
- **Episodios independientes totales:** 64 (separación mínima de 90 días)
- **Activos donde más frecuenta:** BNBUSDT (249), LTCUSDT (211), TRXUSDT (198), ETHUSDT (178), ATOMUSDT (178)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 59 | -4.12% | -2.19% | -15.08% | +11.36% | 37.3% |
| **14d (2 semanas)** | 59 | -3.83% | -3.20% | -30.28% | +22.26% | 39.0% |
| **30d (1 mes)** | 57 | -4.32% | -2.15% | -36.86% | +29.28% | 40.4% |
| **90d (3 meses)** | 56 | +21.50% | +6.43% | -39.75% | +107.54% | 58.9% |

### Escenario 04: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 28.8 velas
- **Episodios independientes totales:** 33 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (98), ATOMUSDT (77), ALGOUSDT (63), WTCUSDT (62), TRXUSDT (61)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 33 | +3.24% | +0.55% | -17.51% | +28.78% | 51.5% |
| **14d (2 semanas)** | 33 | +3.25% | -0.32% | -32.72% | +43.78% | 48.5% |
| **30d (1 mes)** | 33 | +11.84% | +0.06% | -19.47% | +49.74% | 51.5% |
| **90d (3 meses)** | 33 | +11.06% | -12.99% | -54.78% | +75.32% | 48.5% |

### Escenario 05: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 23.6 velas
- **Episodios independientes totales:** 61 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (189), XLMUSDT (183), ADAUSDT (180), EOSUSDT (159), ETHUSDT (157)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 60 | -5.30% | -2.06% | -32.71% | +11.68% | 40.0% |
| **14d (2 semanas)** | 59 | -5.59% | -2.53% | -30.76% | +15.07% | 45.8% |
| **30d (1 mes)** | 47 | +1.95% | -1.13% | -26.12% | +36.67% | 46.8% |
| **90d (3 meses)** | 41 | +9.09% | +4.32% | -45.39% | +73.80% | 53.7% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2022-12-31** (Escenario: *Tendencia alcista establecida y expansión de precio*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **XRPUSDT** | 2019-12-30 | 0.9077 | 0 (Tendencia alcista establecida y expansión de precio) | +8.94% |
| #2 | **ETHUSDT** | 2019-12-20 | 0.9038 | 0 (Tendencia alcista establecida y expansión de precio) | +4.69% |
| #3 | **XRPUSDT** | 2019-05-12 | 0.8989 | 0 (Tendencia alcista establecida y expansión de precio) | +26.36% |
| #4 | **ADAUSDT** | 2019-12-16 | 0.8936 | 0 (Tendencia alcista establecida y expansión de precio) | -2.01% |
| #5 | **XLMUSDT** | 2020-01-13 | 0.8455 | 0 (Tendencia alcista establecida y expansión de precio) | +21.56% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 32.0 segundos.*