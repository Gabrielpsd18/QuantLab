# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 60 velas
- **Ventanas analizadas:** 59,497 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.4272** (BAJA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = -5.92%, Prob(Ret > 0) = 38.1%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -23.75
- **Umbral de distancia al centroide:** 6.0789
- **Total de ventanas fuera de distribución (OOD):** 2,597 (3.92% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.92% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Agotamiento alcista y divergencia correctiva | 18.2% | 46 | +4.95% | 46.9% | 0.9467 | No significativo |
| **01** | Retroceso moderado y acumulación lateral | 9.9% | 49 | +1.72% | 58.0% | 0.8905 | No significativo |
| **02** | Agotamiento alcista y divergencia correctiva | 15.9% | 30 | +1.21% | 60.0% | 0.8905 | No significativo |
| **03** | Régimen de alta volatilidad con dispersión amplia | 14.6% | 12 | -1.15% | 44.0% | 1.0000 | No significativo |
| **04** | Tendencia alcista establecida y expansión de precio | 19.3% | 69 | +2.16% | 52.5% | 0.9467 | No significativo |
| **05** | Retroceso moderado y acumulación lateral | 18.0% | 77 | +9.89% | 76.3% | 1.0000 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 16.5 velas
- **Episodios independientes totales:** 81 (separación mínima de 90 días)
- **Activos donde más frecuenta:** TRXUSDT (236), ATOMUSDT (233), ETHUSDT (218), BNBUSDT (208), XRPUSDT (195)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 81 | +3.53% | +0.23% | -13.52% | +23.12% | 50.6% |
| **14d (2 semanas)** | 81 | +4.95% | -3.06% | -18.38% | +30.94% | 46.9% |
| **30d (1 mes)** | 81 | +4.87% | +0.21% | -37.21% | +61.77% | 50.6% |
| **90d (3 meses)** | 58 | +20.51% | +12.65% | -59.66% | +124.66% | 56.9% |

### Escenario 01: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 21.6 velas
- **Episodios independientes totales:** 51 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ALGOUSDT (99), VETUSDT (97), TRXUSDT (91), LINKUSDT (91), ATOMUSDT (89)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 50 | +0.18% | +1.37% | -13.77% | +11.78% | 58.0% |
| **14d (2 semanas)** | 50 | +1.72% | +2.49% | -18.37% | +22.90% | 58.0% |
| **30d (1 mes)** | 50 | +14.50% | +7.44% | -6.41% | +48.98% | 76.0% |
| **90d (3 meses)** | 50 | +46.33% | +37.74% | -3.95% | +106.49% | 88.0% |

### Escenario 02: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 22.5 velas
- **Episodios independientes totales:** 76 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ETHUSDT (271), LTCUSDT (251), BNBUSDT (221), VETUSDT (216), ADAUSDT (215)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 76 | -0.58% | -0.65% | -18.04% | +19.53% | 48.7% |
| **14d (2 semanas)** | 75 | +1.21% | +6.35% | -39.51% | +23.40% | 60.0% |
| **30d (1 mes)** | 75 | +8.97% | +7.53% | -26.07% | +53.32% | 58.7% |
| **90d (3 meses)** | 73 | +20.16% | +6.66% | -33.63% | +75.02% | 54.8% |

### Escenario 03: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 14.5 velas
- **Episodios independientes totales:** 76 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ALGOUSDT (198), TRXUSDT (192), VETUSDT (169), POLYGON_USDT (167), BNBUSDT (150)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 76 | +0.21% | +0.32% | -17.13% | +18.82% | 51.3% |
| **14d (2 semanas)** | 75 | -1.15% | -2.14% | -25.77% | +21.51% | 44.0% |
| **30d (1 mes)** | 75 | +3.38% | +4.20% | -40.70% | +47.90% | 52.0% |
| **90d (3 meses)** | 61 | +14.49% | +11.74% | -57.58% | +88.46% | 63.9% |

### Escenario 04: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 22.5 velas
- **Episodios independientes totales:** 80 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (287), BNBUSDT (251), XLMUSDT (249), EOSUSDT (243), ETHUSDT (238)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 80 | +4.29% | +0.85% | -7.78% | +22.24% | 52.5% |
| **14d (2 semanas)** | 80 | +2.16% | +0.55% | -16.74% | +25.16% | 52.5% |
| **30d (1 mes)** | 80 | +5.65% | +5.57% | -31.06% | +48.89% | 55.0% |
| **90d (3 meses)** | 77 | +36.41% | +23.91% | -34.61% | +125.14% | 68.8% |

### Escenario 05: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 20.8 velas
- **Episodios independientes totales:** 72 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (312), EOSUSDT (308), LTCUSDT (296), XLMUSDT (211), ADAUSDT (192)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 65 | +2.40% | +0.75% | -6.58% | +16.95% | 55.4% |
| **14d (2 semanas)** | 59 | +9.89% | +10.98% | -9.94% | +28.07% | 76.3% |
| **30d (1 mes)** | 51 | +16.33% | +18.52% | -12.26% | +38.27% | 82.4% |
| **90d (3 meses)** | 51 | +37.50% | +22.40% | -14.98% | +121.27% | 66.7% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2022-12-31** (Escenario: *Retroceso moderado y acumulación lateral*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **ETHUSDT** | 2019-11-16 | 0.9103 | 0 (Agotamiento alcista y divergencia correctiva) | -18.63% |
| #2 | **ADAUSDT** | 2019-11-16 | 0.8935 | 4 (Tendencia alcista establecida y expansión de precio) | -8.42% |
| #3 | **LTCUSDT** | 2019-11-15 | 0.8904 | 4 (Tendencia alcista establecida y expansión de precio) | -17.11% |
| #4 | **BCHUSDT** | 2021-11-01 | 0.8865 | 0 (Agotamiento alcista y divergencia correctiva) | +12.58% |
| #5 | **EOSUSDT** | 2020-01-11 | 0.8861 | 4 (Tendencia alcista establecida y expansión de precio) | +15.69% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 38.0 segundos.*