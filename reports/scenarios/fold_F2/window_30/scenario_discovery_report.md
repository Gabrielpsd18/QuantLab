# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 30 velas
- **Ventanas analizadas:** 60,397 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.9176** (ALTA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = -5.96%, Prob(Ret > 0) = 38.1%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -22.86
- **Umbral de distancia al centroide:** 5.6302
- **Total de ventanas fuera de distribución (OOD):** 2,008 (3.21% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.21% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Retroceso moderado y acumulación lateral | 20.3% | 66 | +1.06% | 50.5% | 0.0115 | **Aprobado (OOS)** |
| **01** | Tendencia alcista establecida y expansión de precio | 16.2% | 52 | +6.53% | 58.3% | 0.1084 | No significativo |
| **02** | Tendencia alcista establecida y expansión de precio | 23.8% | 78 | +6.88% | 60.5% | 0.2085 | No significativo |
| **03** | Tendencia bajista acelerada / capitulación estructural | 8.5% | 35 | -4.65% | 51.2% | 0.0115 | **Aprobado (OOS)** |
| **04** | Régimen de alta volatilidad con dispersión amplia | 11.5% | 17 | -0.53% | 39.5% | 0.0744 | No significativo |
| **05** | Retroceso moderado y acumulación lateral | 15.8% | 80 | +6.26% | 72.2% | 0.5082 | No significativo |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 14.1 velas
- **Episodios independientes totales:** 99 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (280), BNBUSDT (266), EOSUSDT (263), ETHUSDT (259), TRXUSDT (238)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 99 | -0.14% | +0.06% | -16.84% | +16.08% | 51.5% |
| **14d (2 semanas)** | 99 | +1.06% | +0.11% | -28.08% | +33.57% | 50.5% |
| **30d (1 mes)** | 97 | +3.17% | -4.61% | -28.50% | +44.14% | 39.2% |
| **90d (3 meses)** | 79 | +35.60% | +30.33% | -45.71% | +92.46% | 72.2% |

### Escenario 01: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 16.5 velas
- **Episodios independientes totales:** 84 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (282), ETHUSDT (267), BNBUSDT (245), ADAUSDT (206), VETUSDT (196)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 84 | +5.61% | +5.92% | -11.15% | +28.24% | 63.1% |
| **14d (2 semanas)** | 84 | +6.53% | +5.12% | -20.71% | +47.16% | 58.3% |
| **30d (1 mes)** | 84 | +5.69% | -1.27% | -34.94% | +63.29% | 47.6% |
| **90d (3 meses)** | 82 | +17.75% | -1.08% | -49.26% | +97.91% | 48.8% |

### Escenario 02: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 14.1 velas
- **Episodios independientes totales:** 119 (separación mínima de 90 días)
- **Activos donde más frecuenta:** TRXUSDT (298), EOSUSDT (296), LTCUSDT (289), ETHUSDT (267), BNBUSDT (260)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 119 | +4.61% | +3.02% | -12.39% | +23.50% | 61.3% |
| **14d (2 semanas)** | 119 | +6.88% | +5.66% | -13.86% | +30.39% | 60.5% |
| **30d (1 mes)** | 118 | +13.14% | +7.23% | -29.12% | +47.60% | 64.4% |
| **90d (3 meses)** | 102 | +17.82% | +6.45% | -59.52% | +109.56% | 54.9% |

### Escenario 03: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 24.7 velas
- **Episodios independientes totales:** 47 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (98), LINKUSDT (81), ATOMUSDT (76), SRMUSDT (72), EOSUSDT (71)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 43 | -4.50% | -2.86% | -30.35% | +11.65% | 41.9% |
| **14d (2 semanas)** | 43 | -4.65% | +0.37% | -28.98% | +15.74% | 51.2% |
| **30d (1 mes)** | 43 | +3.75% | +5.26% | -31.90% | +37.19% | 53.5% |
| **90d (3 meses)** | 42 | +42.27% | +28.12% | +1.20% | +101.91% | 92.9% |

### Escenario 04: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 9.4 velas
- **Episodios independientes totales:** 77 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (147), ALGOUSDT (141), ADAUSDT (135), ATOMUSDT (128), POLYGON_USDT (119)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 76 | +1.73% | +1.55% | -13.30% | +19.27% | 55.3% |
| **14d (2 semanas)** | 76 | -0.53% | -3.75% | -20.30% | +27.18% | 39.5% |
| **30d (1 mes)** | 75 | -0.93% | -0.50% | -42.30% | +38.77% | 49.3% |
| **90d (3 meses)** | 68 | +8.49% | +0.36% | -60.31% | +72.23% | 51.5% |

### Escenario 05: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 16.7 velas
- **Episodios independientes totales:** 88 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (237), ADAUSDT (232), XRPUSDT (225), XLMUSDT (215), EOSUSDT (212)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 86 | +2.05% | +2.97% | -11.06% | +14.05% | 64.0% |
| **14d (2 semanas)** | 79 | +6.26% | +4.68% | -18.31% | +25.50% | 72.2% |
| **30d (1 mes)** | 71 | +16.27% | +16.39% | -22.80% | +49.59% | 76.1% |
| **90d (3 meses)** | 66 | +24.25% | +15.36% | -41.84% | +87.35% | 62.1% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2022-12-31** (Escenario: *Retroceso moderado y acumulación lateral*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **XRPUSDT** | 2020-06-23 | 0.9500 | 0 (Retroceso moderado y acumulación lateral) | -2.04% |
| #2 | **BNBUSDT** | 2018-10-25 | 0.9429 | 0 (Retroceso moderado y acumulación lateral) | -1.23% |
| #3 | **EOSUSDT** | 2020-06-25 | 0.9420 | 0 (Retroceso moderado y acumulación lateral) | +6.65% |
| #4 | **BCHUSDT** | 2021-11-07 | 0.9345 | 0 (Retroceso moderado y acumulación lateral) | -4.43% |
| #5 | **TRXUSDT** | 2020-11-14 | 0.9302 | 0 (Retroceso moderado y acumulación lateral) | +19.27% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 37.6 segundos.*