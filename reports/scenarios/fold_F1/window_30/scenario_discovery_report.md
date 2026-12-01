# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 30 velas
- **Ventanas analizadas:** 60,397 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.7607** (ALTA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +4.17%, Prob(Ret > 0) = 53.5%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -22.80
- **Umbral de distancia al centroide:** 5.7333
- **Total de ventanas fuera de distribución (OOD):** 3,318 (8.60% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 8.60% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Tendencia alcista establecida y expansión de precio | 20.5% | 53 | -7.73% | 36.5% | 0.3056 | No significativo |
| **01** | Tendencia bajista acelerada / capitulación estructural | 3.5% | 31 | +10.09% | 87.0% | 0.0265 | **Aprobado (OOS)** |
| **02** | Retroceso moderado y acumulación lateral | 17.9% | 55 | -1.87% | 48.3% | 0.0005 | **Aprobado (OOS)** |
| **03** | Compresión extrema de volatilidad y consolidación estrecha | 14.1% | 28 | +5.24% | 76.1% | 0.0002 | No significativo |
| **04** | Compresión extrema de volatilidad y consolidación estrecha | 21.3% | 36 | +8.67% | 56.4% | 0.1788 | No significativo |
| **05** | Tendencia alcista establecida y expansión de precio | 18.6% | 58 | +3.55% | 52.7% | 0.0001 | **Aprobado (OOS)** |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 17.9 velas
- **Episodios independientes totales:** 57 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (218), ETHUSDT (204), ADAUSDT (192), BNBUSDT (185), VETUSDT (148)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 55 | -4.63% | -1.31% | -18.94% | +10.60% | 49.1% |
| **14d (2 semanas)** | 52 | -7.73% | -6.91% | -37.27% | +18.12% | 36.5% |
| **30d (1 mes)** | 43 | -16.50% | -13.57% | -70.79% | +44.68% | 34.9% |
| **90d (3 meses)** | 43 | -9.22% | -11.27% | -60.44% | +38.76% | 39.5% |

### Escenario 01: Tendencia bajista acelerada / capitulación estructural

- **Duración media de permanencia:** 9.8 velas
- **Episodios independientes totales:** 23 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ATOMUSDT (34), ALGOUSDT (33), LTCUSDT (27), ADAUSDT (25), ETHUSDT (25)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 23 | +2.87% | +3.98% | -6.48% | +11.52% | 60.9% |
| **14d (2 semanas)** | 23 | +10.09% | +9.65% | +0.23% | +18.37% | 87.0% |
| **30d (1 mes)** | 23 | +16.46% | +20.01% | -4.60% | +39.05% | 78.3% |
| **90d (3 meses)** | 23 | +37.69% | +28.50% | -0.79% | +92.77% | 87.0% |

### Escenario 02: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 12.2 velas
- **Episodios independientes totales:** 69 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (159), BNBUSDT (148), EOSUSDT (147), ADAUSDT (144), TRXUSDT (144)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 65 | -1.56% | +0.70% | -9.85% | +12.15% | 50.8% |
| **14d (2 semanas)** | 58 | -1.87% | -0.33% | -26.42% | +18.02% | 48.3% |
| **30d (1 mes)** | 58 | +1.68% | +3.12% | -26.33% | +27.03% | 53.4% |
| **90d (3 meses)** | 56 | +11.98% | +14.57% | -49.38% | +71.77% | 62.5% |

### Escenario 03: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 16.9 velas
- **Episodios independientes totales:** 46 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (155), LTCUSDT (149), EOSUSDT (141), ADAUSDT (116), ETHUSDT (115)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 46 | +1.70% | +2.44% | -8.89% | +15.70% | 63.0% |
| **14d (2 semanas)** | 46 | +5.24% | +7.36% | -14.08% | +21.36% | 76.1% |
| **30d (1 mes)** | 46 | +15.07% | +19.34% | -17.13% | +43.02% | 73.9% |
| **90d (3 meses)** | 39 | +8.10% | -1.07% | -49.71% | +79.26% | 48.7% |

### Escenario 04: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 17.6 velas
- **Episodios independientes totales:** 57 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (238), BNBUSDT (224), ETHUSDT (179), TRXUSDT (177), LTCUSDT (165)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 56 | +2.73% | +3.94% | -9.67% | +15.73% | 60.7% |
| **14d (2 semanas)** | 55 | +8.67% | +2.08% | -11.54% | +38.97% | 56.4% |
| **30d (1 mes)** | 54 | +11.43% | +8.13% | -24.69% | +48.68% | 63.0% |
| **90d (3 meses)** | 41 | +18.44% | +22.27% | -42.00% | +67.19% | 73.2% |

### Escenario 05: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 14.1 velas
- **Episodios independientes totales:** 74 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ADAUSDT (159), XLMUSDT (145), LTCUSDT (135), ETHUSDT (135), EOSUSDT (133)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 74 | +1.79% | +2.11% | -9.51% | +11.99% | 62.2% |
| **14d (2 semanas)** | 74 | +3.55% | +1.45% | -9.37% | +20.16% | 52.7% |
| **30d (1 mes)** | 69 | +6.37% | +6.34% | -24.15% | +40.99% | 66.7% |
| **90d (3 meses)** | 58 | +4.21% | -2.64% | -49.63% | +66.13% | 48.3% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2021-12-31** (Escenario: *Compresión extrema de volatilidad y consolidación estrecha*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **XRPUSDT** | 2019-12-23 | 0.9573 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +16.31% |
| #2 | **XRPUSDT** | 2019-08-09 | 0.9571 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | -6.93% |
| #3 | **ETHUSDT** | 2019-09-15 | 0.9420 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | -11.06% |
| #4 | **ETHUSDT** | 2019-12-17 | 0.9399 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +5.80% |
| #5 | **ADAUSDT** | 2020-01-11 | 0.9388 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | +15.95% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 33.2 segundos.*