# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 60 velas
- **Ventanas analizadas:** 59,497 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.6661** (MODERADA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +1.73%, Prob(Ret > 0) = 49.6%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -23.87
- **Umbral de distancia al centroide:** 6.0341
- **Total de ventanas fuera de distribución (OOD):** 2,086 (3.61% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.61% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Retroceso moderado y acumulación lateral | 14.1% | 36 | +4.83% | 58.8% | 0.0000 | **Aprobado (OOS)** |
| **01** | Tendencia alcista establecida y expansión de precio | 8.6% | 32 | +2.99% | 58.5% | 0.0000 | **Aprobado (OOS)** |
| **02** | Régimen de alta volatilidad con dispersión amplia | 9.6% | 38 | +2.16% | 53.8% | 0.0000 | **Aprobado (OOS)** |
| **03** | Compresión extrema de volatilidad y consolidación estrecha | 30.9% | 78 | -2.06% | 47.6% | 0.0451 | **Aprobado (OOS)** |
| **04** | Tendencia alcista establecida y expansión de precio | 16.6% | 60 | +0.57% | 46.4% | 0.0000 | **Aprobado (OOS)** |
| **05** | Retroceso moderado y acumulación lateral | 16.2% | 46 | -2.35% | 46.2% | 0.0003 | **Aprobado (OOS)** |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 20.8 velas
- **Episodios independientes totales:** 148 (separación mínima de 90 días)
- **Activos donde más frecuenta:** EOSUSDT (297), LTCUSDT (288), ADAUSDT (281), XRPUSDT (264), XLMUSDT (258)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 148 | +2.41% | +2.56% | -14.20% | +16.31% | 58.1% |
| **14d (2 semanas)** | 148 | +4.83% | +5.46% | -13.03% | +26.97% | 58.8% |
| **30d (1 mes)** | 148 | +16.94% | +15.41% | -15.11% | +48.11% | 78.4% |
| **90d (3 meses)** | 138 | +16.00% | +9.08% | -38.84% | +76.41% | 60.9% |

### Escenario 01: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 14.8 velas
- **Episodios independientes totales:** 142 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (182), ALGOUSDT (178), LINKUSDT (156), LTCUSDT (152), EOSUSDT (151)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 142 | +1.56% | +1.44% | -15.27% | +19.59% | 53.5% |
| **14d (2 semanas)** | 142 | +2.99% | +5.20% | -24.51% | +27.27% | 58.5% |
| **30d (1 mes)** | 142 | +2.86% | +5.00% | -38.95% | +42.13% | 55.6% |
| **90d (3 meses)** | 141 | -0.36% | +0.73% | -95.26% | +78.93% | 51.1% |

### Escenario 02: Régimen de alta volatilidad con dispersión amplia

- **Duración media de permanencia:** 13.6 velas
- **Episodios independientes totales:** 121 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (221), POLYGON_USDT (220), LINKUSDT (212), ALGOUSDT (208), ATOMUSDT (200)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 117 | +1.24% | +1.39% | -12.80% | +16.39% | 55.6% |
| **14d (2 semanas)** | 117 | +2.16% | +1.04% | -17.59% | +18.61% | 53.8% |
| **30d (1 mes)** | 117 | +0.80% | +1.16% | -32.39% | +32.91% | 52.1% |
| **90d (3 meses)** | 117 | -0.86% | -1.25% | -67.09% | +59.14% | 49.6% |

### Escenario 03: Compresión extrema de volatilidad y consolidación estrecha

- **Duración media de permanencia:** 25.0 velas
- **Episodios independientes totales:** 178 (separación mínima de 90 días)
- **Activos donde más frecuenta:** TRXUSDT (747), XRPUSDT (666), BNBUSDT (661), LTCUSDT (595), EOSUSDT (547)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 170 | -0.62% | -1.35% | -16.90% | +16.18% | 42.4% |
| **14d (2 semanas)** | 170 | -2.06% | -1.22% | -26.25% | +20.20% | 47.6% |
| **30d (1 mes)** | 170 | -4.72% | -4.05% | -38.29% | +24.88% | 40.6% |
| **90d (3 meses)** | 166 | +1.00% | -3.65% | -61.96% | +55.33% | 48.8% |

### Escenario 04: Tendencia alcista establecida y expansión de precio

- **Duración media de permanencia:** 17.3 velas
- **Episodios independientes totales:** 196 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ETHUSDT (356), LTCUSDT (338), XLMUSDT (338), BNBUSDT (329), TRXUSDT (310)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 196 | -0.07% | -0.88% | -12.17% | +16.41% | 43.9% |
| **14d (2 semanas)** | 196 | +0.57% | -1.41% | -20.32% | +29.83% | 46.4% |
| **30d (1 mes)** | 194 | -7.97% | -12.30% | -47.65% | +39.69% | 32.5% |
| **90d (3 meses)** | 174 | -8.49% | -13.12% | -64.32% | +51.66% | 32.8% |

### Escenario 05: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 18.8 velas
- **Episodios independientes totales:** 192 (separación mínima de 90 días)
- **Activos donde más frecuenta:** ETHUSDT (358), LTCUSDT (341), XLMUSDT (320), ADAUSDT (318), VETUSDT (314)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 185 | -2.31% | -2.52% | -17.87% | +11.70% | 42.7% |
| **14d (2 semanas)** | 182 | -2.35% | -2.42% | -22.13% | +19.66% | 46.2% |
| **30d (1 mes)** | 172 | -1.04% | -4.27% | -32.41% | +28.73% | 43.6% |
| **90d (3 meses)** | 169 | +3.64% | -4.92% | -50.49% | +61.20% | 45.6% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2024-12-31** (Escenario: *Retroceso moderado y acumulación lateral*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **ADAUSDT** | 2023-05-22 | 0.9002 | 5 (Retroceso moderado y acumulación lateral) | -4.59% |
| #2 | **ETHUSDT** | 2023-05-22 | 0.8979 | 3 (Compresión extrema de volatilidad y consolidación estrecha) | -0.38% |
| #3 | **TRXUSDT** | 2023-12-13 | 0.8976 | 5 (Retroceso moderado y acumulación lateral) | +0.99% |
| #4 | **TRXUSDT** | 2023-08-21 | 0.8975 | 5 (Retroceso moderado y acumulación lateral) | +3.16% |
| #5 | **LTCUSDT** | 2023-03-05 | 0.8957 | 5 (Retroceso moderado y acumulación lateral) | -6.85% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 67.3 segundos.*