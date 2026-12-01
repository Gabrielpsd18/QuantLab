# QuantLab ML — Informe del Motor de Descubrimiento de Escenarios (Fase 4)

> Catálogo formal de la biblioteca de escenarios descubiertos en el espacio latente ($z_t \in \mathbb{R}^{32}$), validación estadística fuera de muestra con purga temporal y diagnóstico de fuera de distribución.

## 1. Parámetros del motor de agrupamiento y modelado

- **Escala de representación:** 120 velas
- **Ventanas analizadas:** 57,697 observaciones multiactivo
- **Algoritmo de descubrimiento primario:** HDBSCAN (min_cluster_size=300, min_samples=40) + Reducción PCA (14 componentes)
- **Modelo probabilístico (asignación blanda):** Gaussian Mixture Models (K=6)
- **Estabilidad temporal/semillas (Adjusted Rand Index):** **0.3859** (BAJA)
- **Horizontes de pronóstico:** 7d (1 semana), 14d (2 semanas), 30d (1 mes), 90d (3 meses)
- **Umbral de embargo temporal para independencia:** 90 días (igual al horizonte máximo)
- **Muestra de referencia incondicional del mercado (14d / 2 semanas):** Retorno medio = +1.73%, Prob(Ret > 0) = 49.6%

---

## 2. Diagnóstico de Fuera de Distribución (OOD — Estructura Desconocida)

- **Criterio metodológico:** Se declara 'estructura desconocida' si la ventana presenta baja densidad probabilística (percentil 4%) o distancia euclídea latente superior al límite calibrado en entrenamiento.
- **Umbral de densidad (log-likelihood):** -26.40
- **Umbral de distancia al centroide:** 7.1795
- **Total de ventanas fuera de distribución (OOD):** 1,971 (3.91% del mercado)

> [!IMPORTANT]
> El sistema marca como OOD el 3.91% del historial, evitando forzar clasificaciones en estructuras atípicas.

---

## 3. Catálogo oficial de la Biblioteca de Escenarios

| ID | Nombre Interpretado | Frecuencia train | Episodios OOS | Retorno Medio 14d | P(Positivo 14d) | q-valor OOS (14d) | Estado de Validez |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **00** | Agotamiento alcista y divergencia correctiva | 6.8% | 3 | -2.21% | 43.7% | 1.0000 | No significativo |
| **01** | Agotamiento alcista y divergencia correctiva | 21.7% | 59 | -4.59% | 37.4% | 0.0000 | **Aprobado (OOS)** |
| **02** | Agotamiento alcista y divergencia correctiva | 10.6% | 25 | +6.90% | 68.5% | 0.0000 | No significativo |
| **03** | Retroceso moderado y acumulación lateral | 15.1% | 46 | -2.14% | 48.8% | 0.0041 | **Aprobado (OOS)** |
| **04** | Agotamiento alcista y divergencia correctiva | 22.5% | 43 | +1.92% | 52.5% | 0.0000 | **Aprobado (OOS)** |
| **05** | Retroceso moderado y acumulación lateral | 19.3% | 41 | -3.99% | 42.5% | 0.0137 | **Aprobado (OOS)** |

---

## 4. Detalle y perfil cuantitativo de cada escenario

### Escenario 00: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 23.8 velas
- **Episodios independientes totales:** 71 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (130), ATOMUSDT (120), LTCUSDT (111), ALGOUSDT (111), XRPUSDT (111)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 71 | +2.58% | +1.48% | -14.33% | +17.35% | 56.3% |
| **14d (2 semanas)** | 71 | -2.21% | -3.13% | -25.00% | +24.05% | 43.7% |
| **30d (1 mes)** | 71 | +6.03% | +1.96% | -21.77% | +45.80% | 53.5% |
| **90d (3 meses)** | 68 | -6.32% | -20.59% | -63.13% | +80.04% | 32.4% |

### Escenario 01: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 28.7 velas
- **Episodios independientes totales:** 139 (separación mínima de 90 días)
- **Activos donde más frecuenta:** BNBUSDT (463), EOSUSDT (439), ADAUSDT (430), TRXUSDT (407), LTCUSDT (395)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 139 | -3.57% | -3.41% | -19.51% | +8.32% | 36.0% |
| **14d (2 semanas)** | 139 | -4.59% | -4.50% | -26.61% | +14.43% | 37.4% |
| **30d (1 mes)** | 138 | -9.85% | -10.91% | -61.72% | +44.01% | 33.3% |
| **90d (3 meses)** | 119 | -6.52% | -13.25% | -89.87% | +72.71% | 42.0% |

### Escenario 02: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 26.2 velas
- **Episodios independientes totales:** 89 (separación mínima de 90 días)
- **Activos donde más frecuenta:** VETUSDT (225), ALGOUSDT (223), XRPUSDT (220), LTCUSDT (219), EOSUSDT (180)
- **Validez estadística fuera de muestra:** Exploratorio

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 89 | +2.83% | +3.02% | -13.41% | +17.70% | 57.3% |
| **14d (2 semanas)** | 89 | +6.90% | +5.02% | -10.16% | +31.54% | 68.5% |
| **30d (1 mes)** | 89 | +9.57% | +3.73% | -17.46% | +44.90% | 60.7% |
| **90d (3 meses)** | 86 | +11.05% | +0.98% | -54.19% | +90.47% | 51.2% |

### Escenario 03: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 19.4 velas
- **Episodios independientes totales:** 123 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LINKUSDT (271), TRXUSDT (270), ETHUSDT (270), BNBUSDT (265), BCHUSDT (259)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 123 | -1.81% | +0.39% | -12.44% | +8.50% | 52.8% |
| **14d (2 semanas)** | 123 | -2.14% | -1.04% | -22.47% | +17.40% | 48.8% |
| **30d (1 mes)** | 123 | -3.67% | -8.25% | -33.08% | +33.74% | 36.6% |
| **90d (3 meses)** | 115 | +8.84% | +4.99% | -52.47% | +71.98% | 53.9% |

### Escenario 04: Agotamiento alcista y divergencia correctiva

- **Duración media de permanencia:** 21.2 velas
- **Episodios independientes totales:** 195 (separación mínima de 90 días)
- **Activos donde más frecuenta:** XRPUSDT (492), TRXUSDT (458), ETHUSDT (449), BNBUSDT (437), LTCUSDT (428)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 180 | +0.40% | -0.11% | -11.07% | +16.56% | 49.4% |
| **14d (2 semanas)** | 177 | +1.92% | +1.85% | -16.27% | +19.37% | 52.5% |
| **30d (1 mes)** | 172 | +3.02% | +0.51% | -27.75% | +37.27% | 51.7% |
| **90d (3 meses)** | 171 | -4.48% | -7.74% | -62.86% | +62.05% | 43.3% |

### Escenario 05: Retroceso moderado y acumulación lateral

- **Duración media de permanencia:** 23.8 velas
- **Episodios independientes totales:** 153 (separación mínima de 90 días)
- **Activos donde más frecuenta:** LTCUSDT (422), BNBUSDT (393), XLMUSDT (374), LINKUSDT (361), ADAUSDT (352)
- **Validez estadística fuera de muestra:** CUMPLE TODOS LOS CRITERIOS

#### Distribución de resultados posteriores por horizonte:

| Horizonte | Episodios (N) | Media | Mediana | P10 | P90 | Prob(Ret > 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7d (1 semana)** | 153 | -1.30% | -1.34% | -16.53% | +14.21% | 41.8% |
| **14d (2 semanas)** | 153 | -3.99% | -4.18% | -27.20% | +18.55% | 42.5% |
| **30d (1 mes)** | 153 | +0.99% | +0.11% | -31.47% | +35.45% | 50.3% |
| **90d (3 meses)** | 151 | +13.42% | +5.51% | -29.44% | +65.15% | 58.3% |

---

## 5. Ejemplo de consulta y recuperación de casos análogos

Consulta: **BTCUSDT** en fecha **2024-12-31** (Escenario: *Agotamiento alcista y divergencia correctiva*)

| Ranking | Activo Recuperado | Fecha Histórica | Similitud Coseno | Escenario | Retorno 14d Posterior |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **BCHUSDT** | 2023-03-10 | 0.9259 | 4 (Agotamiento alcista y divergencia correctiva) | +10.38% |
| #2 | **BNBUSDT** | 2020-09-08 | 0.8957 | 4 (Agotamiento alcista y divergencia correctiva) | +3.22% |
| #3 | **ETHUSDT** | 2023-03-13 | 0.8875 | 4 (Agotamiento alcista y divergencia correctiva) | +2.47% |
| #4 | **BNBUSDT** | 2023-03-12 | 0.8862 | 4 (Agotamiento alcista y divergencia correctiva) | +13.15% |
| #5 | **LTCUSDT** | 2023-03-08 | 0.8783 | 4 (Agotamiento alcista y divergencia correctiva) | +5.31% |

---
*Informe generado automáticamente por el Motor de Descubrimiento de Escenarios de QuantLab ML en 28.2 segundos.*