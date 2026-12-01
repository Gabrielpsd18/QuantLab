# QuantLab ML — Informe de Calidad de Datos (Crypto Dataset v1.0)

> Validación exhaustiva de integridad, consistencia matemática OHLC, duplicados y calendarios 24/7 en UTC.

## 1. Resumen Ejecutivo de Calidad

- **Total de activos analizados:** 30
- **Activos que superaron todas las pruebas (APROBADO):** 30 / 30
- **Activos con observaciones (ADVERTENCIA):** 0
- **Volumen total de velas diarias inspeccionadas:** 68,991
- **Fecha oficial de congelamiento:** 2025-12-31 23:59:59 UTC

---

## 2. Tabla Detallada de Validación por Activo

| Símbolo | Estado | Velas | Fecha Inicio | Fecha Fin | Duplicados | Fallas OHLC | Vol Cero | Saltos >50% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AAVEUSDT** | APROBADO | 1904 | 2020-10-15 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **ADAUSDT** | APROBADO | 2816 | 2018-04-17 | 2025-12-31 | 0 | 0 | 0 | 1 |
| **ALGOUSDT** | APROBADO | 2385 | 2019-06-22 | 2025-12-31 | 0 | 0 | 0 | 2 |
| **ATOMUSDT** | APROBADO | 2439 | 2019-04-29 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **AVAXUSDT** | APROBADO | 1927 | 2020-09-22 | 2025-12-31 | 0 | 0 | 0 | 2 |
| **BCHUSDT** | APROBADO | 2226 | 2019-11-28 | 2025-12-31 | 0 | 0 | 0 | 2 |
| **BNBUSDT** | APROBADO | 2922 | 2018-01-01 | 2025-12-31 | 0 | 0 | 0 | 3 |
| **BTCUSDT** | APROBADO | 2922 | 2018-01-01 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **DOGEUSDT** | APROBADO | 2372 | 2019-07-05 | 2025-12-31 | 0 | 0 | 0 | 5 |
| **DOTUSDT** | APROBADO | 1962 | 2020-08-18 | 2025-12-31 | 0 | 0 | 0 | 1 |
| **EOSUSDT** | APROBADO | 2556 | 2018-05-28 | 2025-05-26 | 0 | 0 | 0 | 1 |
| **ETCUSDT** | APROBADO | 2760 | 2018-06-12 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **ETHUSDT** | APROBADO | 2922 | 2018-01-01 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **FILUSDT** | APROBADO | 1904 | 2020-10-15 | 2025-12-31 | 0 | 0 | 0 | 4 |
| **FTTUSDT** | APROBADO | 2204 | 2019-12-20 | 2025-12-31 | 0 | 0 | 310 | 6 |
| **LINKUSDT** | APROBADO | 2542 | 2019-01-16 | 2025-12-31 | 0 | 0 | 0 | 1 |
| **LTCUSDT** | APROBADO | 2922 | 2018-01-01 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **LUNCUSDT** | APROBADO | 1210 | 2022-09-09 | 2025-12-31 | 0 | 0 | 0 | 2 |
| **NEARUSDT** | APROBADO | 1905 | 2020-10-14 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **NEOUSDT** | APROBADO | 2922 | 2018-01-01 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **POLYGON_USDT** | APROBADO | 2442 | 2019-04-26 | 2025-12-31 | 0 | 0 | 2 | 5 |
| **SHIBUSDT** | APROBADO | 1697 | 2021-05-10 | 2025-12-31 | 0 | 0 | 0 | 5 |
| **SOLUSDT** | APROBADO | 1969 | 2020-08-11 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **SRMUSDT** | APROBADO | 840 | 2020-08-11 | 2022-11-28 | 0 | 0 | 0 | 3 |
| **TRXUSDT** | APROBADO | 2761 | 2018-06-11 | 2025-12-31 | 0 | 0 | 0 | 1 |
| **UNIUSDT** | APROBADO | 1932 | 2020-09-17 | 2025-12-31 | 0 | 0 | 0 | 3 |
| **VETUSDT** | APROBADO | 2717 | 2018-07-25 | 2025-12-31 | 0 | 0 | 0 | 0 |
| **WTCUSDT** | APROBADO | 1340 | 2020-04-07 | 2023-12-07 | 0 | 0 | 0 | 4 |
| **XLMUSDT** | APROBADO | 2772 | 2018-05-31 | 2025-12-31 | 0 | 0 | 0 | 4 |
| **XRPUSDT** | APROBADO | 2799 | 2018-05-04 | 2025-12-31 | 0 | 0 | 0 | 3 |

---

## 3. Criterios de Validación Evaluados

1. **Consistencia OHLC:** Se verifica que en cada vela se cumpla estrictamente `low <= open`, `low <= close`, `high >= open` y `high >= close`.
2. **Unicidad temporal:** Ausencia total de timestamps o fechas duplicadas por par.
3. **Calendario uniforme UTC:** Cobertura diaria 24/7 sin huecos en la serie de tiempo.
4. **Valores nulos e infinitos:** Verificación de ausencia de valores `NaN` o `Inf` en precios y volúmenes.
5. **Monedas de sesgo de supervivencia:** Se incluyen y aíslan activos colapsados/delistados (`LUNCUSDT`, `FTTUSDT`, `EOSUSDT`, `SRMUSDT`, `WTCUSDT`) para contrastar modelos y evitar sesgos.

---
*Informe generado automáticamente por el validador de calidad de datos de QuantLab ML.*