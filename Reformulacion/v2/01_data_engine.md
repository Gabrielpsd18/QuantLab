# Módulo 01 — Crypto Data Engine

**Función:** recolectar, validar y normalizar los datos de mercado. Es la base de todo; errores aquí contaminan todo el sistema.

## Universo de activos

| Grupo | Activos |
|---|---|
| Principales | BTC, ETH |
| Alta capitalización | BNB, SOL, XRP |
| Alternativos | ADA, AVAX, LINK, LTC |
| Adicionales | DOT, DOGE, BCH, TRX, y otros |

- **Meta inicial:** 20–30 criptomonedas líquidas con historial suficiente. No añadir cientos de golpe.
- **Incluir activos delistados o que perdieron liquidez** para evitar sesgo de supervivencia.
- Dividir el universo en **grupos de entrenamiento, validación y test por activo** (ver módulo 08).

## Datos requeridos

- OHLCV (open, high, low, close, volume), volumen en moneda de cotización.
- Número de operaciones (si el exchange lo ofrece).
- **Exchange** y **par de cotización** (p. ej. BTC/USDT) registrados en cada fila: dos exchanges pueden diferir en precio y volumen.

## Temporalidad

- **Inicial: 1D**, calendario uniforme de 24 h en **UTC** (cripto opera 24/7).
- 4H como extensión posterior; no mezclar muchas temporalidades al inicio.

## Validaciones obligatorias

- Sin velas duplicadas ni huecos (o huecos marcados explícitamente).
- Detección de precios/volúmenes anómalos (volumen 0, saltos imposibles, wicks erróneos).
- Consistencia: `low ≤ open, close ≤ high`.
- Historial mínimo por activo (p. ej. ≥ 2 años) para entrar al universo.
- Versionado del dataset (`Crypto Dataset v1.0`) con fecha de descarga y fuente.

## Almacenamiento

```
data/raw/        # tal como se descargó
data/processed/  # limpio, calendario UTC uniforme
data/features/   # variables derivadas
data/scenarios/  # embeddings, clusters, registros de escenarios
```

## Admisión de monedas y velas de 4H (v2)

- **Admisión:** como el usuario elige sus monedas, el Data Engine genera para cada moneda nueva un informe de historial, calidad y liquidez que alimenta la **revisión de admisión** (módulo 14).
- **4H como apoyo:** además del 1D, se descargan velas de **4H** para resolver el **orden dentro de una vela diaria** cuando una misma vela toca stop y objetivo (módulo 12). El modelo sigue operando en 1D.
- **Monedas reservadas:** se fija y versiona la lista de monedas reservadas (≈5 de 25, estratificadas) **antes** de entrenar (módulo 13).

## Entregable

`Crypto Dataset v1.0` + informe de calidad de datos por activo.

## Riesgos

- Datos de exchanges pequeños poco fiables.
- Tokens con historial corto o manipulación (pump & dump) que distorsionan clusters.
- Cambios de ticker/migraciones de token.
