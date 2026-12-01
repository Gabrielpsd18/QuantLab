"""Colector de datos de Binance USDT-M Futures para QuantLab ML (V3).

Descarga:
1. Velas multitemporales (15m, 1h, 4h, 1d, 3d, 1w) desde /fapi/v1/klines
2. Tasas de funding históricas desde /fapi/v1/fundingRate
3. Modo offline de fallback que utiliza los datos existentes para pruebas locales.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Sequence
import pandas as pd
import requests

FAPI_ENDPOINTS = [
    "https://fapi.binance.com",
    "https://fapi1.binance.com",
    "https://fapi2.binance.com",
    "https://fapi3.binance.com",
]

INTERVAL_MS = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
    "3d": 3 * 24 * 60 * 60 * 1000,
    "1w": 7 * 24 * 60 * 60 * 1000,
}

FUTURES_KLINES_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]


class BinanceFuturesCollector:
    """Descargador de velas y tasas de funding de Binance USDT-M Futures."""

    def __init__(
        self,
        base_urls: Optional[List[str]] = None,
        output_dir: Optional[Path] = None,
    ):
        self.base_urls = base_urls or FAPI_ENDPOINTS
        self.output_dir = output_dir or (Path(__file__).resolve().parents[3] / "data")
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "QuantLab-ML-V3/1.0",
            "Accept": "application/json",
        })

    def _get(self, path: str, params: dict, timeout: int = 10) -> Optional[dict | list]:
        last_error: Optional[Exception] = None
        for attempt in range(3):
            retry_after = 0.0
            for base in self.base_urls:
                url = f"{base}{path}"
                try:
                    res = self.session.get(url, params=params, timeout=timeout)
                except requests.RequestException as err:
                    last_error = err
                    continue

                if res.status_code == 200:
                    return res.json()
                if res.status_code in (418, 429, 500, 502, 503, 504):
                    last_error = RuntimeError(
                        f"Binance {path} respondió HTTP {res.status_code}: {res.text[:200]}"
                    )
                    try:
                        retry_after = max(retry_after, float(res.headers.get("Retry-After", 0)))
                    except (TypeError, ValueError):
                        pass
                    continue
                raise RuntimeError(
                    f"Binance {path} respondió HTTP {res.status_code}: {res.text[:200]}"
                )

            if attempt < 2:
                time.sleep(min(max(retry_after, 0.5 * (2 ** attempt)), 30.0))

        raise RuntimeError(f"No se pudo consultar Binance {path}: {last_error}") from last_error

    def fetch_klines(
        self,
        symbol: str,
        interval: str = "1h",
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Descarga velas desde /fapi/v1/klines."""
        if interval not in INTERVAL_MS:
            raise ValueError(f"Temporalidad no soportada: {interval}")
        if not 1 <= limit <= 1500:
            raise ValueError("limit debe estar entre 1 y 1500 velas.")

        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms

        raw = self._get("/fapi/v1/klines", params)
        if not raw:
            return pd.DataFrame()

        df = pd.DataFrame(raw, columns=FUTURES_KLINES_COLUMNS)
        df["open_time"] = pd.to_numeric(df["open_time"], errors="raise").astype("int64")
        df["close_time"] = pd.to_numeric(df["close_time"], errors="raise").astype("int64")
        df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        numeric_cols = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["trades_count"] = pd.to_numeric(df["trades_count"], errors="coerce").fillna(0).astype("int64")
        df["symbol"] = symbol
        df["interval"] = interval
        df["market_type"] = "binance_usdt_m_futures"
        return df.drop(columns=["ignore"])

    def fetch_klines_history(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int = 0,
        end_time_ms: Optional[int] = None,
        page_size: int = 1500,
    ) -> pd.DataFrame:
        """Descarga todo el historial disponible con paginación temporal."""
        if interval not in INTERVAL_MS:
            raise ValueError(f"Temporalidad no soportada: {interval}")
        if not 1 <= page_size <= 1500:
            raise ValueError("page_size debe estar entre 1 y 1500 velas.")

        now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
        end_ms = min(end_time_ms if end_time_ms is not None else now_ms, now_ms)
        cursor = max(int(start_time_ms), 0)
        if cursor > end_ms:
            raise ValueError("start_time_ms debe ser anterior o igual a end_time_ms.")

        batches = []
        interval_ms = INTERVAL_MS[interval]
        while cursor <= end_ms:
            batch = self.fetch_klines(
                symbol,
                interval=interval,
                start_time_ms=cursor,
                end_time_ms=end_ms,
                limit=page_size,
            )
            if batch.empty:
                break

            opens = pd.to_numeric(batch["open_time"], errors="raise")
            closes = pd.to_numeric(batch["close_time"], errors="raise")
            batch = batch.loc[(opens >= cursor) & (opens <= end_ms) & (closes <= end_ms)].copy()
            if batch.empty:
                break
            batches.append(batch)

            last_open = int(batch["open_time"].max())
            next_cursor = last_open + interval_ms
            if next_cursor <= cursor:
                raise RuntimeError(f"La paginación de {symbol} {interval} no avanzó.")
            if len(batch) < page_size:
                break
            cursor = next_cursor
            time.sleep(0.25)

        if not batches:
            return pd.DataFrame()
        return (
            pd.concat(batches, ignore_index=True)
            .drop_duplicates(subset=["open_time"], keep="last")
            .sort_values("open_time")
            .reset_index(drop=True)
        )

    def fetch_funding_history(
        self,
        symbol: str,
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Descarga el historial completo de funding, paginando cada 1000 liquidaciones."""
        if not 1 <= limit <= 1000:
            raise ValueError("limit debe estar entre 1 y 1000 liquidaciones.")
        now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
        end_ms = min(end_time_ms if end_time_ms is not None else now_ms, now_ms)
        cursor = max(int(start_time_ms or 0), 0)
        batches = []

        while cursor <= end_ms:
            params = {"symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": limit}
            raw = self._get("/fapi/v1/fundingRate", params)
            if not raw:
                break
            batch = pd.DataFrame(raw)
            if batch.empty or "fundingTime" not in batch.columns:
                break
            batch["fundingTime"] = pd.to_numeric(batch["fundingTime"], errors="raise").astype("int64")
            batch = batch.loc[(batch["fundingTime"] >= cursor) & (batch["fundingTime"] <= end_ms)]
            if batch.empty:
                break
            batches.append(batch)
            next_cursor = int(batch["fundingTime"].max()) + 1
            if next_cursor <= cursor:
                raise RuntimeError(f"La paginación del funding de {symbol} no avanzó.")
            if len(batch) < limit:
                break
            cursor = next_cursor
            time.sleep(0.1)

        if not batches:
            return pd.DataFrame()

        df = pd.concat(batches, ignore_index=True).drop_duplicates(subset=["fundingTime"])
        df["date"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
        df["funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
        df["symbol"] = symbol
        return df[["date", "symbol", "funding_rate"]].sort_values("date").reset_index(drop=True)

    def load_or_synthesize_funding(
        self,
        symbol: str,
        dates: Sequence[pd.Timestamp],
    ) -> pd.DataFrame:
        """Carga funding histórico local o genera aproximación de régimen si no hay red."""
        funding_dir = self.output_dir / "raw" / "funding"
        funding_file = funding_dir / f"{symbol}_funding.csv"

        if funding_file.is_file():
            df = pd.read_csv(funding_file)
            df["date"] = pd.to_datetime(
                df["date"], format="mixed", utc=True, errors="raise"
            )
            return df

        # Fallback local determinista: genera timestamps de liquidación cada 8h (00, 08, 16 UTC)
        funding_times = [
            dt for dt in dates
            if dt.hour in (0, 8, 16) and dt.minute == 0
        ]
        if not funding_times:
            # Crear cuadrícula básica a partir de min y max
            if len(dates) > 0:
                min_dt = pd.Timestamp(dates[0]).floor("D")
                max_dt = pd.Timestamp(dates[-1]).ceil("D")
                funding_times = list(pd.date_range(min_dt, max_dt, freq="8h", tz="UTC"))

        records = [
            {"date": dt, "symbol": symbol, "funding_rate": 0.00010}  # Tasa base 0.01%
            for dt in funding_times
        ]
        df_synth = pd.DataFrame(records)
        return df_synth
