"""Colector de datos de Binance para QuantLab ML (motor de datos cripto).

Descarga velas 1D y 4H desde Binance Spot y conserva la procedencia en disco.
"""

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import requests

SUPPORTED_INTERVALS = {"1d": 86_400_000, "4h": 14_400_000}

DEFAULT_ENDPOINTS = [
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
]

# Universo oficial de 25 criptomonedas principales
CORE_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "LTCUSDT", "NEOUSDT",
    "ADAUSDT", "XRPUSDT", "TRXUSDT", "XLMUSDT", "ETCUSDT",
    "VETUSDT", "LINKUSDT", "MATICUSDT", "POLUSDT", "ATOMUSDT",
    "ALGOUSDT", "BCHUSDT", "DOGEUSDT", "DOTUSDT", "SOLUSDT",
    "AVAXUSDT", "UNIUSDT", "FILUSDT", "AAVEUSDT", "NEARUSDT",
    "SHIBUSDT",
]

# Monedas para análisis de sesgo de supervivencia (colapsadas, delistadas o caída extrema)
SURVIVORSHIP_BIAS_SYMBOLS = [
    "LUNCUSDT",  # Terra Luna Classic (colapso mayo 2022)
    "FTTUSDT",   # FTX Token (colapso nov 2022 / delistada)
    "EOSUSDT",   # EOS (caída estructural histórica desde top 5)
    "SRMUSDT",   # Serum (ecosistema FTX/Solana, delistada)
    "WTCUSDT",   # Waltonchain (histórica de 2017, delistada)
]

KLINES_COLUMNS = [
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


class BinanceDataCollector:
    """Descargador de datos históricos de Binance Spot."""

    def __init__(
        self,
        base_urls: Optional[List[str]] = None,
        raw_output_dir: Optional[Path] = None,
        max_cutoff_date: str = "2025-12-31 23:59:59",
    ):
        self.base_urls = base_urls or DEFAULT_ENDPOINTS
        self.raw_output_dir = raw_output_dir or (Path(__file__).resolve().parents[3] / "data" / "raw" / "crypto")
        self.raw_output_dir.mkdir(parents=True, exist_ok=True)
        self.cutoff_dt = datetime.fromisoformat(max_cutoff_date).replace(tzinfo=timezone.utc)
        self.cutoff_ms = int(self.cutoff_dt.timestamp() * 1000)
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "QuantLab-ML-Research/1.0",
            "Accept": "application/json",
        })

    def _request_klines(
        self,
        symbol: str,
        start_time: int,
        limit: int = 1000,
        interval: str = "1d",
    ) -> List[list]:
        """Realiza una petición a la API de Binance rotando endpoints en caso de error."""
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"Intervalo no soportado: {interval}")
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_time,
            "limit": limit,
        }

        last_error = None
        for base_url in self.base_urls:
            url = f"{base_url}/api/v3/klines"
            try:
                resp = self.session.get(url, params=params, timeout=12)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 429:
                    print(f" [!] Rate limit (429) alcanzado en {base_url}. Esperando 5 segundos...")
                    time.sleep(5)
                elif resp.status_code == 400:
                    # Símbolo no existente o parámetro inválido
                    return []
                else:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:100]}"
            except Exception as e:
                last_error = str(e)
                time.sleep(0.5)

        raise RuntimeError(f"Error descargando {symbol} desde todos los endpoints: {last_error}")

    def download_symbol(
        self,
        symbol: str,
        save_raw: bool = True,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Descarga el historial completo de un símbolo para un intervalo soportado.

        Normaliza timestamps de milisegundos o microsegundos y añade metadatos.
        """
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"Intervalo no soportado: {interval}")

        print(f"[*] Descargando {symbol} ({interval}) desde Binance Spot...")
        all_rows = []
        next_start_time = 0
        download_time_iso = datetime.now(timezone.utc).isoformat()

        while True:
            batch = self._request_klines(
                symbol,
                start_time=next_start_time,
                limit=1000,
                interval=interval,
            )
            if not batch:
                break

            all_rows.extend(batch)

            last_open_time = int(batch[-1][0])
            if last_open_time > 10**14:
                last_open_time //= 1000

            # Si ya superamos el corte de fecha, terminamos
            if last_open_time >= self.cutoff_ms:
                break

            # Avanzamos al siguiente ms
            next_start_time = last_open_time + 1

            if len(batch) < 1000:
                # Ya no hay más registros históricos disponibles
                break

            # Pequeña pausa de cortesía para no superar el límite de solicitudes
            time.sleep(0.05)

        if not all_rows:
            print(f" [!] No se encontraron datos para {symbol}")
            return pd.DataFrame()

        df = pd.DataFrame(all_rows, columns=KLINES_COLUMNS)

        # Normalizar timestamps (manejo explícito de ms vs us)
        def _normalize_ts(ts_val):
            val = int(ts_val)
            return val // 1000 if val > 10**14 else val

        df["open_time"] = df["open_time"].apply(_normalize_ts)
        df["close_time"] = df["close_time"].apply(_normalize_ts)

        # La fecha 4H conserva la hora para distinguir velas del mismo día.
        date_format = "%Y-%m-%d" if interval == "1d" else "%Y-%m-%dT%H:%M:%SZ"
        df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime(date_format)

        # Conversión de tipos numéricos
        numeric_cols = [
            "open", "high", "low", "close", "volume",
            "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["trades_count"] = pd.to_numeric(df["trades_count"], errors="coerce").fillna(0).astype("int64")

        # Excluir velas todavía abiertas en el instante de corte.
        df = df[df["close_time"] <= self.cutoff_ms].copy()

        # Descartar columna 'ignore'
        if "ignore" in df.columns:
            df = df.drop(columns=["ignore"])

        # Metadatos de auditoría y procedencia
        df["exchange"] = "binance"
        df["symbol"] = symbol
        df["interval"] = interval
        df["download_date_utc"] = download_time_iso

        # Eliminar posibles duplicados por open_time
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)

        if save_raw and not df.empty:
            out_dir = self.raw_output_dir if interval == "1d" else self.raw_output_dir / interval
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{symbol}.csv"
            df.to_csv(out_file, index=False)
            start_d = df['date'].iloc[0]
            end_d = df['date'].iloc[-1]
            print(f" [✓] {symbol}: {len(df)} velas guardadas en {out_file.name} [{start_d} → {end_d}]")

        return df

    def download_all(
        self,
        symbols: Optional[List[str]] = None,
        include_survivorship_cases: bool = True,
        interval: str = "1d",
    ) -> Dict[str, pd.DataFrame]:
        """Descarga todos los símbolos del universo para un intervalo."""
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"Intervalo no soportado: {interval}")
        target_symbols = list(symbols or CORE_SYMBOLS)
        if include_survivorship_cases:
            for s in SURVIVORSHIP_BIAS_SYMBOLS:
                if s not in target_symbols:
                    target_symbols.append(s)

        print(f"==================================================")
        print(f"[*] INICIANDO DESCARGA CRYPTO DATASET v1.0 ({interval})")
        print(f"[*] Total símbolos a procesar: {len(target_symbols)}")
        print(f"[*] Fecha de corte oficial: {self.cutoff_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"[*] Directorio de destino: {self.raw_output_dir}")
        print(f"==================================================")

        results = {}
        failures = []
        for sym in target_symbols:
            try:
                results[sym] = self.download_symbol(sym, interval=interval)
            except Exception as e:
                print(f" [X] Error descargando {sym}: {e}")
                failures.append(f"{sym}: {e}")

        if failures:
            raise RuntimeError(
                f"Falló la descarga de {len(failures)} símbolos ({interval}): "
                + "; ".join(failures)
            )
        print(f"\n[✓] Descarga finalizada: {len(results)} símbolos procesados.\n")
        return results


if __name__ == "__main__":
    collector = BinanceDataCollector()
    collector.download_all()
