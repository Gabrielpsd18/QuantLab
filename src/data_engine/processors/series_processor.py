"""Procesador y normalizador de series temporales cripto (motor de datos cripto).

Se encarga de:
1. Unificar las series de Polygon (MATICUSDT y POLUSDT) registrando el cambio de ticker.
2. Garantizar un calendario UTC 24/7 uniforme sin huecos (reindexación diaria).
3. Aplicar los cortes oficiales:
   - Historial completo disponible hasta 2025-12-31.
   - Dataset v1.0 para modelado: 2018-01-01 → 2025-12-31 (o fecha de listado si es posterior).
4. Procesar velas 4H por separado, sin imputar barras ausentes.
5. Guardar los conjuntos procesados e inventarios separados por intervalo.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class CryptoSeriesProcessor:
    """Procesa series diarias y velas 4H de criptomonedas."""

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
        v1_start_date: str = "2018-01-01",
        cutoff_date: str = "2025-12-31",
    ):
        self.raw_dir = raw_dir or (Path(__file__).resolve().parents[3] / "data" / "raw" / "crypto")
        self.processed_dir = processed_dir or (Path(__file__).resolve().parents[3] / "data" / "processed" / "crypto")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.v1_start_date = v1_start_date
        self.cutoff_date = cutoff_date

    def unify_polygon_series(
        self,
        save_raw: bool = True,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Une MATICUSDT y POLUSDT en una única serie continua para Polygon.

        Registra la transición histórica de MATIC a POL (septiembre 2024).
        """
        if interval not in ("1d", "4h"):
            raise ValueError(f"Intervalo no soportado: {interval}")
        source_dir = self.raw_dir if interval == "1d" else self.raw_dir / "4h"
        matic_path = source_dir / "MATICUSDT.csv"
        pol_path = source_dir / "POLUSDT.csv"

        if not matic_path.exists():
            raise FileNotFoundError(f"No se encontró {matic_path}")
        if not pol_path.exists():
            raise FileNotFoundError(f"No se encontró {pol_path}")

        df_matic = pd.read_csv(matic_path)
        df_pol = pd.read_csv(pol_path)

        df_matic["original_ticker"] = "MATIC"
        df_pol["original_ticker"] = "POL"

        # MATIC finalizó operaciones en spot alrededor del 2024-09-10
        # POL inició operaciones el 2024-09-13
        # Concatenamos y ordenamos cronológicamente
        df_polygon = pd.concat([df_matic, df_pol], ignore_index=True)
        df_polygon = df_polygon.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        df_polygon["symbol"] = "POLYGON_USDT"
        df_polygon["asset_name"] = "Polygon"

        if save_raw:
            out_file = source_dir / "POLYGON_USDT.csv"
            df_polygon.to_csv(out_file, index=False)
            print(f" [✓] Polygon ({interval}): MATIC y POL unificados en {out_file.name} ({len(df_polygon)} velas)")

        return df_polygon

    def process_intraday_symbol_series(
        self,
        symbol: str,
        df: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, Dict]:
        """Limpia velas 4H sin rellenar huecos para preservar la secuencia observada."""
        raw_intraday_dir = self.raw_dir / "4h"
        if df is None:
            csv_path = raw_intraday_dir / f"{symbol}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Archivo 4H raw no encontrado: {csv_path}")
            df = pd.read_csv(csv_path)

        if df.empty:
            raise ValueError(f"No hay velas 4H para {symbol}")

        result = df.copy()
        if "open_time" in result.columns:
            open_time = pd.to_numeric(result["open_time"], errors="raise")
            unit = "us" if open_time.abs().max() > 10**14 else "ms"
            timestamps = pd.to_datetime(open_time, unit=unit, utc=True)
        else:
            timestamps = pd.to_datetime(result["date"], utc=True, errors="raise")

        result["date"] = timestamps.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        result["open_time"] = (
            timestamps.dt.tz_convert(None).astype("datetime64[ns]").astype("int64") // 10**6
        )
        result = (
            result.sort_values("open_time")
            .drop_duplicates(subset=["open_time"])
            .reset_index(drop=True)
        )

        cutoff_end = (
            pd.Timestamp(self.cutoff_date, tz="UTC")
            + pd.Timedelta(days=1)
            - pd.Timedelta(milliseconds=1)
        )
        result = result[pd.to_datetime(result["date"], utc=True) <= cutoff_end].copy()
        if result.empty:
            raise ValueError(f"No hay velas 4H de {symbol} dentro del corte configurado")

        observed = pd.DatetimeIndex(pd.to_datetime(result["date"], utc=True))
        expected = pd.date_range(
            start=observed.min().floor("4h"),
            end=observed.max().floor("4h"),
            freq="4h",
        )
        missing_intervals = len(expected.difference(observed))
        off_grid_intervals = int((observed != observed.floor("4h")).sum())

        result["symbol"] = symbol
        result["exchange"] = "binance"
        result["interval"] = "4h"

        out_dir = self.processed_dir / "4h"
        out_dir.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_dir / f"{symbol}_4h_processed.csv", index=False)

        metadata = {
            "symbol": symbol,
            "interval": "4h",
            "first_available_timestamp_utc": observed.min().isoformat(),
            "last_available_timestamp_utc": observed.max().isoformat(),
            "raw_candles_count": len(df),
            "processed_candles_count": len(result),
            "expected_intervals": len(expected),
            "missing_intervals_count": missing_intervals,
            "off_grid_intervals_count": off_grid_intervals,
        }
        return result, metadata

    def process_symbol_series(
        self,
        symbol: str,
        df: Optional[pd.DataFrame] = None,
        enforce_v1_start: bool = True,
    ) -> Tuple[pd.DataFrame, Dict]:
        """Limpia, reindexa a un calendario diario uniforme UTC y genera metadatos."""
        if df is None:
            csv_path = self.raw_dir / f"{symbol}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Archivo raw no encontrado: {csv_path}")
            df = pd.read_csv(csv_path)

        if df.empty:
            return pd.DataFrame(), {"error": "Empty dataframe"}

        # Asegurar columna de fecha
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.strftime("%Y-%m-%d")
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

        first_avail_date = df["date"].iloc[0]
        last_avail_date = df["date"].iloc[-1]
        raw_count = len(df)

        # Determinar fecha de inicio según si se exige corte v1.0 (2018-01-01) o se toma el listado
        start_date = max(self.v1_start_date, first_avail_date) if enforce_v1_start else first_avail_date
        end_date = min(self.cutoff_date, last_avail_date)

        # Generar calendario diario continuo 24/7 en UTC
        all_dates = pd.date_range(start=start_date, end=end_date, freq="D", tz="UTC").strftime("%Y-%m-%d")
        expected_days = len(all_dates)

        # Reindexar sobre el calendario continuo
        df_reindexed = df.set_index("date").reindex(all_dates)
        missing_days = df_reindexed["close"].isna().sum()

        # Tratamiento de días sin cotización (ej. suspensión temporal, mantenimiento de exchange o migración)
        # Se rellena el precio con el último conocido (ffill) y volumen en 0
        df_reindexed["is_imputed_gap"] = df_reindexed["close"].isna().astype(int)
        
        # Para precios: forward fill del cierre previo
        price_cols = ["open", "high", "low", "close"]
        for col in price_cols:
            df_reindexed[col] = df_reindexed[col].ffill().bfill()

        # Para volúmenes y trades: 0 en días de interrupción
        vol_cols = ["volume", "quote_volume", "trades_count", "taker_buy_base_volume", "taker_buy_quote_volume"]
        for col in vol_cols:
            if col in df_reindexed.columns:
                df_reindexed[col] = df_reindexed[col].fillna(0)

        # Asegurar metadatos constantes
        df_reindexed["symbol"] = symbol
        df_reindexed["exchange"] = "binance"
        df_reindexed["interval"] = "1d"
        df_reindexed.index.name = "date"
        df_processed = df_reindexed.reset_index()

        # Recalcular open_time si quedó nulo
        df_processed["open_time"] = pd.to_datetime(df_processed["date"], utc=True).astype("int64") // 10**6
        df_processed["close_time"] = df_processed["open_time"] + (86400 * 1000 - 1)

        metadata = {
            "symbol": symbol,
            "first_available_date": first_avail_date,
            "last_available_date": last_avail_date,
            "dataset_v1_start": start_date,
            "dataset_v1_end": end_date,
            "raw_candles_count": raw_count,
            "v1_candles_count": len(df_processed),
            "expected_days": expected_days,
            "missing_gaps_count": int(missing_days),
            "gap_percentage": round((missing_days / expected_days) * 100, 3) if expected_days > 0 else 0.0,
        }

        # Guardar en processed
        out_path = self.processed_dir / f"{symbol}_processed.csv"
        df_processed.to_csv(out_path, index=False)

        return df_processed, metadata

    def process_all(
        self,
        symbols: Optional[List[str]] = None,
        unify_polygon: bool = True,
    ) -> Tuple[Dict[str, pd.DataFrame], List[Dict]]:
        """Procesa todas las criptomonedas del directorio raw."""
        if unify_polygon:
            try:
                self.unify_polygon_series()
            except Exception as e:
                print(f" [!] Advertencia al unificar Polygon: {e}")

        # Listar archivos CSV en raw
        raw_files = list(self.raw_dir.glob("*.csv"))
        target_symbols = symbols or [f.stem for f in raw_files]

        # Si tenemos MATIC y POL por separado pero ya unificamos POLYGON_USDT,
        # evitamos procesarlos como activos aislados en el universo final
        if "POLYGON_USDT" in target_symbols:
            if "MATICUSDT" in target_symbols:
                target_symbols.remove("MATICUSDT")
            if "POLUSDT" in target_symbols:
                target_symbols.remove("POLUSDT")

        print(f"==================================================")
        print(f"[*] INICIANDO PROCESAMIENTO Y NORMALIZACIÓN TEMPORAL")
        print(f"[*] Total símbolos a procesar: {len(target_symbols)}")
        print(f"[*] Período oficial Dataset v1.0: {self.v1_start_date} → {self.cutoff_date}")
        print(f"[*] Destino: {self.processed_dir}")
        print(f"==================================================")

        processed_dfs = {}
        inventory = []
        failures = []

        for sym in target_symbols:
            try:
                df_p, meta = self.process_symbol_series(sym)
                processed_dfs[sym] = df_p
                inventory.append(meta)
                print(f" [✓] {sym}: {meta['v1_candles_count']} velas [{meta['dataset_v1_start']} → {meta['dataset_v1_end']}] (Gaps: {meta['missing_gaps_count']})")
            except Exception as e:
                print(f" [X] Error procesando {sym}: {e}")
                failures.append(f"{sym}: {e}")

        # Guardar inventario consolidado
        inv_df = pd.DataFrame(inventory)
        inv_path = self.processed_dir / "dataset_v1_inventory.csv"
        inv_df.to_csv(inv_path, index=False)
        print(f"\n[✓] Inventario del Dataset v1.0 guardado en: {inv_path}\n")

        if failures:
            raise RuntimeError("Falló el procesamiento de algunas series diarias: " + "; ".join(failures))
        if not inventory:
            raise RuntimeError(f"No hay series diarias para procesar en {self.raw_dir}")
        return processed_dfs, inventory

    def process_intraday_all(
        self,
        symbols: Optional[List[str]] = None,
        unify_polygon: bool = True,
    ) -> Tuple[Dict[str, pd.DataFrame], List[Dict]]:
        """Procesa 4H sin imputar barras ausentes y guarda un inventario separado."""
        raw_intraday_dir = self.raw_dir / "4h"
        if not raw_intraday_dir.exists():
            raise FileNotFoundError(f"No se encontró el directorio de velas 4H: {raw_intraday_dir}")

        if unify_polygon:
            matic_path = raw_intraday_dir / "MATICUSDT.csv"
            pol_path = raw_intraday_dir / "POLUSDT.csv"
            if matic_path.exists() and pol_path.exists():
                self.unify_polygon_series(interval="4h")

        raw_files = list(raw_intraday_dir.glob("*.csv"))
        target_symbols = list(symbols) if symbols is not None else [f.stem for f in raw_files]
        if "POLYGON_USDT" in target_symbols:
            target_symbols = [s for s in target_symbols if s not in ("MATICUSDT", "POLUSDT")]

        processed_dfs = {}
        inventory = []
        failures = []
        for symbol in target_symbols:
            try:
                data, metadata = self.process_intraday_symbol_series(symbol)
                processed_dfs[symbol] = data
                inventory.append(metadata)
            except (FileNotFoundError, ValueError, KeyError) as exc:
                failures.append(f"{symbol}: {exc}")

        if failures:
            raise RuntimeError("Falló el procesamiento de algunas series 4H: " + "; ".join(failures))
        if not inventory:
            raise RuntimeError(f"No hay series 4H para procesar en {raw_intraday_dir}")

        inventory_path = self.processed_dir / "dataset_4h_inventory.csv"
        pd.DataFrame(inventory).to_csv(inventory_path, index=False)
        print(f"[✓] Inventario 4H guardado en: {inventory_path}")
        return processed_dfs, inventory


if __name__ == "__main__":
    processor = CryptoSeriesProcessor()
    processor.process_all()
