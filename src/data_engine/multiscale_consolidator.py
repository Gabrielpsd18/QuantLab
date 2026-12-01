"""Consolidador multitemporal y gestor de datos de Binance Futures para V3.

Orquesta la ingesta de velas 15M, 1H, 4H, 1D y tasas de funding histórico,
garantizando la integridad temporal y la estructura en disco.
"""

from __future__ import annotations

import logging
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import pandas as pd

from .collectors.binance_futures_collector import BinanceFuturesCollector, INTERVAL_MS
from .validators.multiscale_validator import MultiscaleQualityValidator

logger = logging.getLogger(__name__)

CORE_V3_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "ADAUSDT",
    "XRPUSDT", "AVAXUSDT", "LINKUSDT", "DOGEUSDT", "DOTUSDT",
]

V3_TIMEFRAMES = ("15m", "1h", "4h", "1d", "3d", "1w")

ALL_V3_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "ADAUSDT",
    "XRPUSDT", "AVAXUSDT", "LINKUSDT", "DOGEUSDT", "DOTUSDT",
    "AAVEUSDT", "ALGOUSDT", "ATOMUSDT", "BCHUSDT", "ETCUSDT",
    "FILUSDT", "LTCUSDT", "NEARUSDT", "NEOUSDT", "POLUSDT",
    "TRXUSDT", "UNIUSDT", "VETUSDT", "XLMUSDT", "1000SHIBUSDT",
]


class MultiscaleConsolidator:
    """Consolidador de datos multitemporales y funding para QuantLab ML V3."""

    def __init__(
        self,
        data_root: Optional[Path] = None,
        symbols: Optional[Sequence[str]] = None,
    ):
        self.data_root = data_root or (Path(__file__).resolve().parents[2] / "data")
        self.symbols = list(symbols) if symbols else CORE_V3_SYMBOLS
        self.collector = BinanceFuturesCollector(output_dir=self.data_root)
        self.validator = MultiscaleQualityValidator()

        # Asegurar directorios de destino
        self.raw_futures_dir = self.data_root / "raw" / "futures"
        self.funding_dir = self.data_root / "raw" / "funding"
        self.coverage_manifest_path = self.raw_futures_dir / "download_manifest.json"
        if self.coverage_manifest_path.is_file():
            self.coverage_manifest = json.loads(
                self.coverage_manifest_path.read_text(encoding="utf-8")
            )
        else:
            self.coverage_manifest = {"symbols": {}}
        for tf in V3_TIMEFRAMES:
            (self.raw_futures_dir / tf).mkdir(parents=True, exist_ok=True)
        self.funding_dir.mkdir(parents=True, exist_ok=True)

    def _read_series(
        self,
        path: Path,
        symbol: str,
        timeframe: str,
        allow_unverified: bool = False,
    ) -> pd.DataFrame:
        df = pd.read_parquet(path)
        if df.empty:
            return df
        market_types = (
            set(df["market_type"].dropna().astype(str).str.lower().unique())
            if "market_type" in df.columns
            else set()
        )
        if market_types != {"binance_usdt_m_futures"}:
            message = f"{path} no acredita procedencia Binance USDT-M Futures."
            if allow_unverified:
                logger.warning("%s Se descartará y se descargará nuevamente.", message)
                return pd.DataFrame()
            raise ValueError(message)
        if "interval" in df.columns:
            found = set(df["interval"].dropna().astype(str).str.lower().unique())
            if found and found != {timeframe}:
                message = f"{path} contiene temporalidades {sorted(found)}; se esperaba solo {timeframe}."
                if allow_unverified:
                    logger.warning("%s Se descartará y se descargará nuevamente.", message)
                    return pd.DataFrame()
                raise ValueError(message)
        if "date" not in df.columns:
            if "open_time" not in df.columns:
                raise KeyError(f"No hay columna date ni open_time en {path}.")
            df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        else:
            df["date"] = pd.to_datetime(df["date"], utc=True, errors="raise")
        df["symbol"] = symbol
        df["interval"] = timeframe
        return df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    @staticmethod
    def _merge_series(
        existing: pd.DataFrame,
        downloaded: pd.DataFrame,
        symbol: str,
        timeframe: str,
    ) -> pd.DataFrame:
        frames = [frame for frame in (existing, downloaded) if not frame.empty]
        if not frames:
            return pd.DataFrame()
        merged = pd.concat(frames, ignore_index=True, sort=False)
        if "date" not in merged.columns:
            merged["date"] = pd.to_datetime(merged["open_time"], unit="ms", utc=True)
        else:
            merged["date"] = pd.to_datetime(merged["date"], utc=True, errors="raise")
        merged["symbol"] = symbol
        merged["interval"] = timeframe
        merged["market_type"] = "binance_usdt_m_futures"
        return (
            merged.drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )

    @staticmethod
    def _write_series(df: pd.DataFrame, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.stem}.tmp.parquet")
        try:
            df.to_parquet(temporary, index=False)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _save_coverage(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> None:
        symbols = self.coverage_manifest.setdefault("symbols", {})
        symbol_coverage = symbols.setdefault(symbol, {})
        previous = symbol_coverage.get(timeframe, {})
        if "start_time_ms" in previous:
            start_ms = min(start_ms, previous["start_time_ms"])
        symbol_coverage[timeframe] = {
            "start_time_ms": start_ms,
            "covered_through_ms": max(end_ms, previous.get("covered_through_ms", 0)),
        }
        self.coverage_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.coverage_manifest_path.with_name("download_manifest.tmp.json")
        try:
            temporary.write_text(
                json.dumps(self.coverage_manifest, indent=2),
                encoding="utf-8",
            )
            temporary.replace(self.coverage_manifest_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def fetch_or_load_series(
        self,
        symbol: str,
        download_online: bool = False,
        page_size: int = 1500,
        start_time_ms: int = 0,
        end_time_ms: Optional[int] = None,
        timeframes: Optional[Sequence[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Obtiene series USDT-M Futures sin mezclar datos spot ni renombrar temporalidades."""
        series_by_tf: Dict[str, pd.DataFrame] = {}

        requested_timeframes = tuple(timeframes) if timeframes is not None else V3_TIMEFRAMES
        unsupported = set(requested_timeframes).difference(V3_TIMEFRAMES)
        if unsupported:
            raise ValueError(f"Temporalidades V3 no soportadas: {sorted(unsupported)}")
        for tf in requested_timeframes:
            dest = self.raw_futures_dir / tf / f"{symbol}.parquet"
            existing = (
                self._read_series(dest, symbol, tf, allow_unverified=download_online)
                if dest.is_file()
                else pd.DataFrame()
            )
            if download_online:
                fetch_start_ms = start_time_ms
                now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
                effective_end_ms = min(end_time_ms if end_time_ms is not None else now_ms, now_ms)
                recorded = (
                    self.coverage_manifest.get("symbols", {})
                    .get(symbol, {})
                    .get(tf, {})
                )
                if (
                    start_time_ms == 0
                    and recorded.get("start_time_ms") == 0
                    and not existing.empty
                ):
                    latest_open = int(existing["open_time"].max())
                    fetch_start_ms = max(
                        0,
                        latest_open + INTERVAL_MS[tf],
                    )

                if fetch_start_ms <= effective_end_ms:
                    downloaded = self.collector.fetch_klines_history(
                        symbol,
                        interval=tf,
                        start_time_ms=fetch_start_ms,
                        end_time_ms=effective_end_ms,
                        page_size=page_size,
                    )
                else:
                    downloaded = pd.DataFrame()
                merged = self._merge_series(existing, downloaded, symbol, tf)
                if not merged.empty:
                    self._write_series(merged, dest)
                    series_by_tf[tf] = merged
                    self._save_coverage(symbol, tf, start_time_ms, effective_end_ms)
                    logger.info(
                        "%s %s: %s velas (%s a %s)",
                        symbol,
                        tf,
                        f"{len(merged):,}",
                        merged["date"].min(),
                        merged["date"].max(),
                    )
            elif not existing.empty:
                series_by_tf[tf] = existing

        return series_by_tf

    def fetch_or_load_funding(
        self,
        symbol: str,
        dates: Sequence[pd.Timestamp],
        download_online: bool = False,
    ) -> pd.DataFrame:
        """Obtiene o sintetiza el historial de funding rates para el activo."""
        funding_file = self.funding_dir / f"{symbol}_funding.csv"

        if download_online:
            df_funding = self.collector.fetch_funding_history(symbol)
            if not df_funding.empty:
                funding_file.parent.mkdir(parents=True, exist_ok=True)
                df_funding.to_csv(funding_file, index=False)
                return df_funding
            logger.warning("%s: Binance no devolvió historial de funding; no se sintetizará en modo online.", symbol)
            return pd.DataFrame(columns=["date", "symbol", "funding_rate"])

        # Fallback local o archivo existente
        if funding_file.is_file():
            df_funding = pd.read_csv(funding_file)
            df_funding["date"] = pd.to_datetime(
                df_funding["date"], format="mixed", utc=True, errors="raise"
            )
            return df_funding

        df_funding = self.collector.load_or_synthesize_funding(symbol, dates)
        df_funding.to_csv(funding_file, index=False)
        return df_funding

    def process_and_validate_all(
        self,
        download_online: bool = False,
        page_size: int = 1500,
        start_time_ms: int = 0,
        end_time_ms: Optional[int] = None,
        timeframes: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Procesa, valida y consolida todos los símbolos del universo V3."""
        summary_results = []

        for sym in self.symbols:
            series = self.fetch_or_load_series(
                sym,
                download_online=download_online,
                page_size=page_size,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                timeframes=timeframes,
            )
            if not series:
                summary_results.append({
                    "symbol": sym,
                    "status": "NO_DATA",
                    "timeframes": {},
                    "cross_checks": {},
                    "funding_status": "N/A",
                    "total_funding_points": 0,
                })
                continue

            daily_dates = series.get("1d", pd.DataFrame()).get("date", pd.Series(dtype="datetime64[ns, UTC]"))
            funding_df = self.fetch_or_load_funding(
                sym,
                pd.to_datetime(daily_dates, utc=True).tolist(),
                download_online=download_online,
            )

            # Validar temporalidades
            validations = {
                tf: self.validator.validate_series(sym, frame, tf)
                for tf, frame in series.items()
            }
            val_funding = self.validator.validate_funding_rates(sym, funding_df)
            cross_checks = {
                f"{source}_to_{target}": self.validator.validate_cross_consistency(
                    series[source], series[target], sym, source_tf=source, target_tf=target
                )
                for source, target in (
                    ("15m", "1h"), ("1h", "4h"), ("4h", "1d"),
                    ("1d", "3d"), ("1d", "1w"),
                )
                if source in series and target in series
            }

            cross_statuses = [item["cross_consistency"] for item in cross_checks.values()]
            expected_timeframes = set(timeframes) if timeframes is not None else set(V3_TIMEFRAMES)
            if not expected_timeframes.issubset(series):
                status = "INCOMPLETE_TIMEFRAMES"
            elif any(item["status"] != "PASS" for item in validations.values()) or any(
                result not in ("PASS", "INSUFFICIENT_COMMON_BARS")
                for result in cross_statuses
            ):
                status = "WARNING"
            else:
                status = "OK"

            summary_results.append({
                "symbol": sym,
                "status": status,
                "timeframes": validations,
                "cross_checks": cross_checks,
                "funding_status": val_funding.get("funding_status"),
                "total_funding_points": val_funding.get("total_settlements"),
            })

        return {
            "requested_symbols": len(self.symbols),
            "consolidated_symbols": sum(item["status"] != "NO_DATA" for item in summary_results),
            "details": summary_results,
        }
