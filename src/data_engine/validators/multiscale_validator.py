"""Validador de calidad y consistencia multitemporal (V3).

Valida:
1. Integridad temporal en 15M, 1H, 4H, 1D, 3D y 1W (alineación, duplicados y huecos).
2. Consistencia matemática OHLC (low <= open, close <= high; volumen >= 0).
3. Coherencia cruzada entre temporalidades (agregación de 1H vs 4H).
4. Integridad de tasas de funding (timestamps exactos a 00, 08, 16 UTC y rangos plausibles).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


def _interval_bucket_starts(
    index: pd.DatetimeIndex,
    timeframe: str,
    anchor: Optional[pd.Timestamp] = None,
) -> pd.DatetimeIndex:
    if timeframe == "1w":
        if hasattr(index, "day_of_week"):
            day_of_week = index.day_of_week
        else:
            day_of_week = index.dayofweek
        return index - pd.to_timedelta(day_of_week, unit="D")
    if timeframe == "3d":
        grid_anchor = index.min() if anchor is None else pd.Timestamp(anchor)
        grid_anchor = (
            grid_anchor.tz_localize("UTC")
            if grid_anchor.tzinfo is None
            else grid_anchor.tz_convert("UTC")
        )
        periods = (index - grid_anchor) // pd.Timedelta(days=3)
        return grid_anchor + periods * pd.Timedelta(days=3)
    cadence = {
        "15m": "15min",
        "1h": "1h",
        "4h": "4h",
        "1d": "1D",
    }.get(timeframe)
    if cadence is None:
        raise ValueError(f"Temporalidad no soportada: {timeframe}")
    return index.floor(cadence)


class MultiscaleQualityValidator:
    """Valida la consistencia matemática y temporal entre escalas para QuantLab ML V3."""

    def __init__(self, reports_dir: Optional[Path] = None):
        self.reports_dir = reports_dir or (Path(__file__).resolve().parents[3] / "reports" / "data_quality")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def validate_series(
        self,
        symbol: str,
        df: pd.DataFrame,
        timeframe: str = "1h",
    ) -> Dict[str, Any]:
        """Verifica una serie de velas individual en una temporalidad dada."""
        tf = timeframe.lower()
        if tf not in ("15m", "1h", "4h", "1d", "3d", "1w"):
            raise ValueError(f"Temporalidad no soportada: {timeframe}")

        if df.empty:
            return {"symbol": symbol, "timeframe": tf, "status": "FAIL", "reason": "DataFrame vacío"}

        time_col = "date" if "date" in df.columns else ("open_time" if "open_time" in df.columns else None)
        if time_col is None:
            raise KeyError("No se encontró columna de tiempo ('date' o 'open_time')")

        if time_col == "open_time" and np.issubdtype(df[time_col].dtype, np.number):
            dates = pd.to_datetime(df[time_col], unit="ms", utc=True)
        else:
            dates = pd.to_datetime(df[time_col], utc=True)

        # 1. Duplicados temporales
        n_dups = int(dates.duplicated().sum())

        # 2. Rejilla esperada y huecos
        cadences = {
            "15m": pd.Timedelta(minutes=15),
            "1h": pd.Timedelta(hours=1),
            "4h": pd.Timedelta(hours=4),
            "1d": pd.Timedelta(days=1),
            "3d": pd.Timedelta(days=3),
            "1w": pd.Timedelta(days=7),
        }
        cadence = cadences[tf]
        date_index = pd.DatetimeIndex(dates)
        if tf == "3d":
            date_deltas = dates.diff()
            deltas = date_deltas.dropna()
            misaligned_mask = date_deltas.notna() & date_deltas.mod(cadence).ne(pd.Timedelta(0))
            misaligned = int(misaligned_mask.sum())
            missing_count = int(
                ((deltas // cadence) - 1).clip(lower=0).where(
                    deltas.mod(cadence).eq(pd.Timedelta(0)), 0
                ).sum()
            )
        else:
            aligned_dates = _interval_bucket_starts(date_index, tf)
            misaligned_mask = pd.Series(date_index != aligned_dates, index=dates.index)
            misaligned = int(misaligned_mask.sum())
            grid_start = aligned_dates.min()
            grid_end = aligned_dates.max()
            expected_grid = pd.date_range(grid_start, grid_end, freq=cadence)
            missing_count = len(expected_grid.difference(date_index))

        # 3. Consistencia matemática OHLC
        numeric = df[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
        nan_count = int(numeric.isna().sum().sum())
        non_positive = int((numeric[["open", "high", "low", "close"]] <= 0).sum().sum())

        invalid_high = int(((numeric["high"] < numeric["open"]) | (numeric["high"] < numeric["close"])).sum())
        invalid_low = int(((numeric["low"] > numeric["open"]) | (numeric["low"] > numeric["close"])).sum())
        negative_volume = int((numeric["volume"] < 0).sum())
        out_of_order = int((dates.diff().dropna() < pd.Timedelta(0)).sum())
        invalid_observations = (
            numeric.isna().any(axis=1)
            | numeric[["open", "high", "low", "close"]].le(0).any(axis=1)
            | (numeric["high"] < numeric["open"])
            | (numeric["high"] < numeric["close"])
            | (numeric["low"] > numeric["open"])
            | (numeric["low"] > numeric["close"])
            | numeric["volume"].lt(0)
            | dates.duplicated(keep=False)
            | dates.diff().lt(pd.Timedelta(0))
        )
        mismatch_mask = misaligned_mask | invalid_observations
        mismatch_dates = list(
            pd.DatetimeIndex(date_index[mismatch_mask.to_numpy()]).unique().map(
                lambda stamp: stamp.isoformat()
            )
        )

        is_valid = (
            n_dups == 0 and misaligned == 0 and out_of_order == 0
            and missing_count == 0 and nan_count == 0 and non_positive == 0
            and invalid_high == 0 and invalid_low == 0 and negative_volume == 0
        )

        return {
            "symbol": symbol,
            "timeframe": tf,
            "status": "PASS" if is_valid else "WARNING",
            "total_bars": len(df),
            "start_date": str(dates.min()),
            "end_date": str(dates.max()),
            "duplicates": n_dups,
            "misaligned_bars": misaligned,
            "mismatch_dates": mismatch_dates,
            "out_of_order_bars": out_of_order,
            "missing_bars_in_grid": missing_count,
            "nan_values": nan_count,
            "non_positive_prices": non_positive,
            "invalid_high_low": invalid_high + invalid_low,
            "negative_volume": negative_volume,
        }

    def validate_cross_consistency(
        self,
        df_1h: pd.DataFrame,
        df_4h: pd.DataFrame,
        symbol: str,
        tolerance_pct: float = 0.005, # 0.5% margen de tolerancia por fuentes o timestamps
        source_tf: str = "1h",
        target_tf: str = "4h",
    ) -> Dict[str, Any]:
        """Compara OHLCV con el agregado de velas fuente en intervalos completos."""
        if df_1h.empty or df_4h.empty:
            return {"symbol": symbol, "cross_consistency": "SKIPPED", "reason": "Uno o ambos DataFrames vacíos"}

        timeframe_ms = {
            "15m": 15 * 60 * 1000,
            "1h": 60 * 60 * 1000,
            "4h": 4 * 60 * 60 * 1000,
            "1d": 24 * 60 * 60 * 1000,
            "3d": 3 * 24 * 60 * 60 * 1000,
            "1w": 7 * 24 * 60 * 60 * 1000,
        }
        source_tf = source_tf.lower()
        target_tf = target_tf.lower()
        if source_tf not in timeframe_ms or target_tf not in timeframe_ms:
            raise ValueError(f"Temporalidades no soportadas: {source_tf} -> {target_tf}")
        source_ms = timeframe_ms[source_tf]
        target_ms = timeframe_ms[target_tf]
        if source_ms >= target_ms or target_ms % source_ms:
            raise ValueError(f"La temporalidad {source_tf} no puede agregarse a {target_tf}.")

        def _indexed(frame: pd.DataFrame) -> pd.DataFrame:
            result = frame.copy()
            if "date" in result.columns:
                result["dt"] = pd.to_datetime(result["date"], utc=True, errors="raise")
            elif "open_time" in result.columns:
                times = result["open_time"]
                if pd.api.types.is_numeric_dtype(times):
                    result["dt"] = pd.to_datetime(times, unit="ms", utc=True)
                else:
                    result["dt"] = pd.to_datetime(times, utc=True, errors="raise")
            else:
                raise KeyError("No se encontró columna de tiempo ('date' o 'open_time').")
            return result.sort_values("dt").drop_duplicates("dt").set_index("dt")

        source = _indexed(df_1h)
        target = _indexed(df_4h)
        expected_source_bars = target_ms // source_ms
        if target_tf in ("3d", "1w"):
            target_interval = pd.Timedelta(milliseconds=target_ms)
            source_delta = pd.Timedelta(milliseconds=source_ms)
            positions = target.index.searchsorted(source.index, side="right") - 1
            valid = positions >= 0
            labels = pd.DatetimeIndex(
                [target.index[position] for position in positions[valid]]
            )
            source_dates = source.index[valid]
            within_bar = (source_dates - labels) < target_interval
            source_rows = source.iloc[np.flatnonzero(valid)[within_bar]].copy()
            source_rows["_bar_open"] = labels[within_bar]
            source_rows["_source_date"] = source_dates[within_bar]
            grouped = source_rows.groupby("_bar_open", sort=True)
            resampled = grouped.agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                _source_date_min=("_source_date", "min"),
                _source_date_max=("_source_date", "max"),
                _source_date_count=("_source_date", "count"),
            )
            complete = (
                resampled["_source_date_count"].eq(expected_source_bars)
                & resampled["_source_date_min"].eq(resampled.index)
                & resampled["_source_date_max"].eq(
                    resampled.index + target_interval - source_delta
                )
            )
            resampled = resampled.loc[complete, ["open", "high", "low", "close", "volume"]]
        else:
            rule = pd.Timedelta(milliseconds=target_ms)
            resampled = source.resample(rule, closed="left", label="left", origin="epoch").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            })
            source_counts = source["close"].resample(
                rule, closed="left", label="left", origin="epoch"
            ).count()
            resampled = resampled.loc[source_counts == expected_source_bars].dropna()
        common_idx = resampled.index.intersection(target.index)
        if common_idx.empty:
            return {
                "symbol": symbol,
                "cross_consistency": "INSUFFICIENT_COMMON_BARS",
                "common_bars": 0,
                "source_timeframe": source_tf,
                "target_timeframe": target_tf,
            }

        source_agg = resampled.loc[common_idx]
        target_bars = target.loc[common_idx]
        fields = ["open", "high", "low", "close", "volume"]
        differences = pd.DataFrame(index=common_idx)
        for field in fields:
            actual = pd.to_numeric(source_agg[field], errors="coerce")
            expected = pd.to_numeric(target_bars[field], errors="coerce")
            scale = expected.abs().clip(lower=1e-12)
            differences[field] = (actual - expected).abs() / scale
        close_diff_pct = differences["close"]
        mismatch = differences.gt(tolerance_pct).any(axis=1)
        mismatch_count = int(mismatch.sum())

        return {
            "symbol": symbol,
            "cross_consistency": "PASS" if mismatch_count == 0 else "WARNING",
            "source_timeframe": source_tf,
            "target_timeframe": target_tf,
            "common_bars_checked": len(common_idx),
            "mismatched_bars": mismatch_count,
            "mismatch_dates": [stamp.isoformat() for stamp in differences.index[mismatch]],
            "max_close_diff_pct": float(close_diff_pct.max()),
        }

    def validate_funding_rates(
        self,
        symbol: str,
        df_funding: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Comprueba la coherencia de las tasas históricas de funding."""
        if df_funding.empty or "funding_rate" not in df_funding.columns:
            return {"symbol": symbol, "funding_status": "EMPTY"}

        dates = pd.to_datetime(df_funding["date"], utc=True)
        rates = pd.to_numeric(df_funding["funding_rate"], errors="coerce")

        # Comprobar horas exactas de liquidación (00, 08, 16 UTC)
        valid_hours = dates.dt.hour.isin([0, 8, 16]) & (dates.dt.minute == 0)
        off_hour_count = int((~valid_hours).sum())

        # Comprobar límites financieros razonables (|tasa| < 0.05 por 8h)
        extreme_rates = int(((rates < -0.05) | (rates > 0.05)).sum())

        return {
            "symbol": symbol,
            "funding_status": "PASS" if off_hour_count == 0 and extreme_rates == 0 else "WARNING",
            "total_settlements": len(df_funding),
            "off_hour_settlements": off_hour_count,
            "extreme_settlement_rates": extreme_rates,
            "mean_funding_rate": float(rates.mean()),
            "std_funding_rate": float(rates.std()),
        }
