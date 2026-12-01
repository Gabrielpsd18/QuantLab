"""Generate data-history, quality, and liquidity evidence for new assets."""

from pathlib import Path
import re
from typing import Dict, Optional
import numpy as np
import pandas as pd

from .quality_validator import CryptoQualityValidator


class CoinAdmissionReporter:
    """Prepare a review report; final admission decisions belong to module 14."""

    def __init__(
        self,
        processed_dir: Optional[Path] = None,
        reports_dir: Optional[Path] = None,
        longest_window_days: int = 120,
        required_history_after_warmup_days: int = 540,
        liquidity_window_days: int = 90,
        minimum_median_quote_volume_usdt: Optional[float] = None,
    ):
        project_root = Path(__file__).resolve().parents[3]
        self.processed_dir = processed_dir or project_root / "data" / "processed" / "crypto"
        self.reports_dir = reports_dir or project_root / "reports" / "data_quality" / "coin_admission"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        if longest_window_days <= 0 or required_history_after_warmup_days <= 0:
            raise ValueError("Los umbrales de historial deben ser positivos")
        if liquidity_window_days <= 0:
            raise ValueError("La ventana de liquidez debe ser positiva")
        if minimum_median_quote_volume_usdt is not None and minimum_median_quote_volume_usdt < 0:
            raise ValueError("El umbral de liquidez no puede ser negativo")

        self.longest_window_days = longest_window_days
        self.required_history_after_warmup_days = required_history_after_warmup_days
        self.liquidity_window_days = liquidity_window_days
        self.minimum_median_quote_volume_usdt = minimum_median_quote_volume_usdt

    def analyze(
        self,
        symbol: str,
        daily_path: Optional[Path] = None,
        intraday_path: Optional[Path] = None,
    ) -> Dict:
        if not re.fullmatch(r"[A-Z0-9_]{2,30}", symbol):
            raise ValueError(f"Símbolo no válido para revisión de admisión: {symbol}")
        daily_file = daily_path or self.processed_dir / f"{symbol}_processed.csv"
        if not daily_file.is_file():
            raise FileNotFoundError(f"No se encontró la serie diaria para {symbol}: {daily_file}")

        daily = pd.read_csv(daily_file)
        required = {"date", "open", "high", "low", "close", "volume"}
        missing_columns = required.difference(daily.columns)
        if missing_columns:
            raise ValueError(f"Faltan columnas requeridas para {symbol}: {sorted(missing_columns)}")
        if daily.empty:
            raise ValueError(f"La serie diaria de {symbol} está vacía")

        daily["date"] = pd.to_datetime(daily["date"], utc=True, errors="raise")
        daily = daily.sort_values("date").reset_index(drop=True)
        dates = pd.DatetimeIndex(daily["date"])
        expected_dates = pd.date_range(dates.min(), dates.max(), freq="D")
        missing_days = len(expected_dates.difference(dates))
        duplicates = int(dates.duplicated().sum())

        prices = daily[["open", "high", "low", "close", "volume"]].apply(
            pd.to_numeric, errors="coerce"
        )
        null_values = int(prices.isna().sum().sum())
        infinite_values = int(np.isinf(prices.to_numpy()).sum())
        nonpositive_price_rows = int(
            (prices[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()
        )
        invalid_ohlc = int(
            (
                (prices["low"] > prices["open"])
                | (prices["low"] > prices["close"])
                | (prices["high"] < prices["open"])
                | (prices["high"] < prices["close"])
                | (prices["low"] > prices["high"])
            ).sum()
        )
        imputed_days = int(daily["is_imputed_gap"].fillna(0).sum()) if "is_imputed_gap" in daily else 0
        zero_volume_days = int((prices["volume"] <= 0).sum())
        zero_volume_pct = zero_volume_days / len(daily) * 100
        with np.errstate(divide="ignore", invalid="ignore"):
            extreme_returns = int(
                ((prices["close"] / prices["open"] - 1).abs() > 0.50).sum()
            )
        upper_wick = prices["high"] - prices[["open", "close"]].max(axis=1)
        lower_wick = prices[["open", "close"]].min(axis=1) - prices["low"]
        with np.errstate(divide="ignore", invalid="ignore"):
            extreme_wicks = int(
                (
                    pd.concat([upper_wick, lower_wick], axis=1).max(axis=1)
                    / prices["open"].abs()
                    > 0.50
                ).sum()
            )

        if "quote_volume" in daily:
            quote_volume = pd.to_numeric(daily["quote_volume"], errors="coerce")
            quote_volume_basis = "volumen cotizado USDT reportado por Binance"
        else:
            quote_volume = prices["close"] * prices["volume"]
            quote_volume_basis = "proxy calculado como close × volume"
        valid_quote_volume = quote_volume.replace([np.inf, -np.inf], np.nan).dropna().clip(lower=0)
        recent_quote_volume = valid_quote_volume.tail(self.liquidity_window_days)
        median_quote_volume = (
            float(recent_quote_volume.median()) if not recent_quote_volume.empty else None
        )

        history_span_days = (dates.max() - dates.min()).days + 1
        usable_history_days = max(0, history_span_days - self.longest_window_days)
        history_sufficient = usable_history_days >= self.required_history_after_warmup_days
        critical_quality_issues = bool(
            duplicates or invalid_ohlc or null_values or infinite_values or nonpositive_price_rows
        )
        if self.minimum_median_quote_volume_usdt is None:
            liquidity_status = "threshold_not_configured"
        elif median_quote_volume is None:
            liquidity_status = "quote_volume_unavailable"
        elif median_quote_volume < self.minimum_median_quote_volume_usdt:
            liquidity_status = "below_configured_threshold"
        else:
            liquidity_status = "meets_configured_threshold"

        intraday_file = intraday_path or (
            self.processed_dir / "4h" / f"{symbol}_4h_processed.csv"
        )
        intraday_metrics = None
        if intraday_file.is_file():
            intraday = pd.read_csv(intraday_file)
            if intraday.empty:
                raise ValueError(f"La serie 4H de {symbol} está vacía: {intraday_file}")
            intraday_metrics = CryptoQualityValidator().validate_dataframe(
                symbol, intraday, interval="4h"
            )

        if not history_sufficient or critical_quality_issues:
            review_status = "not_ready_for_admission_review"
        elif (
            missing_days
            or imputed_days
            or zero_volume_days
            or extreme_returns
            or extreme_wicks
            or liquidity_status in (
                "threshold_not_configured",
                "quote_volume_unavailable",
                "below_configured_threshold",
            )
            or intraday_metrics is None
            or intraday_metrics["status"] != "PASSED"
        ):
            review_status = "review_required"
        else:
            review_status = "ready_for_module_14_review"

        return {
            "symbol": symbol,
            "daily_path": str(daily_file),
            "intraday_path": str(intraday_file) if intraday_file.is_file() else None,
            "first_date_utc": dates.min().date().isoformat(),
            "last_date_utc": dates.max().date().isoformat(),
            "history_span_days": history_span_days,
            "warmup_window_days": self.longest_window_days,
            "usable_history_after_warmup_days": usable_history_days,
            "required_history_after_warmup_days": self.required_history_after_warmup_days,
            "history_sufficient": history_sufficient,
            "daily_candles": len(daily),
            "daily_gaps": missing_days,
            "imputed_days": imputed_days,
            "duplicate_timestamps": duplicates,
            "invalid_ohlc_rows": invalid_ohlc,
            "nonpositive_price_rows": nonpositive_price_rows,
            "null_values": null_values,
            "infinite_values": infinite_values,
            "zero_volume_days": zero_volume_days,
            "zero_volume_pct": zero_volume_pct,
            "extreme_returns_count": extreme_returns,
            "extreme_wicks_count": extreme_wicks,
            "liquidity_window_days": self.liquidity_window_days,
            "median_quote_volume_usdt": median_quote_volume,
            "quote_volume_basis": quote_volume_basis,
            "minimum_median_quote_volume_usdt": self.minimum_median_quote_volume_usdt,
            "liquidity_status": liquidity_status,
            "intraday_quality": intraday_metrics,
            "review_status": review_status,
            "final_admission_decision": "requires_module_14_review",
        }

    def write_report(
        self,
        symbol: str,
        daily_path: Optional[Path] = None,
        intraday_path: Optional[Path] = None,
    ) -> Path:
        metrics = self.analyze(symbol, daily_path=daily_path, intraday_path=intraday_path)
        median_volume = metrics["median_quote_volume_usdt"]
        volume_text = "No disponible" if median_volume is None else f"{median_volume:,.2f} USDT"
        threshold = metrics["minimum_median_quote_volume_usdt"]
        threshold_text = "No configurado" if threshold is None else f"{threshold:,.2f} USDT"
        intraday = metrics["intraday_quality"]
        intraday_text = (
            "No hay serie 4H procesada; revisar antes de usarla para orden intravela."
            if intraday is None
            else (
                f"Estado {intraday['status']}; {intraday['total_candles']:,} velas; "
                f"{intraday['missing_intervals']} intervalos faltantes; "
                f"{intraday['ohlc_inconsistencies']} fallas OHLC."
            )
        )

        lines = [
            f"# Revisión de admisión de {symbol}",
            "",
            "> Informe de evidencia del Data Engine. La decisión final corresponde al módulo 14; este reporte no admite automáticamente el activo.",
            "",
            "## Historial",
            "",
            f"- Intervalo: {metrics['first_date_utc']} a {metrics['last_date_utc']} UTC.",
            f"- Días cubiertos: {metrics['history_span_days']:,}; velas diarias: {metrics['daily_candles']:,}.",
            f"- Warm-up descontado: {metrics['warmup_window_days']} días.",
            f"- Historial usable tras warm-up: {metrics['usable_history_after_warmup_days']:,} días "
            f"(referencia mínima: {metrics['required_history_after_warmup_days']:,}).",
            f"- Suficiencia del historial: {'sí' if metrics['history_sufficient'] else 'no'}.",
            "",
            "## Calidad de datos",
            "",
            f"- Timestamps duplicados: {metrics['duplicate_timestamps']}.",
            f"- Días faltantes: {metrics['daily_gaps']}; días imputados: {metrics['imputed_days']}.",
            f"- Filas con OHLC inválido: {metrics['invalid_ohlc_rows']}.",
            f"- Filas con precios <= 0: {metrics['nonpositive_price_rows']}.",
            f"- Valores nulos / infinitos: {metrics['null_values']} / {metrics['infinite_values']}.",
            f"- Días con volumen cero: {metrics['zero_volume_days']} ({metrics['zero_volume_pct']:.2f}%).",
            f"- Saltos de retorno / mechas >50%: {metrics['extreme_returns_count']} / {metrics['extreme_wicks_count']}.",
            f"- Calidad 4H: {intraday_text}",
            "",
            "## Liquidez",
            "",
            f"- Mediana de volumen cotizado de los últimos {metrics['liquidity_window_days']} días: {volume_text}.",
            f"- Base: {metrics['quote_volume_basis']}.",
            f"- Umbral configurado: {threshold_text}.",
            f"- Estado del umbral: `{metrics['liquidity_status']}`.",
            "",
            "## Resultado preliminar",
            "",
            f"- Preparación de datos: `{metrics['review_status']}`.",
            "- Decisión final: `requires_module_14_review`.",
            "- La capitalización histórica no está disponible en el dataset actual; no se infiere a partir del volumen.",
            "",
        ]
        report_path = self.reports_dir / f"{symbol}_admission_report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        return report_path
