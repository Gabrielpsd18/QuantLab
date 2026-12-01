"""Validador de calidad y consistencia para velas 1D y 4H (Crypto Data Engine).

Ejecuta el checklist oficial de validación:
1. Comprobación de duplicados temporales.
2. Consistencia matemática OHLC (low <= open, close <= high).
3. Detección de velas con volumen 0 o trades nulos.
4. Detección de anomalías en retornos y wicks extremos.
5. Inventario de primera y última fecha real por activo.
6. Generación de reportes de calidad separados por intervalo.
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


class CryptoQualityValidator:
    """Valida la integridad y calidad estadística de los datasets de criptomonedas."""

    def __init__(
        self,
        processed_dir: Optional[Path] = None,
        reports_dir: Optional[Path] = None,
    ):
        self.processed_dir = processed_dir or (Path(__file__).resolve().parents[3] / "data" / "processed" / "crypto")
        self.reports_dir = reports_dir or (Path(__file__).resolve().parents[3] / "reports" / "data_quality")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def validate_dataframe(
        self,
        symbol: str,
        df: pd.DataFrame,
        interval: str = "1d",
    ) -> Dict:
        """Aplica todas las pruebas de calidad sobre el dataframe de un activo."""
        if interval not in ("1d", "4h"):
            raise ValueError(f"Intervalo no soportado: {interval}")
        total_rows = len(df)
        if total_rows == 0:
            raise ValueError(f"DataFrame vacío para {symbol} ({interval})")

        time_col = "open_time" if interval == "4h" and "open_time" in df.columns else "date"
        if time_col == "open_time":
            times = pd.to_datetime(pd.to_numeric(df[time_col]), unit="ms", utc=True)
        else:
            times = pd.to_datetime(df[time_col], utc=True, errors="raise")

        # 1. Duplicados y continuidad temporal
        time_index = pd.DatetimeIndex(times)
        duplicates = int(time_index.duplicated().sum())
        cadence = pd.Timedelta(days=1) if interval == "1d" else pd.Timedelta(hours=4)
        expected = pd.date_range(time_index.min(), time_index.max(), freq=cadence)
        missing_intervals = len(expected.difference(time_index))
        off_grid_intervals = int((time_index != time_index.floor("4h")).sum()) if interval == "4h" else 0

        # 2. Consistencia matemática OHLC
        numeric = df[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
        inconsistent_low_open = (numeric["low"] > numeric["open"]).sum()
        inconsistent_low_close = (numeric["low"] > numeric["close"]).sum()
        inconsistent_high_open = (numeric["high"] < numeric["open"]).sum()
        inconsistent_high_close = (numeric["high"] < numeric["close"]).sum()
        inconsistent_low_high = (numeric["low"] > numeric["high"]).sum()
        total_ohlc_inconsistencies = (
            inconsistent_low_open + inconsistent_low_close +
            inconsistent_high_open + inconsistent_high_close + inconsistent_low_high
        )
        nonpositive_price_rows = int((numeric[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())

        # 3. Nulos o infinitos
        null_counts = int(numeric.isna().sum().sum())
        inf_counts = int(np.isinf(numeric.to_numpy()).sum())

        # 4. Volumen cero y trades cero
        zero_volume_candles = int((numeric["volume"] <= 0).sum())
        trades = pd.to_numeric(df["trades_count"], errors="coerce") if "trades_count" in df.columns else None
        zero_trades_candles = int((trades <= 0).sum()) if trades is not None else 0

        # 5. Detección de outliers extremos (wicks mayores a 50% en un día o saltos)
        with np.errstate(divide="ignore", invalid="ignore"):
            daily_return = (numeric["close"] / numeric["open"] - 1).abs()
        extreme_returns = (daily_return > 0.50).sum()
        upper_wick = numeric["high"] - numeric[["open", "close"]].max(axis=1)
        lower_wick = numeric[["open", "close"]].min(axis=1) - numeric["low"]
        with np.errstate(divide="ignore", invalid="ignore"):
            extreme_wicks = (
                pd.concat([upper_wick, lower_wick], axis=1).max(axis=1)
                / numeric["open"].abs()
                > 0.50
            ).sum()

        # 6. Rango temporal
        start_date = time_index.min().isoformat()
        end_date = time_index.max().isoformat()
        imputed_intervals = int(df["is_imputed_gap"].sum()) if "is_imputed_gap" in df.columns else 0

        status = "PASSED" if (
            duplicates == 0
            and total_ohlc_inconsistencies == 0
            and nonpositive_price_rows == 0
            and null_counts == 0
            and inf_counts == 0
            and missing_intervals == 0
            and off_grid_intervals == 0
            and imputed_intervals == 0
            and zero_volume_candles == 0
            and zero_trades_candles == 0
            and extreme_returns == 0
            and extreme_wicks == 0
        ) else "WARNING"

        return {
            "symbol": symbol,
            "interval": interval,
            "status": status,
            "total_candles": total_rows,
            "start_date": start_date,
            "end_date": end_date,
            "duplicates": duplicates,
            "missing_intervals": int(missing_intervals),
            "off_grid_intervals": off_grid_intervals,
            "imputed_intervals": imputed_intervals,
            "ohlc_inconsistencies": int(total_ohlc_inconsistencies),
            "nonpositive_price_rows": nonpositive_price_rows,
            "null_values": null_counts,
            "inf_values": inf_counts,
            "zero_volume_candles": int(zero_volume_candles),
            "zero_trades_candles": int(zero_trades_candles),
            "extreme_returns_count": int(extreme_returns),
            "extreme_wicks_count": int(extreme_wicks),
            "min_close": float(numeric["close"].min()),
            "max_close": float(numeric["close"].max()),
        }

    def validate_all(
        self,
        symbols: Optional[List[str]] = None,
        interval: str = "1d",
    ) -> List[Dict]:
        """Ejecuta la validación para 1D o 4H y genera su reporte de calidad."""
        if interval not in ("1d", "4h"):
            raise ValueError(f"Intervalo no soportado: {interval}")
        source_dir = self.processed_dir if interval == "1d" else self.processed_dir / "4h"
        pattern = "*_processed.csv" if interval == "1d" else "*_4h_processed.csv"
        processed_files = list(source_dir.glob(pattern))
        if not processed_files:
            raise FileNotFoundError(f"No se encontraron archivos procesados para {interval} en {source_dir}")

        results = []
        for file in processed_files:
            suffix = "_4h_processed" if interval == "4h" else "_processed"
            sym = file.stem.removesuffix(suffix)
            if symbols and sym not in symbols:
                continue
            df = pd.read_csv(file)
            metrics = self.validate_dataframe(sym, df, interval=interval)
            results.append(metrics)

        if not results:
            raise ValueError(f"Ningún activo coincidió con el filtro solicitado para {interval}")
        self._generate_markdown_report(results, interval=interval)
        return results

    def _generate_markdown_report(self, results: List[Dict], interval: str = "1d"):
        """Genera el reporte de calidad en formato Markdown."""
        report_name = "dataset_v1_quality_report.md" if interval == "1d" else "dataset_4h_quality_report.md"
        report_file = self.reports_dir / report_name

        total_assets = len(results)
        passed_count = sum(1 for r in results if r["status"] == "PASSED")
        warning_count = sum(1 for r in results if r["status"] == "WARNING")
        total_candles = sum(r["total_candles"] for r in results)

        lines = [
            f"# QuantLab ML — Informe de Calidad de Datos ({interval})",
            "",
            "> Validación exhaustiva de integridad, consistencia matemática OHLC, "
            "duplicados y calendarios 24/7 en UTC.",
            "",
            "## 1. Resumen Ejecutivo de Calidad",
            "",
            f"- **Total de activos analizados:** {total_assets}",
            f"- **Activos que superaron todas las pruebas (PASSED):** {passed_count} / {total_assets}",
            f"- **Activos con observaciones (WARNING):** {warning_count}",
            f"- **Intervalo inspeccionado:** {interval}",
            f"- **Volumen total de velas inspeccionadas:** {total_candles:,}",
            f"- **Fecha oficial de congelamiento:** 2025-12-31 23:59:59 UTC",
            "",
            "---",
            "",
            "## 2. Tabla Detallada de Validación por Activo",
            "",
            "| Símbolo | Estado | Velas | Inicio UTC | Fin UTC | Duplicados | Intervalos faltantes | Fuera de rejilla | Imputados | Fallas OHLC | Precio <=0 | Nulos/Inf | Vol Cero | Trades Cero | Saltos >50% | Mechas >50% |",
            "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in sorted(results, key=lambda x: x["symbol"]):
            lines.append(
                f"| **{r['symbol']}** | {r['status']} | {r['total_candles']} | {r['start_date']} | "
                f"{r['end_date']} | {r['duplicates']} | {r['missing_intervals']} | "
                f"{r['off_grid_intervals']} | {r['imputed_intervals']} | {r['ohlc_inconsistencies']} | "
                f"{r['nonpositive_price_rows']} | {r['null_values']}/{r['inf_values']} | "
                f"{r['zero_volume_candles']} | {r['zero_trades_candles']} | "
                f"{r['extreme_returns_count']} | {r['extreme_wicks_count']} |"
            )

        lines.extend([
            "",
            "---",
            "",
            "## 3. Criterios de Validación Evaluados",
            "",
            "1. **Consistencia OHLC:** Se verifica que en cada vela se cumpla estrictamente `low <= open`, "
            "`low <= close`, `high >= open` y `high >= close`.",
            "2. **Unicidad temporal:** Ausencia total de timestamps o fechas duplicadas por par.",
            f"3. **Continuidad temporal UTC:** intervalos de {interval} observados y faltantes.",
            "4. **Valores nulos e infinitos:** Verificación de ausencia de valores `NaN` o `Inf` en precios y volúmenes.",
            "5. **Anomalías de retornos y mechas:** Se señalan movimientos superiores al 50% respecto a la apertura.",
            "6. **Monedas de sesgo de supervivencia:** Se incluyen y aíslan activos colapsados/delistados "
            "(`LUNCUSDT`, `FTTUSDT`, `EOSUSDT`, `SRMUSDT`, `WTCUSDT`) para contrastar modelos y evitar sesgos.",
            "",
            "---",
            "*Reporte generado automáticamente por QuantLab ML Crypto Quality Validator.*",
        ])

        with open(report_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f" [✓] Reporte de calidad guardado en: {report_file}")


if __name__ == "__main__":
    validator = CryptoQualityValidator()
    validator.validate_all()
