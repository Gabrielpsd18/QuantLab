"""Script de consola para la descarga, consolidación y validación multitemporal V3."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.data_engine.multiscale_consolidator import (
    MultiscaleConsolidator,
    CORE_V3_SYMBOLS,
    ALL_V3_SYMBOLS,
    V3_TIMEFRAMES,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga y consolida datos de mercado V3.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Lista de símbolos a procesar.",
    )
    parser.add_argument(
        "--all-symbols",
        action="store_true",
        help="Procesa los 25 símbolos V3 (comportamiento predeterminado).",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Procesa solo el universo núcleo de 10 símbolos.",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Intenta descarga en vivo desde Binance Futures API.",
    )
    parser.add_argument(
        "--page-size",
        "--limit-bars",
        dest="page_size",
        type=int,
        default=1500,
        help="Velas por página (1-1500); la descarga continúa hasta cubrir todo el historial.",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Fecha UTC inicial inclusiva (YYYY-MM-DD); por defecto, desde el primer dato disponible.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Fecha UTC final inclusiva (YYYY-MM-DD); por defecto, hasta la última vela cerrada.",
    )
    parser.add_argument(
        "--timeframes",
        nargs="+",
        choices=V3_TIMEFRAMES,
        default=list(V3_TIMEFRAMES),
        help="Temporalidades a descargar/validar (predeterminado: todas).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.symbols:
        selected_symbols = args.symbols
    elif args.core_only and not args.all_symbols:
        selected_symbols = CORE_V3_SYMBOLS
    else:
        selected_symbols = ALL_V3_SYMBOLS

    def to_utc_ms(value: str | None, end_of_day: bool = False) -> int | None:
        if value is None:
            return None
        timestamp = pd.Timestamp(value)
        timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
        if end_of_day and len(value) == 10:
            timestamp += pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        return int(timestamp.timestamp() * 1000)

    if not 1 <= args.page_size <= 1500:
        parser.error("--page-size debe estar entre 1 y 1500.")

    print("=" * 70)
    print("INICIANDO CONSOLIDACION MULTITEMPORAL DE MERCADO V3")
    print("=" * 70)
    print(f"Símbolos seleccionados ({len(selected_symbols)}) : {selected_symbols}")
    print(f"Modo online            : {args.online}")
    print("-" * 70)

    consolidator = MultiscaleConsolidator(symbols=selected_symbols)
    results = consolidator.process_and_validate_all(
        download_online=args.online,
        page_size=args.page_size,
        start_time_ms=to_utc_ms(args.start_date) or 0,
        end_time_ms=to_utc_ms(args.end_date, end_of_day=True),
        timeframes=args.timeframes,
    )

    print(
        f"\nConsolidación: {results['consolidated_symbols']}/"
        f"{results['requested_symbols']} activos con datos."
    )
    for detail in results["details"]:
        if detail["status"] == "NO_DATA":
            print(f"{detail['symbol']}: NO_DATA en Binance USDT-M Futures")
            continue
        timeframe_summary = ", ".join(
            f"{tf}={result['total_bars']} ({result['status']})"
            for tf, result in detail["timeframes"].items()
        )
        consistency_summary = ", ".join(
            f"{pair}={result['cross_consistency']}"
            for pair, result in detail["cross_checks"].items()
        )
        print(
            f"{detail['symbol']} [{detail['status']}]: {timeframe_summary}; "
            f"consistencia=[{consistency_summary}]; funding={detail['funding_status']}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
