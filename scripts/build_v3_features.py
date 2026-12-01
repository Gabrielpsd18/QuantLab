"""Script CLI para calcular y consolidar características multiescala V3."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.data_engine.multiscale_consolidator import MultiscaleConsolidator, CORE_V3_SYMBOLS, ALL_V3_SYMBOLS
from src.feature_engine.multiscale_pipeline import MultiscaleFeaturePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye features multiescala V3.")
    parser.add_argument(
        "--timeframe",
        choices=["15m", "1h", "4h", "1d", "3d", "1w", "all"],
        default="1d",
        help="Escala temporal de features a construir.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Símbolos a procesar.",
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
        "--max-rows",
        type=int,
        default=None,
        help="Límite opcional de filas para pruebas rápidas.",
    )
    args = parser.parse_args()

    if args.all_symbols:
        selected_symbols = ALL_V3_SYMBOLS
    elif args.symbols:
        selected_symbols = args.symbols
    elif args.core_only:
        selected_symbols = CORE_V3_SYMBOLS
    else:
        selected_symbols = ALL_V3_SYMBOLS

    print("=" * 70)
    print("INICIANDO EXTRACCION DE FEATURES MULTIESCALA V3")
    print("=" * 70)
    print(f"Temporalidad : {args.timeframe}")
    print(f"Símbolos ({len(selected_symbols)}) : {selected_symbols}")
    print("-" * 70)

    consolidator = MultiscaleConsolidator(symbols=selected_symbols)
    feature_pipeline = MultiscaleFeaturePipeline()

    timeframes_to_run = ["15m", "1h", "4h", "1d", "3d", "1w"] if args.timeframe == "all" else [args.timeframe]

    for tf in timeframes_to_run:
        print(f"\nProcesando escala temporal: [{tf.upper()}]...")
        dest_file = feature_pipeline.output_dir / f"features_{tf}.parquet"
        temporary_file = dest_file.with_name(f"{dest_file.stem}.tmp.parquet")
        raw_dir = consolidator.raw_futures_dir / tf
        btc_path = raw_dir / "BTCUSDT.parquet"
        eth_path = raw_dir / "ETHUSDT.parquet"
        btc_df = pd.read_parquet(btc_path) if btc_path.is_file() else None
        eth_df = pd.read_parquet(eth_path) if eth_path.is_file() else None
        writer = None
        total_rows = 0
        feature_columns = []

        try:
            for sym in selected_symbols:
                series_dict = consolidator.fetch_or_load_series(sym)
                if tf not in series_dict or series_dict[tf].empty:
                    continue
                df = series_dict[tf].copy()
                del series_dict
                if args.max_rows and len(df) > args.max_rows:
                    df = df.iloc[-args.max_rows:].reset_index(drop=True)
                micro = PROJECT_ROOT / "data/processed/v3_microstructure"
                observed = micro / f"{sym}_funding.parquet"
                funding_df = (pd.read_parquet(observed) if observed.exists() else
                              consolidator.fetch_or_load_funding(sym, df["date"].tolist()))
                processed = feature_pipeline.process_asset_features(
                    symbol=sym,
                    df_raw=df,
                    timeframe=tf,
                    funding_df=funding_df,
                    btc_df=btc_df,
                    eth_df=eth_df,
                )
                if (micro/"spread_proxy.parquet").exists():
                    proxy = pd.read_parquet(micro/"spread_proxy.parquet",
                                            filters=[("symbol","=",sym)]).set_index("available_at")
                    intervals = {
                        "15m": pd.Timedelta(minutes=15),
                        "1h": pd.Timedelta(hours=1),
                        "4h": pd.Timedelta(hours=4),
                        "1d": pd.Timedelta(days=1),
                        "3d": pd.Timedelta(days=3),
                        "1w": pd.Timedelta(days=7),
                    }
                    spread = proxy.bid_ask_spread_bps.reindex(processed.date + intervals[tf])
                    available = spread.notna().to_numpy()
                    processed.loc[available,"bid_ask_spread_bps"] = spread.to_numpy()[available]
                for column in processed.columns:
                    dtype = processed[column].dtype
                    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
                        processed[column] = processed[column].astype("float64")
                    elif pd.api.types.is_datetime64_any_dtype(dtype):
                        processed[column] = pd.to_datetime(
                            processed[column], utc=True, errors="raise"
                        ).astype("datetime64[ns, UTC]")
                    elif pd.api.types.is_object_dtype(dtype):
                        processed[column] = processed[column].astype("string")
                table = pa.Table.from_pandas(processed, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary_file, table.schema, compression="snappy")
                    feature_columns = processed.columns.tolist()
                elif not table.schema.equals(writer.schema, check_metadata=False):
                    expected = writer.schema
                    actual = table.schema
                    differences = [
                        f"{field.name}: {expected.field(field.name).type} != {field.type}"
                        for field in actual
                        if field.name in expected.names
                        and expected.field(field.name).type != field.type
                    ]
                    missing = sorted(set(expected.names).symmetric_difference(actual.names))
                    raise ValueError(
                        f"El esquema de features de {sym} no coincide en {tf}: "
                        f"columnas={missing}, tipos={differences}"
                    )
                writer.write_table(table)
                total_rows += len(processed)
                print(f"  {sym}: {len(processed):,} filas", flush=True)
                del table, processed, funding_df, df
                gc.collect()

            if writer is None:
                print(f"WARNING: No se encontraron datos para la escala {tf}.")
                continue
            writer.close()
            writer = None
            temporary_file.replace(dest_file)
        finally:
            if writer is not None:
                writer.close()
            if temporary_file.exists():
                temporary_file.unlink()
            del btc_df, eth_df
            gc.collect()

        print(f"  -> Guardado: {dest_file} ({total_rows:,} filas, {len(feature_columns)} columnas)")
        v3_cols = [
            c for c in [
                "hour_sin", "cerca_funding", "funding_rate_last",
                "taker_buy_ratio", "btc_return_lag1", "bid_ask_spread_bps",
            ]
            if c in feature_columns
        ]
        print(f"  -> Columnas V3 verificadas: {v3_cols}")

    print("\n" + "=" * 70)
    print("EXTRACCION DE FEATURES MULTIESCALA COMPLETADA")
    print("=" * 70)


if __name__ == "__main__":
    main()
