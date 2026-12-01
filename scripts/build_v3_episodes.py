"""Script de línea de comandos para construir el dataset de episodios V3.

Aplica:
- Filtrado CUSUM de decisiones
- Evaluación de playbooks de los 5 especialistas
- Filtro de costos de futuros perpetuos (Binance USDT-M)
- Replay guiado por eventos E1–E4 con devengo de funding
- Ponderación de episodios por unicidad muestral de López de Prado
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.simulator.cost_model import FuturesExecutionCosts
from src.simulator.v3_episode_generator import V3EpisodeGenerator, STYLE_CONFIG
from src.data_engine.collectors.binance_futures_collector import BinanceFuturesCollector
from src.experts import EXPERT_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye episodios V3 con eventos, costos y CUSUM.")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto",
        help="Directorio con features V3 por temporalidad.",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Archivo de features explícito para una sola temporalidad.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "causal_v3" / "v3_episodes.parquet",
        help="Ruta destino del archivo de episodios V3.",
    )
    parser.add_argument(
        "--style",
        choices=[*STYLE_CONFIG, "all"],
        default="all",
        help="Estilo de operación a simular.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Símbolo específico (ej. BTCUSDT) o None para todos.",
    )
    parser.add_argument(
        "--maker-fee",
        type=float,
        default=0.00020,
        help="Comisión maker (ej. 0.00020 = 0.02%%).",
    )
    parser.add_argument(
        "--taker-fee",
        type=float,
        default=0.00040,
        help="Comisión taker (ej. 0.00040 = 0.04%%).",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0015,
        help="Slippage por lado (ej. 0.0015 = 0.15%%).",
    )
    parser.add_argument(
        "--stop-min-pct",
        type=float,
        default=0.010,
        help="Distancia mínima al stop requerida por el filtro (ej. 0.01 = 1.0%%).",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Desactiva el filtro de costos para generar contrafactuales.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Límite opcional de filas por activo para ejecuciones de prueba rápidas.",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("INICIANDO GENERACIÓN DE EPISODIOS QUANTLAB-ML V3")
    print("=" * 70)
    print(f"Directorio features: {args.features_dir}")
    if args.features:
        print(f"Features explícitas: {args.features}")
    print(f"Destino salida  : {args.output}")
    print(f"Estilo          : {args.style}")
    print(f"Filtro activo   : {not args.no_filter}")
    print(f"Stop mínimo req.: {args.stop_min_pct * 100:.2f}%")
    print(f"Comisiones      : Maker={args.maker_fee*100:.3f}% | Taker={args.taker_fee*100:.3f}% | Slippage={args.slippage*100:.3f}%")
    print("-" * 70)

    if args.features is not None and (args.style == "all" or not args.features.is_file()):
        parser.error("--features requiere un archivo existente y un único --style.")

    costs = FuturesExecutionCosts(
        maker_fee=args.maker_fee,
        taker_fee=args.taker_fee,
        slippage_per_side=args.slippage,
        stop_min_pct=args.stop_min_pct,
    )

    styles_to_run = (
        list(STYLE_CONFIG)
        if args.style == "all"
        else [args.style]
    )

    generator = V3EpisodeGenerator(costs=costs, styles=styles_to_run)
    collector = BinanceFuturesCollector(output_dir=PROJECT_ROOT / "data")
    raw_dir = PROJECT_ROOT / "data" / "raw" / "futures"
    lower_timeframe = {
        "tactical": None,
        "swing_short": "15m",
        "swing_positional": "1h",
        "swing_3d": "1h",
        "swing_7d": "1h",
    }

    for st in styles_to_run:
        config = STYLE_CONFIG[st]
        feature_path = args.features or (
            args.features_dir / f"features_{config['decision_tf']}.parquet"
        )
        if not feature_path.is_file():
            raise FileNotFoundError(f"No se encontró el feature set de {st}: {feature_path}")
        required_features = {
            "date", "symbol", "open", "high", "low", "close",
            *(
                feature
                for expert_class in EXPERT_CLASSES
                for feature in expert_class().get_confirmation_feature_names()
            ),
        }
        df_features = (
            pd.read_parquet(feature_path, columns=sorted(required_features),
                            filters=[("symbol","=",args.symbol.upper())] if args.symbol else None)
            if feature_path.suffix.lower() == ".parquet"
            else pd.read_csv(feature_path)
        )
        if not {"date", "symbol", "open", "high", "low", "close"}.issubset(df_features.columns):
            raise ValueError(f"El archivo de features no cumple el esquema OHLCV V3: {feature_path}")
        df_features["date"] = pd.to_datetime(df_features["date"], utc=True, errors="raise")
        if df_features.duplicated(["symbol", "date"]).any():
            raise ValueError(f"Features duplicadas por símbolo/timestamp: {feature_path}")
        df_features = df_features.sort_values(["symbol", "date"]).reset_index(drop=True)

        symbols = [args.symbol.upper()] if args.symbol else sorted(df_features["symbol"].unique())
        all_episodes_list = []
        management_tf = config["management_tf"]
        lower_tf = lower_timeframe[st]

        for sym in symbols:
            sym_features = df_features[df_features["symbol"] == sym].copy()
            if sym_features.empty:
                continue
            if args.max_rows and len(sym_features) > args.max_rows:
                sym_features = sym_features.iloc[-args.max_rows:].reset_index(drop=True)

            management_path = raw_dir / management_tf / f"{sym}.parquet"
            if not management_path.is_file():
                raise FileNotFoundError(f"Faltan velas de gestión {management_tf} para {sym}: {management_path}")
            management_df = pd.read_parquet(management_path)
            management_df["date"] = pd.to_datetime(management_df["date"], utc=True, errors="raise")
            management_df = management_df.sort_values("date").reset_index(drop=True)
            if management_df["date"].duplicated().any():
                raise ValueError(f"Velas de gestión duplicadas para {sym}: {management_path}")

            lower_df = None
            if lower_tf is not None:
                lower_path = raw_dir / lower_tf / f"{sym}.parquet"
                if lower_path.is_file():
                    lower_df = pd.read_parquet(lower_path)
                    lower_df["date"] = pd.to_datetime(lower_df["date"], utc=True, errors="raise")
                    lower_df = lower_df.sort_values("date").reset_index(drop=True)
                    if lower_df["date"].duplicated().any():
                        raise ValueError(f"Velas inferiores duplicadas para {sym}: {lower_path}")

            print(
                f"\n[{st}] {sym}: decisiones={len(sym_features)}, "
                f"gestión={len(management_df)} ({management_tf})"
            )
            settlements = PROJECT_ROOT/"data/processed/v3_microstructure"/f"{sym}_funding.parquet"
            if settlements.exists():
                funding_df = pd.read_parquet(settlements)
            elif (PROJECT_ROOT/"data/raw/funding"/f"{sym}_funding.csv").exists():
                funding_df = collector.load_or_synthesize_funding(sym, sym_features["date"].tolist())
            else:
                # The simulator counts each fallback payment in funding_estimated_count.
                funding_df = None
            episodes = generator.generate_episodes_for_series(
                symbol=sym,
                features_df=sym_features,
                management_df=management_df,
                lower_tf_df=lower_df,
                funding_df=funding_df,
                style=st,
                apply_filter=not args.no_filter,
            )
            if not episodes.empty:
                all_episodes_list.append(episodes)

        if not all_episodes_list:
            print(f"No se generaron episodios para {st}.")
            continue

        final_df = pd.concat(all_episodes_list, ignore_index=True)
        if "expert_name" not in final_df or "decision_date" not in final_df:
            raise RuntimeError(f"El dataset generado para {st} no tiene el esquema de entrenamiento V3.")
        output_path = (
            args.output.with_name(f"{args.output.stem}_{st}{args.output.suffix}")
            if args.style == "all"
            else args.output
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".parquet":
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(dir=output_path.parent, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                final_df.to_parquet(staged, index=False)
                staged.replace(output_path)
            finally:
                staged.unlink(missing_ok=True)
        else:
            final_df.to_csv(output_path, index=False)

        print(f"\n[{st}] episodios={len(final_df)} | experto/estado:")
        print(final_df.groupby(["expert_name", "outcome_status"]).size().to_string())
        resolved = final_df.loc[final_df["outcome_status"].eq("resolved")]
        print(
            f"Resueltos={len(resolved)} | R neto medio="
            f"{resolved['episode_return_R_net'].mean():.3f} | "
            f"unicidad media={final_df['uniqueness_score'].mean():.3f}"
        )
        print(f"Dataset V3 guardado en: {output_path}")


if __name__ == "__main__":
    main()
