"""CLI para ejecutar backtesting walk-forward diagnóstico o validación CPCV V3.

Ejecuta:
1. Carga de matrices multiescala V3 (features_{1h, 4h, 1d, 3d, 1w}.parquet).
2. Detección causal de regímenes HMM y arbitraje multicapa.
3. Dimensionamiento y control de riesgo de cartera en R con margen aislado.
4. Cálculo del Sharpe Deflactado (DSR) ante comparaciones múltiples.
5. Emisión del reporte formal en cuatro dimensiones (Predicción, Calibración, Escenarios, Trading).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.validation.v3_backtester import V3WalkForwardBacktester


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta backtesting y validación V3.")
    parser.add_argument(
        "--timeframe",
        choices=["15m", "1h", "4h", "1d", "3d", "1w"],
        default="1h",
        help="Temporalidad de las features a evaluar.",
    )
    parser.add_argument(
        "--style",
        choices=["tactico", "swing_corto", "posicional", "swing_3d", "swing_7d"],
        default="tactico",
        help="Estilo operativo de trading.",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=10_000.0,
        help="Capital inicial de la cartera en USDT.",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=0.01,
        help="Riesgo fijo por operación en R (ej. 0.01 = 1%%).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Número de hipótesis/ensayos evaluados para el Sharpe Deflactado.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Límite aproximado de filas (0 usa todos los datos).",
    )
    parser.add_argument(
        "--validation-mode",
        choices=["cpcv", "walkforward"],
        default="cpcv",
        help="CPCV purgado para evaluación formal o walk-forward para diagnóstico.",
    )
    parser.add_argument("--cpcv-blocks", type=int, default=6)
    parser.add_argument("--cpcv-test-blocks", type=int, default=2)
    parser.add_argument("--purge-hours", type=int, default=None)
    parser.add_argument("--embargo-hours", type=int, default=None)
    parser.add_argument(
        "--funding-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "funding",
        help="Directorio opcional con funding histórico por símbolo.",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("🚀 EJECUTANDO VALIDACIÓN Y BACKTESTING V3 (ETAPAS 7 Y 8)")
    print("=" * 70)
    print(f"Escala temporal     : {args.timeframe}")
    print(f"Estilo operativo    : {args.style}")
    print(f"Capital inicial     : ${args.capital:,.2f} USDT")
    print(f"Riesgo por trade    : {args.risk_pct * 100.0:.1f}%% (1R)")
    print(f"Ensayos múltiples K : {args.trials}")
    print(f"Modo de validación  : {args.validation_mode}")
    print("-" * 70)

    features_path = PROJECT_ROOT / "data" / "features" / "crypto" / f"features_{args.timeframe}.parquet"
    if not features_path.is_file():
        print(f"❌ Error: No se encontró el dataset {features_path}.")
        print("Ejecute primero scripts/build_v3_features.py --timeframe all")
        sys.exit(1)

    print(f"Cargando dataset de características: {features_path.name}...")
    df_features = pd.read_parquet(features_path)
    df_features["date"] = pd.to_datetime(df_features["date"], utc=True)
    if args.max_rows and len(df_features) > args.max_rows:
        unique_dates = df_features["date"].drop_duplicates().sort_values()
        n_dates = max(51, args.max_rows // max(1, df_features["symbol"].nunique()))
        selected_dates = set(unique_dates.tail(n_dates).tolist())
        df_features = df_features[df_features["date"].isin(selected_dates)].reset_index(drop=True)

    print(f"Filas cargadas: {len(df_features):,} | Activos: {df_features['symbol'].nunique()}")

    funding_dict = {}
    if args.funding_dir.is_dir():
        for funding_file in sorted(args.funding_dir.glob("*")):
            if funding_file.suffix.lower() not in {".parquet", ".csv"}:
                continue
            symbol = funding_file.stem.replace("_funding", "").upper()
            funding_df = (
                pd.read_parquet(funding_file)
                if funding_file.suffix.lower() == ".parquet"
                else pd.read_csv(funding_file)
            )
            if {"date", "funding_rate"}.issubset(funding_df.columns):
                funding_dict[symbol] = funding_df

    backtester = V3WalkForwardBacktester(
        initial_capital=args.capital,
        risk_per_trade_pct=args.risk_pct,
        style=args.style,
        n_trials_evaluated=args.trials,
    )

    out_dir = PROJECT_ROOT / "reports" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.validation_mode == "cpcv":
        print("\nIniciando validación CPCV con purga/embargo y carteras independientes...")
        result = backtester.run_cpcv_validation(
            df_features,
            funding_dict=funding_dict or None,
            n_blocks=args.cpcv_blocks,
            k_test_blocks=args.cpcv_test_blocks,
            purge_hours=args.purge_hours,
            embargo_hours=args.embargo_hours,
        )
        report_data = {
            "timeframe": args.timeframe,
            "style": args.style,
            "validation_mode": "cpcv",
            "signal_generation": "heuristic_trend_momentum_breakout",
            "trained_specialists_evaluated": False,
            "overlapping_test_folds": True,
            "aggregate_metrics_interpretation": (
                "Descriptive; CPCV test folds share observations and are not independent."
            ),
            "initial_capital_usd": args.capital,
            "risk_per_trade_pct": args.risk_pct,
            "n_trials": args.trials,
            "max_rows_requested": args.max_rows,
            "rows": len(df_features),
            "symbols": int(df_features["symbol"].nunique()),
            "funding_symbols_loaded": sorted(funding_dict),
            **result,
        }
        report_file = out_dir / f"validation_v3_cpcv_{args.timeframe}_{args.style}.json"
        print("\nResumen CPCV:")
        for key, value in result["aggregate_metrics"].items():
            print(f"  • {key}: {value}")
        print(f"Pliegues completados: {result['completed_splits']} / {result['expected_splits']}")
    else:
        print("\nIniciando simulación walk-forward de diagnóstico...")
        result = backtester.run_backtest(
            df_features,
            funding_dict=funding_dict or None,
        )
        rep = result.evaluation_report
        report_data = {
            "timeframe": args.timeframe,
            "style": args.style,
            "validation_mode": "walkforward",
            "signal_generation": "heuristic_trend_momentum_breakout",
            "trained_specialists_evaluated": False,
            "initial_capital_usd": args.capital,
            "risk_per_trade_pct": args.risk_pct,
            "n_trials": args.trials,
            "max_rows_requested": args.max_rows,
            "total_episodes": result.total_episodes,
            "trades_executed": result.trades_executed,
            "abstained_episodes": result.abstained_episodes,
            "win_rate_pct": result.win_rate_pct,
            "total_net_pnl_usd": result.total_net_pnl_usd,
            "final_capital_usd": result.final_capital_usd,
            "mean_realized_R": result.mean_realized_R,
            "total_funding_paid_usd": result.total_funding_paid_usd,
            "prediction_metrics": rep.prediction_metrics,
            "calibration_metrics": rep.calibration_metrics,
            "scenario_metrics": rep.scenario_metrics,
            "trading_metrics": rep.trading_metrics,
            "effective_sample_info": rep.effective_sample_info,
            "summary_verdict": rep.summary_verdict,
        }
        report_file = out_dir / f"validation_v3_{args.timeframe}_{args.style}.json"
        print(f"Operaciones: {result.trades_executed}; PnL neto: {result.total_net_pnl_usd:.2f} USDT")
        print(f"Equity final: {result.final_capital_usd:.2f} USDT")
        print(f"Veredicto: {rep.summary_verdict}")

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"\n📁 Reporte consolidado guardado en: {report_file}")


if __name__ == "__main__":
    main()
