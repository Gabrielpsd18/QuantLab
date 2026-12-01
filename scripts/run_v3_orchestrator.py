"""Script de orquestación y arbitraje V3: del régimen a la selección de cartera semanal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.meta_model.specialist_orchestrator import (
    STYLE_TIMEFRAMES,
    SpecialistOrchestratorV3,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta especialistas V3 entrenados, arbitraje y selección de cartera."
    )
    parser.add_argument(
        "--style",
        choices=[*STYLE_TIMEFRAMES, "all"],
        default="all",
        help="Estilo temporal que se va a orquestar.",
    )
    parser.add_argument(
        "--episodes-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "causal_v3",
        help="Directorio con episodios V3 causales.",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto",
        help="Directorio con features V3 por temporalidad.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "v3" / "specialists",
        help="Directorio de modelos entrenados y reporte temporal.",
    )
    parser.add_argument(
        "--representation-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "v3" / "representation",
        help="Directorio con escenarios y modelos de régimen.",
    )
    parser.add_argument(
        "--budget-top-n",
        type=int,
        default=3,
        help="Número de operaciones semanales a seleccionar.",
    )
    parser.add_argument(
        "--as-of",
        type=pd.Timestamp,
        default=None,
        help="Corte UTC opcional; solo considera velas cerradas a ese instante.",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("ORQUESTADOR QUANTLAB-ML V3: ESPECIALISTAS ENTRENADOS Y ARBITRAJE")
    print("=" * 70)

    styles = list(STYLE_TIMEFRAMES) if args.style == "all" else [args.style]
    orchestrator = SpecialistOrchestratorV3(
        models_dir=args.models_dir,
        representation_dir=args.representation_dir,
        budget_top_n=args.budget_top_n,
    )
    forecasts = []
    plans = {}
    diagnostics = {}
    for style in styles:
        feature_path = args.features_dir / f"features_{STYLE_TIMEFRAMES[style]}.parquet"
        episode_path = args.episodes_dir / f"v3_episodes_{style}.parquet"
        if not feature_path.is_file():
            raise FileNotFoundError(f"Faltan features para {style}: {feature_path}")
        if not episode_path.is_file():
            raise FileNotFoundError(f"Faltan episodios para {style}: {episode_path}")
        style_forecasts, style_plans, style_diagnostics = orchestrator.run_style(
            style,
            pd.read_parquet(feature_path),
            pd.read_parquet(episode_path),
            as_of=args.as_of,
        )
        forecasts.extend(style_forecasts)
        plans.update(style_plans)
        diagnostics[style] = style_diagnostics
        preanalysis = style_diagnostics["scenario_preanalysis"]
        supported = sum(row["status"] == "supported" for row in preanalysis)
        print(
            f"{style}: activos={style_diagnostics['active_specialists']}, "
            f"abstenciones={style_diagnostics['scenario_abstentions']}, "
            f"contextos_con_soporte={supported}/{len(preanalysis)}, "
            f"perfil_reutilizado={style_diagnostics['scenario_preanalysis_cache_hit']}"
        )

    symbols = {forecast.symbol for forecast in forecasts}
    btc_corrs = {sym: (0.85 if sym in ("ETHUSDT", "SOLUSDT") else 0.45) for sym in symbols}
    budgeted = orchestrator.forecaster.select_budgeted_portfolio(
        candidate_forecasts=forecasts,
        candidate_plans=plans,
        btc_correlations=btc_corrs,
    )

    print("\n" + "=" * 70)
    print(f"OPERACIONES SELECCIONADAS (TOP-{args.budget_top_n})")
    print("=" * 70)
    if budgeted:
        df_budget = pd.DataFrame([
            {
                "Rank": b.rank,
                "Símbolo": b.symbol,
                "Estilo": b.style,
                "Dirección": b.direction,
                "E[R neto]": f"{b.expected_net_R:+.3f} R",
                "P(éxito)": f"{b.p_win*100:.1f}%",
                "Corr BTC": f"{b.correlation_with_btc:.2f}",
            }
            for b in budgeted
        ])
        print(df_budget.to_string(index=False))
    else:
        print("No se encontraron operaciones elegibles; se mantiene la abstención.")
    print("=" * 70)


if __name__ == "__main__":
    # The standard entry point uses observed signals and the frozen holdout.
    # Retain the original parameterized demonstration for historical callers.
    if len(sys.argv) == 1:
        from scripts.evaluate_integrated_v3 import main as evaluate_integrated
        evaluate_integrated()
    else:
        main()
