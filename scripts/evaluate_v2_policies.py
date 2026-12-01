"""Compare V2 policies and simple market baselines on F3/F4 OOF data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.v2_policy_evaluation import (
    EVALUATION_FOLDS,
    EVALUATION_HORIZONS,
    MAX_GROSS_EXPOSURE,
    POSITION_FRACTION,
    run_v2_policy_evaluation,
    save_v2_policy_evaluation,
)
from src.evaluation.v2_policy_attribution import (
    save_v2_policy_attribution_report,
    save_v2_policy_attribution_summary,
    summarize_v2_policy_attribution,
)
from src.evaluation.v2_exit_ablation import (
    save_v2_portfolio_exit_ablation_report,
    save_v2_exit_ablation_report,
    save_v2_exit_ablation_summary,
    summarize_v2_exit_ablation,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa políticas V2 en OOF F3/F4 y activos reservados. "
            "No accede ni consume el test final 2025."
        )
    )
    parser.add_argument(
        "--oof",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "v2_specialist_oof.csv",
    )
    parser.add_argument(
        "--scenario-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "scenarios",
    )
    parser.add_argument(
        "--competence-root",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "meta_model" / "v2_competence",
    )
    parser.add_argument(
        "--price-data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_policy_comparison.csv",
    )
    parser.add_argument(
        "--attribution-output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_policy_attribution_trades.csv",
    )
    parser.add_argument(
        "--attribution-summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_policy_attribution_summary.csv",
    )
    parser.add_argument(
        "--attribution-report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_policy_attribution.md",
    )
    parser.add_argument(
        "--exit-ablation-summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_exit_management_ablation.csv",
    )
    parser.add_argument(
        "--exit-ablation-report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_exit_management_ablation.md",
    )
    parser.add_argument(
        "--portfolio-exit-ablation-summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_portfolio_exit_ablation.csv",
    )
    parser.add_argument(
        "--portfolio-exit-ablation-report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_portfolio_exit_ablation.md",
    )
    parser.add_argument("--folds", nargs="+", choices=EVALUATION_FOLDS, default=EVALUATION_FOLDS)
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        choices=EVALUATION_HORIZONS,
        default=EVALUATION_HORIZONS,
    )
    parser.add_argument(
        "--position-fraction",
        type=float,
        default=POSITION_FRACTION,
        help="Nocional objetivo por activo, como fracción del equity.",
    )
    parser.add_argument(
        "--max-gross-exposure",
        type=float,
        default=MAX_GROSS_EXPOSURE,
        help="Exposición nocional bruta máxima como fracción del equity.",
    )
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report-dir", type=Path, help="Directorio de todos los informes de esta ejecución")
    args = parser.parse_args()

    if args.report_dir:
        for name in (
            "output", "attribution_output", "attribution_summary", "attribution_report",
            "exit_ablation_summary", "exit_ablation_report",
            "portfolio_exit_ablation_summary", "portfolio_exit_ablation_report",
        ):
            path = getattr(args, name)
            if path == parser.get_default(name):
                setattr(args, name, args.report_dir / path.name)

    output_paths = (
        args.output,
        args.attribution_output,
        args.attribution_summary,
        args.attribution_report,
        args.exit_ablation_summary,
        args.exit_ablation_report,
        args.portfolio_exit_ablation_summary,
        args.portfolio_exit_ablation_report,
    )
    if not args.overwrite:
        existing = [path for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Ya existen resultados; verifique antes de regenerar y use --overwrite: "
                + ", ".join(str(path) for path in existing)
            )

    report = run_v2_policy_evaluation(
        oof_path=args.oof,
        scenario_root=args.scenario_root,
        competence_root=args.competence_root,
        price_data_dir=args.price_data_dir,
        folds=args.folds,
        horizons=args.horizons,
        position_fraction=args.position_fraction,
        max_gross_exposure=args.max_gross_exposure,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
        attribution_output_path=args.attribution_output,
        overwrite_attribution=args.overwrite,
        portfolio_exit_ablation_output_path=args.portfolio_exit_ablation_summary,
        overwrite_portfolio_exit_ablation=args.overwrite,
    )
    save_v2_policy_evaluation(report, args.output, overwrite=args.overwrite)
    attribution = pd.read_csv(args.attribution_output, low_memory=False)
    attribution_summary = summarize_v2_policy_attribution(attribution)
    save_v2_policy_attribution_summary(
        attribution_summary,
        args.attribution_summary,
        overwrite=args.overwrite,
    )
    save_v2_policy_attribution_report(
        attribution_summary,
        args.attribution_report,
        overwrite=args.overwrite,
    )
    exit_summary = summarize_v2_exit_ablation(
        attribution,
        n_bootstrap=args.n_bootstrap,
    )
    save_v2_exit_ablation_summary(
        exit_summary,
        args.exit_ablation_summary,
        overwrite=args.overwrite,
    )
    save_v2_exit_ablation_report(
        exit_summary,
        report,
        attribution_summary,
        args.exit_ablation_report,
        n_bootstrap=args.n_bootstrap,
        overwrite=args.overwrite,
    )
    portfolio_exit_summary = pd.read_csv(args.portfolio_exit_ablation_summary)
    save_v2_portfolio_exit_ablation_report(
        portfolio_exit_summary,
        args.portfolio_exit_ablation_report,
        n_bootstrap=args.n_bootstrap,
        overwrite=args.overwrite,
    )
    print(f"Evaluación OOF: {len(report)} filas -> {args.output}")
    print(f"Atribución de eventos: {len(attribution)} filas -> {args.attribution_output}")
    print(
        f"Resumen de atribución: {len(attribution_summary)} filas -> "
        f"{args.attribution_summary}"
    )
    print(f"Informe de atribución -> {args.attribution_report}")
    print(
        f"Ablación de salida: {len(exit_summary)} filas -> "
        f"{args.exit_ablation_summary}"
    )
    print(f"Informe de ablación -> {args.exit_ablation_report}")
    print(
        f"Ablación de cartera: {len(portfolio_exit_summary)} celdas -> "
        f"{args.portfolio_exit_ablation_summary}"
    )
    print(f"Informe de ablación de cartera -> {args.portfolio_exit_ablation_report}")
    summary = report.loc[
        report["policy"].isin(("ml_equal_weight", "ac_matrix", "buy_and_hold", "playbook_rules"))
    ]
    print(
        summary[
            [
                "fold_id",
                "partition",
                "horizon_days",
                "policy",
                "trades_opened",
                "total_return_pct",
                "max_drawdown_closed_equity_pct",
                "progression_assessment",
            ]
        ].to_string(index=False)
    )
    print("El test final 2025 no fue leído ni consumido.")


if __name__ == "__main__":
    main()
