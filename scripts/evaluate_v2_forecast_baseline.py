"""Run the exploratory V2 forecast baseline on temporal validation folds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting.baseline_evaluation import run_forecast_baseline_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena y evalúa el proveedor probabilístico V2 en F1-F4; "
            "excluye el test final 2025."
        )
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto" / "features_consolidated.csv",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_forecast_baseline.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation" / "v2_forecast_baseline.md",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        choices=(7, 14),
        default=(7, 14),
    )
    args = parser.parse_args()

    result = run_forecast_baseline_evaluation(
        features_path=args.features,
        csv_path=args.csv,
        report_path=args.report,
        horizons=args.horizons,
    )
    print(f"Evaluación exploratoria guardada en: {result['report_path']}")
    print(f"Métricas por fold: {args.csv}")
    print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
