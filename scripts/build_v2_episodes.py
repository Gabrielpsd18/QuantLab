"""Build candidate and counterfactual episode outcomes with explicit execution costs."""

import argparse
import json
import sys
from pathlib import Path
from typing import Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.experts import EXPERT_CLASSES
from src.feature_engine.labels import HORIZONS
from src.simulator import EpisodeSimulator, ExecutionCosts


def required_feature_columns() -> Set[str]:
    return {
        column
        for expert in EXPERT_CLASSES
        for column in expert().get_confirmation_feature_names()
    }


def validate_feature_columns(columns) -> None:
    required = {"date", "symbol", "open", "high", "low", "close"}
    missing = (required | required_feature_columns()).difference(columns)
    if missing:
        raise ValueError(f"Faltan columnas para construir episodios: {sorted(missing)}")


def build_episode_dataset(
    features: pd.DataFrame,
    costs: ExecutionCosts,
) -> pd.DataFrame:
    """Replay triggered plans without using forward-return label columns."""
    feature_columns = sorted(required_feature_columns())
    validate_feature_columns(features.columns)
    required = {"date", "symbol", "open", "high", "low", "close"}
    optional = {"is_imputed_gap"}
    selected_columns = list(required | set(feature_columns) | (optional & set(features.columns)))
    frame = features[selected_columns].copy()
    simulator = EpisodeSimulator(costs)
    batches = []
    for horizon in HORIZONS:
        for expert_class in EXPERT_CLASSES:
            expert = expert_class(horizon_days=horizon, version="V1")
            episodes = simulator.simulate_candidates(
                frame,
                expert,
                feature_columns=feature_columns,
            )
            if not episodes.empty:
                episodes["technique"] = expert.name.replace("Expert", "").lower()
                episodes["expert_version"] = "V2_episode_labels"
                episodes["partition"] = ""
                episodes["fold_id"] = ""
                for column in ("plan", "revisions"):
                    episodes[column] = episodes[column].map(
                        lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True)
                    )
                batches.append(episodes)
    if not batches:
        raise ValueError("No se generaron candidatos de episodios")
    result = pd.concat(batches, ignore_index=True)
    result = result.sort_values(
        ["decision_date", "symbol", "horizon_days", "expert"]
    ).reset_index(drop=True)
    return result


def summarize_replay(episodes: pd.DataFrame) -> pd.DataFrame:
    return (
        episodes.groupby(["horizon_days", "direction", "outcome_status"], dropna=False)
        .size().rename("episodes").reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye resultados V2 mediante replay diario.")
    parser.add_argument(
        "--features",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "crypto" / "features_consolidated.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "episodes" / "v2_episode_candidates.csv",
    )
    parser.add_argument("--fee-bps-per-side", type=float, required=True)
    parser.add_argument("--spread-bps-per-side", type=float, required=True)
    parser.add_argument("--slippage-bps-per-side", type=float, required=True)
    parser.add_argument("--end-date", help="Último día UTC disponible para el replay")
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    if not args.features.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de features: {args.features}")

    costs = ExecutionCosts(
        fee_bps_per_side=args.fee_bps_per_side,
        spread_bps_per_side=args.spread_bps_per_side,
        slippage_bps_per_side=args.slippage_bps_per_side,
    )
    features = pd.read_csv(args.features)
    if args.end_date:
        dates = pd.to_datetime(features["date"], utc=True, errors="raise").dt.normalize()
        features = features.loc[dates <= pd.Timestamp(args.end_date, tz="UTC")]
    episodes = build_episode_dataset(features, costs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(args.output, index=False)
    if args.summary_output:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        summarize_replay(episodes).to_csv(args.summary_output, index=False)
    print(f"Episodios/candidatos guardados: {len(episodes):,} -> {args.output}")
    print(f"Costos round-trip configurados: {costs.round_trip_fraction:.6f} del notional")
    print(episodes.groupby(["horizon_days", "expert", "outcome_status"]).size().to_string())


if __name__ == "__main__":
    main()
