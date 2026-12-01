"""Compare the reserved-2025 multi-style portfolio with each style in isolation."""

from pathlib import Path
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_integrated_v3 import portfolio
from src.data_engine.reserved_assets import load_reserved_assets
from src.meta_model.research_v3 import SCALES

OUT = ROOT / "reports/validation"
INITIAL_CAPITAL = 10_000.0
EVALUATION_YEAR = 2025


def summarize_portfolio(equity, trades, initial_capital=INITIAL_CAPITAL):
    final_capital = float(equity.equity.iloc[-1])
    pnl = trades.pnl.astype(float)
    if not abs(float(pnl.sum()) - (final_capital - initial_capital)) < 1e-6:
        raise ValueError("El P&L de los trades no reconcilia con el capital final.")
    gross_profit = float(pnl.clip(lower=0).sum())
    gross_loss = float(-pnl.clip(upper=0).sum())
    drawdown = 1 - equity.equity / equity.equity.cummax()
    return {
        "initial_capital_usdt": float(initial_capital),
        "final_capital_usdt": final_capital,
        "net_pnl_usdt": final_capital - initial_capital,
        "return_pct": (final_capital / initial_capital - 1) * 100,
        "max_drawdown_pct": float(drawdown.max()) * 100,
        "trades": int(len(trades)),
        "win_rate_pct": float(pnl.gt(0).mean() * 100) if len(pnl) else None,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
    }


def compare_style_portfolios(predictions, portfolio_runner=portfolio):
    required = {"style", "entry_date"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Faltan columnas de pronósticos para comparar estilos: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("No hay pronósticos reservados para comparar.")

    all_equity, all_trades = portfolio_runner(predictions)
    results = {
        "orquestador_todos_los_estilos": summarize_portfolio(all_equity, all_trades),
        "estilos_individuales": {},
    }
    for style in SCALES:
        style_predictions = predictions.loc[predictions["style"].eq(style)]
        if style_predictions.empty:
            raise ValueError(f"No hay pronósticos de {style} en el año evaluado.")
        equity, trades = portfolio_runner(style_predictions)
        results["estilos_individuales"][style] = summarize_portfolio(equity, trades)

    active_styles = [
        (style, metrics)
        for style, metrics in results["estilos_individuales"].items()
        if metrics["trades"] > 0
    ]
    best_style, best_metrics = (
        max(active_styles, key=lambda item: item[1]["net_pnl_usdt"])
        if active_styles else (None, None)
    )
    orchestrator_metrics = results["orquestador_todos_los_estilos"]
    results["best_active_single_style"] = best_style
    results["orchestrator_minus_best_single_style"] = (
        None if best_metrics is None else {
            "net_pnl_usdt": (
                orchestrator_metrics["net_pnl_usdt"] - best_metrics["net_pnl_usdt"]
            ),
            "return_pct_points": (
                orchestrator_metrics["return_pct"] - best_metrics["return_pct"]
            ),
            "max_drawdown_pct_points": (
                orchestrator_metrics["max_drawdown_pct"]
                - best_metrics["max_drawdown_pct"]
            ),
            "orchestrator_outperformed": (
                orchestrator_metrics["net_pnl_usdt"] > best_metrics["net_pnl_usdt"]
            ),
        }
    )
    return results


def technique_weighted_index(root=ROOT, year=EVALUATION_YEAR):
    episode_dir = Path(root) / "data/episodes/independent_v3"
    reserved_assets = set(load_reserved_assets())
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    style_results = {}

    for style in SCALES:
        path = episode_dir / f"v3_episodes_{style}.parquet"
        required = {
            "symbol", "expert_name", "decision_date", "exit_date",
            "outcome_status", "episode_return_R_net",
        }
        episodes = pd.read_parquet(path, columns=sorted(required))
        decision_dates = pd.to_datetime(episodes.decision_date, utc=True, errors="raise")
        exit_dates = pd.to_datetime(episodes.exit_date, utc=True, errors="coerce")
        selected = episodes.loc[
            episodes.symbol.isin(reserved_assets)
            & decision_dates.ge(start)
            & decision_dates.lt(end)
            & exit_dates.lt(end)
            & episodes.outcome_status.eq("resolved")
        ].copy()
        returns = pd.to_numeric(selected.episode_return_R_net, errors="coerce")
        if not returns.notna().all():
            raise ValueError(f"Retornos R inválidos en episodios reservados de {style}/{year}.")
        selected["episode_return_R_net"] = returns
        grouped = selected.groupby("expert_name").episode_return_R_net.agg(
            episodes="size",
            net_R="sum",
            mean_R="mean",
            hit_rate=lambda values: values.gt(0).mean(),
        )
        denominator = float(grouped.net_R.abs().sum())
        grouped["weight"] = grouped.net_R.abs() / denominator if denominator else 0.0
        grouped["weighted_contribution_R"] = grouped.weight * grouped.net_R
        style_results[style] = {
            "resolved_episodes": int(len(selected)),
            "absolute_net_R_sum": denominator,
            "weighted_index_R": float(grouped.weighted_contribution_R.sum()),
            "techniques": [
                {
                    "expert_name": str(expert),
                    "episodes": int(row.episodes),
                    "net_R": float(row.net_R),
                    "mean_R": float(row.mean_R),
                    "hit_rate_pct": float(row.hit_rate * 100),
                    "weight_pct": float(row.weight * 100),
                    "weighted_contribution_R": float(row.weighted_contribution_R),
                }
                for expert, row in grouped.sort_values(
                    "weighted_contribution_R", ascending=False
                ).iterrows()
            ],
        }

    return {
        "weight_formula": "abs(net_R_by_technique) / sum(abs(net_R_by_technique))",
        "index_formula": "sum(weight * net_R_by_technique)",
        "weights_use_evaluation_year": True,
        "styles": style_results,
    }


def build_report(root=ROOT):
    root = Path(root)
    output_dir = root / "reports/validation"
    pointer = output_dir / "integrated_current.txt"
    if not pointer.is_file():
        raise FileNotFoundError(f"Falta la referencia a la evaluación integrada: {pointer}")
    generation = pointer.read_text(encoding="utf-8").strip()
    run_dir = output_dir / generation
    forecasts_path = run_dir / "forecasts.parquet"
    if not forecasts_path.is_file():
        raise FileNotFoundError(f"Faltan pronósticos para la evaluación: {forecasts_path}")
    predictions = pd.read_parquet(forecasts_path)
    entry_dates = pd.to_datetime(predictions.entry_date, utc=True, errors="raise")
    start = pd.Timestamp(f"{EVALUATION_YEAR}-01-01", tz="UTC")
    end = pd.Timestamp(f"{EVALUATION_YEAR + 1}-01-01", tz="UTC")
    predictions = predictions.loc[entry_dates.ge(start) & entry_dates.lt(end)].copy()

    style_comparison = compare_style_portfolios(predictions)
    return {
        "evaluation_year": EVALUATION_YEAR,
        "source_generation": generation,
        "style_portfolio_method": (
            "Mismo pronóstico, capital inicial, costes, funding, límite de tres posiciones "
            "y reglas de cartera; para el control individual solo se filtra un estilo."
        ),
        "style_portfolios": style_comparison,
        "technique_weighted_index": technique_weighted_index(root, EVALUATION_YEAR),
        "technique_index_warning": (
            "El índice solicitado usa los resultados netos del mismo año evaluado para fijar "
            "pesos. Es retrospectivo y no debe interpretarse como una estrategia seleccionable "
            "antes de 2025."
        ),
    }


def main():
    result = build_report()
    path = OUT / "single_style_baseline_2025.json"
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)

    comparison = result["style_portfolios"]
    all_styles = comparison["orquestador_todos_los_estilos"]
    best_style = comparison["best_active_single_style"]
    best_metrics = comparison["estilos_individuales"].get(best_style) if best_style else None
    print(f"Informe: {path}")
    print(
        f"Orquestador: {all_styles['net_pnl_usdt']:+.2f} USDT "
        f"({all_styles['return_pct']:+.2f}%), {all_styles['trades']} operaciones."
    )
    if best_metrics:
        print(
            f"Mejor estilo individual activo: {best_style}, "
            f"{best_metrics['net_pnl_usdt']:+.2f} USDT "
            f"({best_metrics['return_pct']:+.2f}%), {best_metrics['trades']} operaciones."
        )


if __name__ == "__main__":
    main()
