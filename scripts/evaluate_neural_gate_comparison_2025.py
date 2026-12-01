"""Evaluate persisted neural gates and five-style portfolios on reserved 2025 assets."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_integrated_v3 import portfolio
from scripts.evaluate_single_style_baseline_2025 import summarize_portfolio
from src.meta_model.research_v3 import SCALES, evaluate_style

OUT = ROOT / "reports/validation"
ALL_STYLES = tuple(SCALES)
EXTENDED_STYLES = ("swing_3d", "swing_7d")
EVALUATION_YEAR = 2025


def _year_forecasts(forecasts):
    dates = pd.to_datetime(forecasts.entry_date, utc=True, errors="raise")
    start = pd.Timestamp(f"{EVALUATION_YEAR}-01-01", tz="UTC")
    end = pd.Timestamp(f"{EVALUATION_YEAR + 1}-01-01", tz="UTC")
    return forecasts.loc[dates.ge(start) & dates.lt(end)].copy()


def _assert_same_baseline(recomputed, saved, style):
    columns = [
        "symbol", "entry_date", "sign", "net", "probability", "edge", "signal", "eligible"
    ]
    expected = saved.loc[saved["style"].eq(style), columns].sort_values(
        ["symbol", "entry_date", "sign"]
    ).reset_index(drop=True)
    observed = recomputed.loc[:, columns].sort_values(
        ["symbol", "entry_date", "sign"]
    ).reset_index(drop=True)
    if len(expected) != len(observed):
        raise ValueError(f"La base {style} no coincide con la corrida integrada guardada.")
    if not expected[["symbol", "entry_date", "sign"]].equals(
        observed[["symbol", "entry_date", "sign"]]
    ):
        raise ValueError(f"Las oportunidades base de {style} cambiaron desde la corrida integrada.")
    for column in ("net", "probability", "edge"):
        if not np.allclose(
            expected[column].to_numpy(dtype=float),
            observed[column].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError(f"La columna base {column} de {style} no coincide con la corrida integrada.")
    for column in ("signal", "eligible"):
        if not expected[column].equals(observed[column]):
            raise ValueError(f"La decisión base {column} de {style} no coincide con la corrida integrada.")


def _portfolio_result(forecasts):
    equity, trades = portfolio(forecasts)
    return summarize_portfolio(equity, trades)


def build_report(root=ROOT):
    root = Path(root)
    out = root / "reports/validation"
    pointer = out / "integrated_current.txt"
    if not pointer.is_file():
        raise FileNotFoundError(f"Falta la referencia a la evaluación integrada: {pointer}")
    generation = pointer.read_text(encoding="utf-8").strip()
    run_dir = out / generation
    forecasts_path = run_dir / "forecasts.parquet"
    if not forecasts_path.is_file():
        raise FileNotFoundError(f"Faltan pronósticos para la evaluación: {forecasts_path}")
    saved_forecasts = _year_forecasts(pd.read_parquet(forecasts_path))
    missing_styles = set(ALL_STYLES).difference(saved_forecasts["style"].unique())
    if missing_styles:
        raise ValueError(f"Faltan estilos en la corrida integrada: {sorted(missing_styles)}")

    neural_forecasts = []
    neural_diagnostics = {}
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        for style in ALL_STYLES:
            baseline, _, _, neural, diagnostics = evaluate_style(
                style,
                include_neural_comparison=True,
            )
            _assert_same_baseline(baseline, saved_forecasts, style)
            neural_forecasts.append(neural)
            neural_diagnostics[style] = diagnostics

    neural_forecasts = pd.concat(neural_forecasts, ignore_index=True)
    current_pair = saved_forecasts.loc[
        saved_forecasts["style"].isin(EXTENDED_STYLES)
    ].copy()
    current_other_styles = saved_forecasts.loc[
        ~saved_forecasts["style"].isin(EXTENDED_STYLES)
    ].copy()
    neural_pair = neural_forecasts.loc[
        neural_forecasts["style"].isin(EXTENDED_STYLES)
    ].copy()
    hybrid_all_styles = pd.concat(
        [current_other_styles, neural_pair],
        ignore_index=True,
    )
    portfolio_results = {
        "orquestador_actual_todos_los_estilos": _portfolio_result(saved_forecasts),
        "orquestador_actual_solo_3d_7d": _portfolio_result(current_pair),
        "neuronal_solo_3d": _portfolio_result(
            neural_forecasts.loc[neural_forecasts["style"].eq("swing_3d")]
        ),
        "neuronal_solo_7d": _portfolio_result(
            neural_forecasts.loc[neural_forecasts["style"].eq("swing_7d")]
        ),
        "neuronal_3d_7d": _portfolio_result(neural_pair),
        "neuronal_todos_los_estilos": _portfolio_result(neural_forecasts),
        "hibrido_todos_los_estilos_1h_4h_1d_3d_7d": _portfolio_result(
            hybrid_all_styles
        ),
    }
    return {
        "evaluation_year": EVALUATION_YEAR,
        "source_generation": generation,
        "neural_styles": list(ALL_STYLES),
        "hybrid_styles": {
            "base": ["tactical", "swing_short", "swing_positional"],
            "neural": list(EXTENDED_STYLES),
            "timeframes": ["1h", "4h", "1d", "3d", "7d"],
        },
        "training_period": "competence 2023, non-reserved assets",
        "test_period": "reserved assets, 2025",
        "status": "diagnostic_only",
        "methodology": (
            "Se entrena y persiste un NeuralGate por cada estilo (1h, 4h, 1d, 3d y 7d), "
            "usando etiquetas de competencia anteriores a 2025. Los artefactos se reutilizan "
            "si su huella de entrenamiento coincide y se reentrenan al cambiar los datos. "
            "La rama neuronal conserva disponibilidad de especialistas y exige P(ganar)>0.5 "
            "y E[R]>0, pero omite las puertas de promoción baseline_pass y estabilidad. "
            "Se informa tanto la cartera neuronal con los cinco estilos como una híbrida con "
            "1h+4h+1d actuales y 3d+7d neuronales. Todas las carteras usan el mismo simulador, "
            "capital, costes, funding y límites."
        ),
        "neural_diagnostics": neural_diagnostics,
        "portfolio_comparison": portfolio_results,
        "neural_forecasts": neural_forecasts,
    }


def main():
    result = build_report()
    report_path = OUT / "neural_gate_comparison_2025.json"
    forecasts_path = OUT / "neural_gate_forecasts_2025.parquet"
    report = {key: value for key, value in result.items() if key != "neural_forecasts"}
    report_tmp = report_path.with_suffix(".tmp")
    report_tmp.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    report_tmp.replace(report_path)
    forecasts_tmp = forecasts_path.with_suffix(".tmp.parquet")
    result["neural_forecasts"].to_parquet(forecasts_tmp, index=False)
    forecasts_tmp.replace(forecasts_path)

    print(f"Informe: {report_path}")
    for name, metrics in report["portfolio_comparison"].items():
        print(
            f"{name}: {metrics['net_pnl_usdt']:+.2f} USDT "
            f"({metrics['return_pct']:+.2f}%), {metrics['trades']} operaciones."
        )


if __name__ == "__main__":
    main()
